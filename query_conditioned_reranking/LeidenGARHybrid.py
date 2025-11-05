import numpy as np
import pandas as pd
import igraph as ig
import leidenalg
import pyterrier as pt

class LeidenGARHybrid(pt.Transformer):
    """
    Query-time expansion inspired by GAR, but driven by local Leiden clustering.

    Flow per query:
      1. Start from BM25 candidates.
      2. Re-rank a batch with the neural reranker (MonoT5 etc.).
      3. Build a local subgraph around those high-ranked docs.
      4. Run Leiden to find the most "query-relevant" community.
      5. Expand from that community into graph neighbors (top-k by edge weight).
      6. Add those new docs into the candidate pool.
      7. Repeat until we hit `budget` or `max_iters`.
      8. Final full rerank on the pooled docs.
    """

    def __init__(
        self,
        graph: ig.Graph,
        lookup,                 # bidict: docno -> node_id
        reranker: pt.Transformer,
        max_iters=3,            # how many expansion cycles
        batch_size=50,          # how many docs to rerank per cycle
        expansion_k=3,          # how many strong neighbors to pull per seed doc
        budget=1000,            # cap on total docs per query
        hop_expansion=1,        # how far to walk in graph when building subgraph
        resolution=0.9,         # Leiden resolution
        verbose=True
    ):
        self.g = graph
        self.lookup = lookup
        self.reranker = reranker
        self.max_iters = max_iters
        self.batch_size = batch_size
        self.expansion_k = expansion_k
        self.budget = budget
        self.hop_expansion = hop_expansion
        self.resolution = resolution
        self.verbose = verbose

    def _neighbors_topk(self, v, k):
        """
        Return up to k neighbors of node v, sorted by edge weight desc.
        """
        eids = self.g.incident(v)
        neigh_with_w = []
        for eid in eids:
            s, t = self.g.es[eid].tuple
            nbr = t if s == v else s
            w = self.g.es[eid]["weight"]
            neigh_with_w.append((nbr, w))
        neigh_with_w.sort(key=lambda x: x[1], reverse=True)
        return [n for (n, _) in neigh_with_w[:k]]

    def _expand_hops_limited(self, start_nodes):
        """
        Limited-radius neighborhood expansion (like your hop_expansion logic,
        but we only keep top weighted neighbors per step).
        """
        frontier = set(start_nodes)
        expanded = set(start_nodes)

        for _ in range(self.hop_expansion):
            new_frontier = set()
            for v in frontier:
                topnbrs = self._neighbors_topk(v, k=self.expansion_k)
                for n in topnbrs:
                    new_frontier.add(n)
            expanded.update(new_frontier)
            frontier = new_frontier

        return list(expanded)

    def _select_top_leiden_cluster(self, subgraph, node_ids, seed_nodes):
        """
        Run Leiden on the subgraph and pick the cluster that best covers seed_nodes.
        Returns: set of node_ids considered 'in-cluster'.
        """
        if subgraph.vcount() == 0:
            return set()

        part = leidenalg.find_partition(
            subgraph,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=self.resolution
        )
        membership = np.array(part.membership)

        # count how many seed nodes fall in each cluster
        seed_counts = {}
        for sid in seed_nodes:
            if sid in node_ids:
                cid = membership[node_ids.index(sid)]
                seed_counts[cid] = seed_counts.get(cid, 0) + 1

        if not seed_counts:
            # fallback: just take everything
            return set(node_ids)

        # choose the best cluster (the one with most seed coverage)
        best_cluster = max(seed_counts, key=seed_counts.get)

        in_cluster_nodes = {
            node_ids[i] for i, c in enumerate(membership) if c == best_cluster
        }
        return in_cluster_nodes

    def _expand_from_cluster(self, cluster_nodes, seen_docs):
        """
        Given a set of node IDs (global graph) that are in the chosen cluster,
        walk edges from them, grab top expansion_k neighbors each,
        and return new (docno, score_proxy) pairs for unseen docs.
        """
        new_docs = []
        for nid in cluster_nodes:
            topnbrs = self._neighbors_topk(nid, k=self.expansion_k)
            for nbr in topnbrs:
                docno = self.g.vs[nbr]["docno"]
                if docno not in seen_docs:
                    # use edge-weight as proxy score
                    # (stronger edge => more likely useful)
                    # pick max weight edge from nid->nbr
                    weight_candidates = []
                    for eid in self.g.incident(nid):
                        s, t = self.g.es[eid].tuple
                        if t == nbr or s == nbr:
                            weight_candidates.append(self.g.es[eid]["weight"])
                    pseudo_score = max(weight_candidates) if weight_candidates else 0.0
                    new_docs.append((docno, pseudo_score))
                    seen_docs.add(docno)
        return new_docs

    def transform(self, run: pd.DataFrame) -> pd.DataFrame:
        """
        run: BM25 results DataFrame with ['qid','query','docno','score', ...]
        returns: final reranked dataframe (qid, query, docno, score, rank)
        """
        out_rows = []

        # group by query id since we expand per query
        for qid, group in run.groupby("qid"):
            query = group["query"].iloc[0]

            if self.verbose:
                print(f"\n🔎 Hybrid rerank for qid={qid} ({len(group)} initial docs)")

            # start pool with BM25 candidates we already have
            pool = group[["qid","query","text","docno","score"]].copy()
            seen_docs = set(pool["docno"])

            iteration = 0
            while len(pool) < self.budget and iteration < self.max_iters:
                if self.verbose:
                    print(f"  ↻ Iter {iteration+1}/{self.max_iters} | pool={len(pool)}")

                # 1️⃣ Re-rank current top batch with neural reranker
                batch_candidates = (
                    pool.sort_values("score", ascending=False)
                        .head(self.batch_size)
                        .copy()
                )
                    
                batch_reranked = self.reranker(batch_candidates)
                batch_reranked = batch_reranked.sort_values("score", ascending=False)

                # choose seed_docs as the best docs after neural reranking
                seed_docs = batch_reranked.head(self.batch_size)["docno"].tolist()

                # 2️⃣ Build query-specific subgraph around seed_docs
                seed_nodes_global = [self.lookup[d] for d in seed_docs if d in self.lookup]

                # hop-expand the seeds with weighted top neighbors
                expanded_nodes_global = self._expand_hops_limited(seed_nodes_global)

                # map that to a subgraph
                subgraph = self.g.subgraph(expanded_nodes_global)

                # 3️⃣ Run Leiden to pick the most query-supported cluster
                chosen_cluster_nodes = self._select_top_leiden_cluster(
                    subgraph,
                    node_ids=expanded_nodes_global,
                    seed_nodes=seed_nodes_global
                )

                # 4️⃣ Expand from that cluster like GAR frontier
                new_docs = self._expand_from_cluster(chosen_cluster_nodes, seen_docs)

                if self.verbose:
                    print(f"    + discovered {len(new_docs)} new docs from cluster expansion")

                if not new_docs:
                    break

                new_df = pd.DataFrame({
                    "qid": qid,
                    "query": query,
                    "docno": [d for d, _ in new_docs],
                    "score": [s for _, s in new_docs],   # edge-weight proxy
                })

                # merge into pool, keep first occurrence
                pool = (
                    pd.concat([pool, new_df], ignore_index=True)
                      .drop_duplicates(subset=["docno"], keep="first")
                )

                iteration += 1

            # 🏁 Final full rerank of whatever we accumulated
            final = (
                self.reranker(pool.sort_values("score", ascending=False).head(self.budget))
                .sort_values("score", ascending=False)
                .reset_index(drop=True)
            )
            if "text" in pool.columns and "text" not in final.columns:
                final["text"] = pool.loc[pool["docno"].isin(final["docno"]), "text"].values

            # add a rank column for consistency with Experiment
            final["rank"] = np.arange(len(final))
            out_rows.append(final)

        return pd.concat(out_rows, ignore_index=True)
