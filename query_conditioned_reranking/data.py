import os
import pyterrier as pt
from pyterrier_pisa import PisaIndex
from enum import Enum
from dataclasses import dataclass


class DatasetName(str, Enum):
    MSMARCO_PASSAGE_DEV_SMALL = "MSMARCO_PASSAGE_DEV_SMALL"
    TREC_DOC_DL_2019 = "TREC_DOC_DL_2019"
    TREC_DL_2019 = "TREC_DL_2019"
    TREC_DL_2020 = "TREC_DL_2020"
    TREC_COVID = "TREC_COVID"
    CODEC_POLITICS = "CODEC_POLITICS"
    SCIFACT = "SCIFACT"

@dataclass
class DatasetConfig:
    irds: str
    index: str
    encoding: str
    text: str


DATASET_CONFIGS = {
    DatasetName.MSMARCO_PASSAGE_DEV_SMALL: DatasetConfig(
        irds="irds:msmarco-passage/dev/small",
        index="./idx_msmarco_small",
        encoding="all_text_msmarco_passage_dev_small_embeddings.npy",
        text="all_text_msmarco_passage_dev_small.pkl"
    ),
    DatasetName.TREC_DL_2019: DatasetConfig(
        irds="irds:msmarco-passage/trec-dl-2019/judged",
        index="./trec-index",
        encoding="all_trec_embeddings.npy",
        text="all_text_trec_dl_2019.pkl"
    ),
    DatasetName.TREC_DOC_DL_2019: DatasetConfig(
        irds="msmarco-document/trec-dl-2019/judged",
        index="./doc-trec-index",
        encoding="all_doc_trec_embeddings.npy",
        text="all_doc_text_trec_dl_2019.pkl"
    ),
    DatasetName.TREC_DL_2020: DatasetConfig(
        irds="irds:msmarco-passage/trec-dl-2020/judged",
        index="./trec-index_20",
        encoding="all_trec_embeddings_20.npy",
        text="all_text_trec_dl_2020.pkl"
    ),
    DatasetName.TREC_COVID: DatasetConfig(
        irds="irds:beir/trec-covid",
        index="./trec-covid",
        encoding="all_trec_covid_embeddings.npy",
        text="all_text_trec_covid.pkl"
    ),
    DatasetName.CODEC_POLITICS: DatasetConfig(
        irds="irds:codec/politics",
        index="./codec-politics",
        encoding="all_codec_politics_embeddings.npy",
        text="all_text_codec_politics.pkl"
    ),
    DatasetName.SCIFACT: DatasetConfig(
        irds="irds:beir/scifact",
        index="./scifact",
        encoding="all_scifact_embeddings.npy",
        text="all_text_scifact.pkl"
    )
}


class DatasetLoader:
    def __init__(self, dataset: DatasetName):
        self.config = DATASET_CONFIGS[dataset]
        self.dataset = pt.get_dataset(self.config.irds)

    def get_bm25(self):
        index_path = self.config.index
        index = PisaIndex(index_path)

        if not index.built():
            print(f"Building new index at {index_path} ...")
            index.index(self.dataset.get_corpus_iter())
        else:
            print("Index already exists. Loading...")

        bm25 = index.bm25(k1=1.2, b=0.4)
        return bm25