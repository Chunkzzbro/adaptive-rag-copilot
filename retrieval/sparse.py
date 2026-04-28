import pickle
from pathlib import Path
from typing import List

import structlog
from rank_bm25 import BM25Okapi

from .dense import RetrievedChunk
from config.settings import settings

log = structlog.get_logger()

BM25_INDEX_PATH = Path("data/bm25_index.pkl")


class SparseRetriever:
    def __init__(self):
        self.bm25: BM25Okapi | None = None
        self.chunks: List[dict] = []

    def build_index(self, chunks: list) -> None:
        raise NotImplementedError

    def save_index(self) -> None:
        raise NotImplementedError

    def load_index(self) -> None:
        raise NotImplementedError

    def retrieve(self, query: str, top_k: int | None = None) -> List[RetrievedChunk]:
        top_k = top_k or settings.top_k_retrieve
        if self.bm25 is None:
            raise RuntimeError("BM25 index not loaded. Call load_index() first.")
        results = self._search(query, top_k)
        log.info("sparse_retrieval", query=query[:60], results=len(results))
        return results

    def _tokenize(self, text: str) -> List[str]:
        return text.lower().split()

    def _search(self, query: str, top_k: int) -> List[RetrievedChunk]:
        raise NotImplementedError
