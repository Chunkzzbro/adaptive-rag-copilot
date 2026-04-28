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
        self.chunks = [
            {
                "chunk_id": c.chunk_id,
                "text": c.text,
                "source": c.source,
                "page": getattr(c, "page", 0),
                "metadata": c.metadata,
            }
            for c in chunks
        ]
        tokenized = [self._tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized)
        log.info("bm25_index_built", chunks=len(self.chunks))

    def save_index(self) -> None:
        BM25_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(BM25_INDEX_PATH, "wb") as f:
            pickle.dump({"bm25": self.bm25, "chunks": self.chunks}, f)
        log.info("bm25_index_saved", path=str(BM25_INDEX_PATH))

    def load_index(self) -> None:
        if not BM25_INDEX_PATH.exists():
            raise FileNotFoundError(f"BM25 index not found at {BM25_INDEX_PATH}. Run ingest first.")
        with open(BM25_INDEX_PATH, "rb") as f:
            data = pickle.load(f)
        self.bm25 = data["bm25"]
        self.chunks = data["chunks"]
        log.info("bm25_index_loaded", chunks=len(self.chunks))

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
        tokens = self._tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            RetrievedChunk(
                chunk_id=self.chunks[i]["chunk_id"],
                text=self.chunks[i]["text"],
                source=self.chunks[i]["source"],
                score=float(scores[i]),
                metadata=self.chunks[i]["metadata"],
                page=self.chunks[i].get("page", 0),
            )
            for i in top_indices
            if scores[i] > 0
        ]
