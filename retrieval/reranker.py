from typing import List

import structlog
from sentence_transformers import CrossEncoder

from .dense import RetrievedChunk
from config.settings import settings

log = structlog.get_logger()

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    def __init__(self):
        self.model = CrossEncoder(RERANKER_MODEL)

    def rerank(self, query: str, chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
        top_k = settings.top_k_rerank
        if not chunks:
            return []

        pairs = [[query, chunk.text] for chunk in chunks]
        scores = self.model.predict(pairs)

        for chunk, score in zip(chunks, scores):
            chunk.score = float(score)

        reranked = sorted(chunks, key=lambda c: c.score, reverse=True)[:top_k]
        log.info("reranking_complete", input=len(chunks), output=len(reranked))
        return reranked
