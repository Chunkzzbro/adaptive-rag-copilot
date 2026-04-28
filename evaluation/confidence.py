import math
from typing import List

import structlog

from retrieval.dense import RetrievedChunk
from config.settings import settings

log = structlog.get_logger()


class ConfidenceScorer:
    def score(self, query: str, chunks: List[RetrievedChunk]) -> float:
        if not chunks:
            return 0.0

        rerank_score = self._mean_rerank_score(chunks)
        semantic_score = self._top_chunk_similarity(query, chunks[0])
        confidence = (rerank_score + semantic_score) / 2.0
        confidence = max(0.0, min(1.0, confidence))

        log.info(
            "confidence_scored",
            rerank_score=round(rerank_score, 3),
            semantic_score=round(semantic_score, 3),
            confidence=round(confidence, 3),
            above_threshold=confidence >= settings.confidence_threshold,
        )
        return confidence

    def _mean_rerank_score(self, chunks: List[RetrievedChunk]) -> float:
        scores = [self._normalize(c.score) for c in chunks]
        return sum(scores) / len(scores)

    def _top_chunk_similarity(self, query: str, chunk: RetrievedChunk) -> float:
        return self._normalize(chunk.score)

    def _normalize(self, score: float) -> float:
        # Qdrant cosine scores are already 0-1; cross-encoder scores are raw logits
        if -1.0 <= score <= 1.0:
            return max(0.0, score)
        return 1.0 / (1.0 + math.exp(-score))
