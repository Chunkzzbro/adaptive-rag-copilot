from typing import List

import structlog

from retrieval.dense import RetrievedChunk

log = structlog.get_logger()

OVERLAP_THRESHOLD = 0.3

_STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "on",
    "at", "by", "for", "with", "about", "and", "but", "or", "nor",
    "not", "i", "me", "my", "we", "our", "it", "its", "this", "that",
    "so", "yet", "than", "too", "very", "just", "also", "as", "if",
    "then", "from", "into", "through", "between", "when", "where", "how",
})


class GuardrailChecker:
    def is_grounded(self, answer: str, chunks: List[RetrievedChunk]) -> bool:
        if not chunks or not answer:
            return False
        overlap = self._compute_token_overlap(answer, chunks)
        grounded = overlap >= OVERLAP_THRESHOLD
        log.info("guardrail_check", overlap=round(overlap, 3), grounded=grounded)
        return grounded

    def _compute_token_overlap(self, answer: str, chunks: List[RetrievedChunk]) -> float:
        answer_tokens = {t for t in answer.lower().split() if t not in _STOP_WORDS}
        if not answer_tokens:
            return 1.0  # only stop words — pass through

        context_tokens: set[str] = set()
        for chunk in chunks:
            context_tokens.update(chunk.text.lower().split())

        overlap = answer_tokens & context_tokens
        return len(overlap) / len(answer_tokens)
