import re
from dataclasses import dataclass

import structlog

log = structlog.get_logger()

ENTITY_SIGNALS = re.compile(
    r"\b(what is|who is|define|definition of|meaning of)\b", re.IGNORECASE
)
ANALYTICAL_SIGNALS = re.compile(
    r"\b(compare|relationship|difference|how does|why does|analyze|summarize|explain)\b",
    re.IGNORECASE,
)


@dataclass
class ClassificationResult:
    strategy: str
    confidence: float
    reason: str


class QueryClassifier:
    STRATEGIES = ("rag", "hybrid", "structured")

    def classify(self, query: str) -> ClassificationResult:
        query_lower = query.lower().strip()

        if ENTITY_SIGNALS.search(query_lower):
            return ClassificationResult(
                strategy="structured",
                confidence=0.85,
                reason="entity-lookup signal detected",
            )

        if ANALYTICAL_SIGNALS.search(query_lower):
            return ClassificationResult(
                strategy="hybrid",
                confidence=0.80,
                reason="analytical/comparative signal detected",
            )

        if len(query_lower.split()) <= 6:
            return ClassificationResult(
                strategy="hybrid",
                confidence=0.70,
                reason="short factual query — hybrid for precision",
            )

        return ClassificationResult(
            strategy="rag",
            confidence=0.65,
            reason="general query — baseline RAG",
        )
