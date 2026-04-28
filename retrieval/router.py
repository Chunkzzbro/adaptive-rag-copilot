from typing import List

import structlog

from .classifier import QueryClassifier
from .dense import DenseRetriever, RetrievedChunk
from .hybrid import HybridRetriever
from .structured import StructuredRetriever

log = structlog.get_logger()


class QueryRouter:
    def __init__(
        self,
        dense: DenseRetriever,
        hybrid: HybridRetriever,
        structured: StructuredRetriever,
    ):
        self.classifier = QueryClassifier()
        self.retrievers = {
            "rag": dense,
            "hybrid": hybrid,
            "structured": structured,
        }

    def route(self, query: str) -> tuple[List[RetrievedChunk], str]:
        classification = self.classifier.classify(query)
        strategy = classification.strategy
        retriever = self.retrievers[strategy]
        chunks = retriever.retrieve(query)
        log.info(
            "query_routed",
            query=query[:60],
            strategy=strategy,
            reason=classification.reason,
            chunks=len(chunks),
        )
        return chunks, strategy
