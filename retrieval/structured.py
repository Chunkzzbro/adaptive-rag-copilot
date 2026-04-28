from typing import List

import structlog

from .dense import DenseRetriever, RetrievedChunk
from config.settings import settings

log = structlog.get_logger()


class StructuredRetriever:
    def __init__(self, dense: DenseRetriever, db_path: str | None = None):
        self.dense = dense
        self.db_path = db_path or settings.sqlite_db_path

    def retrieve(self, query: str, top_k: int | None = None) -> List[RetrievedChunk]:
        top_k = top_k or settings.top_k_retrieve
        entities = self._extract_entities(query)
        candidate_ids = self._filter_by_metadata(entities)
        results = self._vector_search_on_candidates(query, candidate_ids, top_k)
        log.info("structured_retrieval", query=query[:60], entities=entities, results=len(results))
        return results

    def _extract_entities(self, query: str) -> List[str]:
        raise NotImplementedError

    def _filter_by_metadata(self, entities: List[str]) -> List[str]:
        raise NotImplementedError

    def _vector_search_on_candidates(
        self, query: str, candidate_ids: List[str], top_k: int
    ) -> List[RetrievedChunk]:
        raise NotImplementedError
