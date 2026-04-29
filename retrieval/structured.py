import re
from typing import List

import structlog
from qdrant_client.models import Filter, FieldCondition, MatchAny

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
        log.info(
            "structured_retrieval",
            query=query[:60],
            entities=entities,
            candidates=len(candidate_ids),
            results=len(results),
        )
        return results

    # Common sentence-initial words that get auto-capitalised in queries but
    # aren't real entities. Filtering these out prevents structured retrieval
    # from narrowing to garbage chunks (e.g. a chunk whose stored entities
    # happened to include "What" because the metadata LLM was sloppy).
    _NON_ENTITY_CAPS = frozenset({
        "What", "Who", "When", "Where", "Why", "How", "Which", "Whose",
        "Tell", "Give", "Show", "List", "Describe", "Explain", "Summarize",
        "Define", "Find", "Identify", "Compare", "Analyze", "Provide",
        "Can", "Could", "Would", "Should", "Will", "Does", "Do", "Is",
        "Are", "Was", "Were", "Has", "Have", "Had", "May", "Might",
        "I", "We", "You", "They", "It", "He", "She",
        "The", "A", "An", "Please", "Kindly",
    })

    def _extract_entities(self, query: str) -> List[str]:
        quoted = re.findall(r'"([^"]+)"', query)
        capitalized = re.findall(r'\b[A-Z][a-zA-Z]{2,}\b', query)
        filtered_caps = [w for w in capitalized if w not in self._NON_ENTITY_CAPS]
        return list(set(quoted + filtered_caps))

    def _filter_by_metadata(self, entities: List[str]) -> List[str]:
        if not entities:
            return []
        try:
            import sqlite_utils
            db = sqlite_utils.Database(self.db_path)
            if "chunks" not in db.table_names():
                log.warning("metadata_db_missing", path=self.db_path)
                return []
            chunk_ids: set[str] = set()
            for entity in entities:
                pattern = f"%{entity}%"
                rows = db.execute(
                    "SELECT chunk_id FROM chunks WHERE entities LIKE ? OR keywords LIKE ?",
                    (pattern, pattern),
                ).fetchall()
                chunk_ids.update(row[0] for row in rows)
            return list(chunk_ids)
        except Exception as e:
            log.warning("metadata_filter_error", error=str(e))
            return []

    def _vector_search_on_candidates(
        self, query: str, candidate_ids: List[str], top_k: int
    ) -> List[RetrievedChunk]:
        query_vector = self.dense.embedder.embed_query(query)

        if candidate_ids:
            response = self.dense.qdrant.query_points(
                collection_name=settings.qdrant_collection,
                query=query_vector,
                query_filter=Filter(
                    must=[
                        FieldCondition(
                            key="chunk_id",
                            match=MatchAny(any=candidate_ids),
                        )
                    ]
                ),
                limit=top_k,
            )
        else:
            # No metadata filter hit — fall back to unfiltered vector search
            response = self.dense.qdrant.query_points(
                collection_name=settings.qdrant_collection,
                query=query_vector,
                limit=top_k,
            )

        return [
            RetrievedChunk(
                chunk_id=hit.payload["chunk_id"],
                text=hit.payload["text"],
                source=hit.payload["source"],
                score=hit.score,
                metadata=hit.payload.get("metadata", {}),
                page=hit.payload.get("page", 0),
            )
            for hit in response.points
        ]
