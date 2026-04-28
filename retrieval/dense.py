from dataclasses import dataclass
from typing import List

import structlog
from qdrant_client import QdrantClient

from config.settings import settings

log = structlog.get_logger()


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    source: str
    score: float
    metadata: dict
    page: int = 0


class DenseRetriever:
    def __init__(self, embedder, qdrant_client: QdrantClient | None = None):
        # Reuse an existing client if provided (required in local mode — only one lock allowed)
        if qdrant_client is not None:
            self.qdrant = qdrant_client
        elif settings.qdrant_mode == "local":
            self.qdrant = QdrantClient(path=settings.qdrant_local_path)
        else:
            self.qdrant = QdrantClient(url=settings.qdrant_url)
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int | None = None) -> List[RetrievedChunk]:
        top_k = top_k or settings.top_k_retrieve
        query_vector = self.embedder.embed_query(query)
        results = self._search(query_vector, top_k)
        log.info("dense_retrieval", query=query[:60], results=len(results))
        return results

    def _search(self, query_vector: List[float], top_k: int) -> List[RetrievedChunk]:
        response = self.qdrant.query_points(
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

