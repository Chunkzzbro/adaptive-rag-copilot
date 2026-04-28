from typing import List

import structlog

from .dense import DenseRetriever, RetrievedChunk
from .sparse import SparseRetriever
from config.settings import settings

log = structlog.get_logger()

RRF_K = 60


class HybridRetriever:
    def __init__(self, dense: DenseRetriever, sparse: SparseRetriever):
        self.dense = dense
        self.sparse = sparse

    def retrieve(self, query: str, top_k: int | None = None) -> List[RetrievedChunk]:
        top_k = top_k or settings.top_k_retrieve
        dense_results = self.dense.retrieve(query, top_k=top_k)
        sparse_results = self.sparse.retrieve(query, top_k=top_k)
        fused = self._reciprocal_rank_fusion(dense_results, sparse_results, top_k)
        log.info("hybrid_retrieval", query=query[:60], results=len(fused))
        return fused

    def _reciprocal_rank_fusion(
        self,
        dense_results: List[RetrievedChunk],
        sparse_results: List[RetrievedChunk],
        top_k: int,
    ) -> List[RetrievedChunk]:
        raise NotImplementedError
