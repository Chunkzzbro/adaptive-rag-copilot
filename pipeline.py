"""Pipeline orchestrator — Phase 1 (baseline RAG) + Phase 2 (hybrid + structured + reranker)."""
import time
from pathlib import Path

import structlog

from config.logging_config import setup_logging
from config.settings import settings
from ingestion.loader import DocumentLoader
from ingestion.chunker import SemanticChunker
from ingestion.embedder import Embedder
from ingestion.metadata_extractor import MetadataExtractor
from retrieval.dense import DenseRetriever
from retrieval.sparse import SparseRetriever
from retrieval.hybrid import HybridRetriever
from retrieval.structured import StructuredRetriever
from retrieval.reranker import CrossEncoderReranker
from generation.generator import Generator
from generation.guardrails import GuardrailChecker
from evaluation.confidence import ConfidenceScorer

setup_logging()
log = structlog.get_logger()


class Phase1Pipeline:
    """Baseline RAG: dense vector search → generation."""

    def __init__(self):
        self.embedder = Embedder()
        self.retriever = DenseRetriever(self.embedder, qdrant_client=self.embedder.qdrant)
        self.generator = Generator()
        self.guardrail = GuardrailChecker()
        self.scorer = ConfidenceScorer()

    def ingest(self, path: str) -> int:
        loader = DocumentLoader()
        chunker = SemanticChunker(
            target_tokens=settings.chunk_target_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
        )
        p = Path(path)
        docs = loader.load_directory(p) if p.is_dir() else loader.load(p)
        chunks = chunker.chunk(docs)
        self.embedder.embed_and_store(chunks)
        log.info("ingest_complete", path=path, chunks=len(chunks))
        return len(chunks)

    def query(self, query: str) -> dict:
        start = time.perf_counter()

        chunks = self.retriever.retrieve(query)
        confidence = self.scorer.score(query, chunks)
        result = self.generator.generate(query, chunks)
        grounded = self.guardrail.is_grounded(result.answer, chunks)

        latency_ms = (time.perf_counter() - start) * 1000

        log.info(
            "query_complete",
            query=query[:60],
            strategy="rag",
            confidence=round(confidence, 3),
            latency_ms=round(latency_ms, 1),
            grounded=grounded,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cache_hit=result.cache_hit,
        )

        return {
            "answer": result.answer,
            "sources": [
                {
                    "chunk_id": c.chunk_id,
                    "text": c.text,
                    "source": c.source,
                    "score": round(c.score, 4),
                }
                for c in chunks
            ],
            "strategy_used": "rag",
            "confidence": round(confidence, 3),
            "latency_ms": round(latency_ms, 1),
            "retry_count": 0,
            "grounded": grounded,
        }


class Phase2Pipeline:
    """Phase 2: hybrid search + structured retrieval + cross-encoder reranker."""

    def __init__(self, use_reranker: bool = True):
        self.embedder = Embedder()
        self.dense = DenseRetriever(self.embedder, qdrant_client=self.embedder.qdrant)
        self.sparse = SparseRetriever()
        self.hybrid = HybridRetriever(self.dense, self.sparse)
        self.structured = StructuredRetriever(self.dense)
        self.reranker = CrossEncoderReranker() if use_reranker else None
        self.generator = Generator()
        self.guardrail = GuardrailChecker()
        self.scorer = ConfidenceScorer()
        self.metadata_extractor = MetadataExtractor()

    def ingest(self, path: str, contextual: bool = False) -> int:
        loader = DocumentLoader()
        chunker = SemanticChunker(
            target_tokens=settings.chunk_target_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
        )
        p = Path(path)
        docs = loader.load_directory(p) if p.is_dir() else loader.load(p)
        chunks = chunker.chunk(docs)

        self.embedder.embed_and_store(chunks, contextual=contextual)
        self.sparse.build_index(chunks)
        self.sparse.save_index()

        metadata = self.metadata_extractor.extract(chunks)
        self.metadata_extractor.store(metadata)

        log.info("ingest_complete_phase2", path=path, chunks=len(chunks), contextual=contextual)
        return len(chunks)

    def query(self, query: str, strategy: str = "hybrid") -> dict:
        start = time.perf_counter()

        if strategy == "hybrid":
            chunks = self.hybrid.retrieve(query)
        elif strategy == "structured":
            chunks = self.structured.retrieve(query)
        else:
            chunks = self.dense.retrieve(query)

        if self.reranker and chunks:
            chunks = self.reranker.rerank(query, chunks)

        confidence = self.scorer.score(query, chunks)
        result = self.generator.generate(query, chunks)
        grounded = self.guardrail.is_grounded(result.answer, chunks)
        latency_ms = (time.perf_counter() - start) * 1000

        log.info(
            "query_complete",
            query=query[:60],
            strategy=strategy,
            confidence=round(confidence, 3),
            latency_ms=round(latency_ms, 1),
            grounded=grounded,
        )

        return {
            "answer": result.answer,
            "sources": [
                {
                    "chunk_id": c.chunk_id,
                    "text": c.text,
                    "source": c.source,
                    "score": round(c.score, 4),
                }
                for c in chunks
            ],
            "strategy_used": strategy,
            "confidence": round(confidence, 3),
            "latency_ms": round(latency_ms, 1),
            "retry_count": 0,
            "grounded": grounded,
        }
