"""Phase 1 pipeline: baseline RAG (dense vector search → Claude generation)."""
import time
from pathlib import Path

import structlog

from config.logging_config import setup_logging
from config.settings import settings
from ingestion.loader import DocumentLoader
from ingestion.chunker import SemanticChunker
from ingestion.embedder import Embedder
from retrieval.dense import DenseRetriever
from generation.generator import Generator
from generation.guardrails import GuardrailChecker
from evaluation.confidence import ConfidenceScorer

setup_logging()
log = structlog.get_logger()


class Phase1Pipeline:
    """Baseline RAG pipeline for Phase 1 evaluation and benchmarking."""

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
