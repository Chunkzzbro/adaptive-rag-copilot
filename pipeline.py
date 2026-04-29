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
from retrieval.router import QueryRouter
from agent.loop import AgentLoop
from generation.generator import Generator
from generation.prompts import FALLBACK_RESPONSE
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


class Phase3Pipeline:
    """Phase 3: query routing → agent retry loop → reranker → generation → guardrail."""

    def __init__(self):
        self.embedder = Embedder()
        self.dense = DenseRetriever(self.embedder, qdrant_client=self.embedder.qdrant)
        self.sparse = SparseRetriever()
        # Auto-load saved BM25 pickle so the server can serve hybrid/structured
        # queries after a restart without requiring re-ingestion.
        from retrieval.sparse import BM25_INDEX_PATH
        if BM25_INDEX_PATH.exists():
            try:
                self.sparse.load_index()
            except Exception as e:
                log.warning("bm25_autoload_failed", error=str(e))
        self.hybrid = HybridRetriever(self.dense, self.sparse)
        self.structured = StructuredRetriever(self.dense)
        self.reranker = CrossEncoderReranker()
        self.scorer = ConfidenceScorer()
        self.router = QueryRouter(self.dense, self.hybrid, self.structured)
        # Reranker runs inside the agent loop so confidence scoring uses
        # consistent cross-encoder scores regardless of which retriever ran
        self.agent = AgentLoop(self.router, self.scorer, reranker=self.reranker)
        self.generator = Generator()
        self.guardrail = GuardrailChecker()
        self.metadata_extractor = MetadataExtractor()

    def ingest(
        self,
        path: str,
        contextual: bool = False,
        extract_metadata: bool = True,
    ) -> int:
        """
        extract_metadata: when False, skip the per-chunk LLM metadata extraction.
        Metadata is only used by the structured retrieval strategy; skipping it
        massively speeds up ingestion on local LLMs (~5s/chunk → 0).
        """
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

        if extract_metadata:
            metadata = self.metadata_extractor.extract(chunks)
            self.metadata_extractor.store(metadata)
        else:
            log.info("metadata_extraction_skipped", chunks=len(chunks))

        log.info(
            "ingest_complete_phase3",
            path=path,
            chunks=len(chunks),
            contextual=contextual,
            extract_metadata=extract_metadata,
        )
        return len(chunks)

    def query(self, query: str, strategy_override: str | None = None) -> dict:
        """
        strategy_override: when set ('rag' | 'hybrid' | 'structured'), bypasses the
        classifier/router and runs a one-shot retrieve → rerank → generate without
        agent retries. Useful for direct strategy comparison.
        """
        if strategy_override:
            return self._query_direct(query, strategy_override)

        start = time.perf_counter()

        agent_result = self.agent.run(query)

        # If agent gave up, short-circuit to fallback response — but surface the
        # last-attempt chunks as sources so the user can inspect what was retrieved
        # (e.g., to spot bad PDF extraction without having to use a strategy override).
        if agent_result.gave_up or not agent_result.chunks:
            latency_ms = (time.perf_counter() - start) * 1000
            log.info(
                "query_gave_up",
                query=query[:60],
                strategy=agent_result.strategy,
                retry_count=agent_result.retry_count,
                confidence=round(agent_result.confidence, 3),
                latency_ms=round(latency_ms, 1),
            )
            return {
                "answer": FALLBACK_RESPONSE,
                "sources": [
                    {
                        "chunk_id": c.chunk_id,
                        "text": c.text,
                        "source": c.source,
                        "score": round(c.score, 4),
                    }
                    for c in agent_result.chunks
                ],
                "strategy_used": agent_result.strategy,
                "confidence": round(agent_result.confidence, 3),
                "latency_ms": round(latency_ms, 1),
                "retry_count": agent_result.retry_count,
                "grounded": False,
                "final_query": agent_result.final_query,
                "gave_up": True,
            }

        # Chunks are already reranked inside the agent loop
        reranked = agent_result.chunks
        gen_result = self.generator.generate(agent_result.final_query, reranked)
        grounded = self.guardrail.is_grounded(gen_result.answer, reranked)
        latency_ms = (time.perf_counter() - start) * 1000

        log.info(
            "query_complete",
            query=query[:60],
            final_query=agent_result.final_query[:60],
            strategy=agent_result.strategy,
            confidence=round(agent_result.confidence, 3),
            retry_count=agent_result.retry_count,
            grounded=grounded,
            latency_ms=round(latency_ms, 1),
            input_tokens=gen_result.input_tokens,
            output_tokens=gen_result.output_tokens,
            cache_hit=gen_result.cache_hit,
        )

        return {
            "answer": gen_result.answer,
            "sources": [
                {
                    "chunk_id": c.chunk_id,
                    "text": c.text,
                    "source": c.source,
                    "score": round(c.score, 4),
                }
                for c in reranked
            ],
            "strategy_used": agent_result.strategy,
            "confidence": round(agent_result.confidence, 3),
            "latency_ms": round(latency_ms, 1),
            "retry_count": agent_result.retry_count,
            "grounded": grounded,
            "final_query": agent_result.final_query,
            "gave_up": False,
        }

    def _query_direct(self, query: str, strategy: str) -> dict:
        """One-shot direct retrieval with a forced strategy (no router, no agent retry)."""
        start = time.perf_counter()
        retriever = self.router.retrievers.get(strategy)
        if retriever is None:
            raise ValueError(f"Unknown strategy: {strategy!r}. Expected one of {list(self.router.retrievers)}.")

        chunks = retriever.retrieve(query)
        if chunks:
            chunks = self.reranker.rerank(query, chunks)
        confidence = self.scorer.score(query, chunks)

        if not chunks:
            latency_ms = (time.perf_counter() - start) * 1000
            return {
                "answer": FALLBACK_RESPONSE,
                "sources": [],
                "strategy_used": strategy,
                "confidence": round(confidence, 3),
                "latency_ms": round(latency_ms, 1),
                "retry_count": 0,
                "grounded": False,
                "final_query": query,
                "gave_up": True,
            }

        gen_result = self.generator.generate(query, chunks)
        grounded = self.guardrail.is_grounded(gen_result.answer, chunks)
        latency_ms = (time.perf_counter() - start) * 1000

        log.info(
            "query_direct_complete",
            query=query[:60],
            strategy=strategy,
            confidence=round(confidence, 3),
            grounded=grounded,
            latency_ms=round(latency_ms, 1),
        )

        return {
            "answer": gen_result.answer,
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
            "final_query": query,
            "gave_up": False,
        }
