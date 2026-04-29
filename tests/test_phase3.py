"""Phase 3 unit tests: QueryRouter dispatch + AgentLoop retry/give-up/success paths."""
from dataclasses import dataclass
from typing import List

import pytest

from retrieval.dense import RetrievedChunk
from retrieval.router import QueryRouter
from agent.loop import AgentLoop, AgentResult
from config.settings import settings


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class _FakeRetriever:
    """Stand-in retriever that records calls and returns canned chunks."""
    def __init__(self, name: str, chunks: List[RetrievedChunk] | None = None):
        self.name = name
        self._chunks = chunks if chunks is not None else []
        self.calls: List[str] = []

    def retrieve(self, query: str, top_k: int | None = None):
        self.calls.append(query)
        return self._chunks


def _chunk(chunk_id: str, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id, text=f"text {chunk_id}", source="t.txt", score=score, metadata={}
    )


# ---------------------------------------------------------------------------
# QueryRouter
# ---------------------------------------------------------------------------

class TestQueryRouter:
    def setup_method(self):
        self.dense = _FakeRetriever("dense", [_chunk("d1")])
        self.hybrid = _FakeRetriever("hybrid", [_chunk("h1")])
        self.structured = _FakeRetriever("structured", [_chunk("s1")])
        self.router = QueryRouter(self.dense, self.hybrid, self.structured)

    def test_entity_query_routes_to_structured(self):
        chunks, strategy = self.router.route("What is BERT?")
        assert strategy == "structured"
        assert chunks[0].chunk_id == "s1"
        assert len(self.structured.calls) == 1
        assert len(self.dense.calls) == 0
        assert len(self.hybrid.calls) == 0

    def test_analytical_query_routes_to_hybrid(self):
        chunks, strategy = self.router.route("Compare BERT and GPT")
        assert strategy == "hybrid"
        assert chunks[0].chunk_id == "h1"
        assert len(self.hybrid.calls) == 1

    def test_general_query_routes_to_rag(self):
        chunks, strategy = self.router.route(
            "Large language models are typically trained using massive corpora and autoregressive objectives"
        )
        assert strategy == "rag"
        assert chunks[0].chunk_id == "d1"
        assert len(self.dense.calls) == 1


# ---------------------------------------------------------------------------
# AgentLoop helpers
# ---------------------------------------------------------------------------

class _FakeRouter:
    """Returns (chunks, strategy) tuples in sequence per call."""
    def __init__(self, sequence: List[tuple]):
        self.sequence = list(sequence)
        self.calls: List[str] = []

    def route(self, query: str):
        self.calls.append(query)
        if not self.sequence:
            return [], "rag"
        return self.sequence.pop(0)


class _FakeScorer:
    """Returns confidence scores in sequence per call."""
    def __init__(self, scores: List[float]):
        self.scores = list(scores)
        self.calls = 0

    def score(self, query: str, chunks):
        self.calls += 1
        if not self.scores:
            return 0.0
        return self.scores.pop(0)


class _StubAgent(AgentLoop):
    """AgentLoop that returns a deterministic rewritten query (no LLM call)."""
    def __init__(self, router, scorer, rewrites: List[str] | None = None):
        super().__init__(router, scorer)
        self._rewrites = list(rewrites) if rewrites else []
        self.rewrite_calls = 0

    def _rewrite_query(self, query: str) -> str:
        self.rewrite_calls += 1
        if self._rewrites:
            return self._rewrites.pop(0)
        return f"REWRITTEN({query})"


# ---------------------------------------------------------------------------
# AgentLoop
# ---------------------------------------------------------------------------

class TestAgentLoop:
    def test_high_confidence_first_try_no_retry(self):
        router = _FakeRouter([( [_chunk("a")], "hybrid" )])
        scorer = _FakeScorer([0.85])  # > 0.6 threshold
        agent = _StubAgent(router, scorer)

        result = agent.run("good query")

        assert result.gave_up is False
        assert result.retry_count == 0
        assert result.strategy == "hybrid"
        assert result.confidence == 0.85
        assert agent.rewrite_calls == 0
        assert len(router.calls) == 1

    def test_low_confidence_triggers_retry_then_succeeds(self):
        router = _FakeRouter([
            ([_chunk("a")], "rag"),       # attempt 1: low
            ([_chunk("b")], "hybrid"),    # attempt 2: high
        ])
        scorer = _FakeScorer([0.3, 0.8])
        agent = _StubAgent(router, scorer, rewrites=["better query"])

        result = agent.run("vague query")

        assert result.gave_up is False
        assert result.retry_count == 1
        assert result.strategy == "hybrid"
        assert result.final_query == "better query"
        assert agent.rewrite_calls == 1
        assert len(router.calls) == 2
        # Confirm rewritten query was actually used
        assert router.calls[0] == "vague query"
        assert router.calls[1] == "better query"

    def test_persistent_low_confidence_gives_up(self):
        # All attempts return low confidence
        router = _FakeRouter([
            ([_chunk("a")], "rag"),
            ([_chunk("b")], "rag"),
            ([_chunk("c")], "rag"),
        ])
        scorer = _FakeScorer([0.2, 0.25, 0.3])
        agent = _StubAgent(router, scorer)

        result = agent.run("hopeless query")

        assert result.gave_up is True
        # Last-attempt chunks are returned (not empty) so callers can surface them
        assert len(result.chunks) == 1
        assert result.chunks[0].chunk_id == "c"
        assert result.retry_count == settings.max_agent_retries + 1
        # Rewrites happen on attempts 1 and 2 but not on the final attempt
        assert agent.rewrite_calls == settings.max_agent_retries
        assert len(router.calls) == settings.max_agent_retries + 1

    def test_no_rewrite_on_final_attempt(self):
        """Even if final attempt fails, no rewrite is done after it (would be wasted)."""
        router = _FakeRouter([
            ([_chunk("a")], "rag"),
            ([_chunk("b")], "rag"),
            ([_chunk("c")], "rag"),
        ])
        scorer = _FakeScorer([0.1, 0.1, 0.1])
        agent = _StubAgent(router, scorer)

        agent.run("query")

        # max_agent_retries rewrites, not max_agent_retries + 1
        assert agent.rewrite_calls == settings.max_agent_retries

    def test_borderline_confidence_above_threshold_succeeds(self):
        router = _FakeRouter([( [_chunk("a")], "rag" )])
        scorer = _FakeScorer([settings.confidence_threshold])  # exactly at threshold
        agent = _StubAgent(router, scorer)

        result = agent.run("query")

        assert result.gave_up is False
        assert result.confidence == settings.confidence_threshold

    def test_reranker_is_called_per_iteration_when_provided(self):
        """Reranker must run inside each loop iteration so confidence is comparable across strategies."""
        class _FakeReranker:
            def __init__(self):
                self.calls = 0
            def rerank(self, query, chunks):
                self.calls += 1
                return chunks  # passthrough — we just count calls

        router = _FakeRouter([
            ([_chunk("a")], "rag"),
            ([_chunk("b")], "hybrid"),
            ([_chunk("c")], "structured"),
        ])
        scorer = _FakeScorer([0.1, 0.2, 0.3])  # all below threshold → 3 attempts
        reranker = _FakeReranker()
        agent = _StubAgent(router, scorer)
        agent.reranker = reranker  # inject without rebuilding

        agent.run("query")

        # Reranker called once per iteration (3 iterations)
        assert reranker.calls == 3

    def test_reranker_skipped_when_chunks_empty(self):
        class _FakeReranker:
            def __init__(self):
                self.calls = 0
            def rerank(self, query, chunks):
                self.calls += 1
                return chunks

        router = _FakeRouter([([], "rag"), ([], "rag"), ([], "rag")])
        scorer = _FakeScorer([0.0, 0.0, 0.0])
        reranker = _FakeReranker()
        agent = _StubAgent(router, scorer)
        agent.reranker = reranker

        agent.run("query")

        # Reranker not called when chunks are empty
        assert reranker.calls == 0

    def test_agent_result_records_strategy_on_give_up(self):
        router = _FakeRouter([
            ([_chunk("a")], "structured"),
            ([_chunk("b")], "hybrid"),
            ([_chunk("c")], "rag"),
        ])
        scorer = _FakeScorer([0.1, 0.1, 0.1])
        agent = _StubAgent(router, scorer)

        result = agent.run("query")

        # Strategy reflects the last attempt's strategy
        assert result.strategy == "rag"
        assert result.gave_up is True
