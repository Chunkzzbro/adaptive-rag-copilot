"""Phase 4 tests: FastAPI endpoints with dependency-overridden fake pipeline."""
import io
from typing import List

import pytest
from fastapi.testclient import TestClient

from api.main import app, get_pipeline, get_metrics
from api.metrics import MetricsTracker


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class _FakePipeline:
    """Stand-in for Phase3Pipeline that doesn't load any real models."""

    def __init__(self):
        self.query_calls: List[tuple] = []
        self.ingest_calls: List[str] = []
        self.canned_response = {
            "answer": "Mocked answer.",
            "sources": [
                {"chunk_id": "c1", "text": "context", "source": "test.txt", "score": 0.9}
            ],
            "strategy_used": "rag",
            "confidence": 0.75,
            "latency_ms": 12.3,
            "retry_count": 0,
            "grounded": True,
            "gave_up": False,
            "final_query": None,
        }

    def query(self, q: str, strategy_override: str | None = None) -> dict:
        self.query_calls.append((q, strategy_override))
        result = dict(self.canned_response)
        if strategy_override:
            result["strategy_used"] = strategy_override
        return result

    def ingest(self, path: str, extract_metadata: bool = True) -> int:
        self.ingest_calls.append((path, extract_metadata))
        return 7


@pytest.fixture
def fake_pipeline():
    return _FakePipeline()


@pytest.fixture
def metrics_tracker():
    return MetricsTracker()


@pytest.fixture
def client(fake_pipeline, metrics_tracker):
    """TestClient with overridden pipeline + metrics dependencies (skips lifespan startup)."""
    app.dependency_overrides[get_pipeline] = lambda: fake_pipeline
    app.dependency_overrides[get_metrics] = lambda: metrics_tracker
    with TestClient(app) as c:
        # `with` triggers lifespan, but our overrides win for endpoints.
        # Lifespan still runs Phase3Pipeline init; for unit tests we want to skip it.
        yield c
    app.dependency_overrides.clear()


# To avoid Phase3Pipeline init during lifespan, use a plain TestClient (no `with`)
# which does NOT run lifespan. We use this for the focused endpoint tests below.

@pytest.fixture
def no_lifespan_client(fake_pipeline, metrics_tracker):
    app.dependency_overrides[get_pipeline] = lambda: fake_pipeline
    app.dependency_overrides[get_metrics] = lambda: metrics_tracker
    c = TestClient(app)  # no `with` → no lifespan
    yield c
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

class TestHealth:
    def test_returns_ok(self, no_lifespan_client):
        response = no_lifespan_client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert "chat_model" in body
        assert "embedding_model" in body
        assert "qdrant_mode" in body
        assert "llm_backend" in body


# ---------------------------------------------------------------------------
# /query
# ---------------------------------------------------------------------------

class TestQuery:
    def test_basic_query_returns_answer(self, no_lifespan_client, fake_pipeline):
        response = no_lifespan_client.post("/query", json={"query": "What is RAG?"})
        assert response.status_code == 200
        body = response.json()
        assert body["answer"] == "Mocked answer."
        assert body["strategy_used"] == "rag"
        assert body["confidence"] == 0.75
        assert body["grounded"] is True
        assert len(body["sources"]) == 1
        assert fake_pipeline.query_calls == [("What is RAG?", None)]

    def test_strategy_override_passed_to_pipeline(self, no_lifespan_client, fake_pipeline):
        response = no_lifespan_client.post(
            "/query", json={"query": "test", "strategy": "hybrid"}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["strategy_used"] == "hybrid"
        assert fake_pipeline.query_calls == [("test", "hybrid")]

    def test_empty_query_rejected(self, no_lifespan_client):
        response = no_lifespan_client.post("/query", json={"query": ""})
        assert response.status_code == 422

    def test_missing_query_rejected(self, no_lifespan_client):
        response = no_lifespan_client.post("/query", json={})
        assert response.status_code == 422

    def test_invalid_strategy_rejected(self, no_lifespan_client):
        response = no_lifespan_client.post(
            "/query", json={"query": "test", "strategy": "magic"}
        )
        assert response.status_code == 422

    def test_query_records_metrics(self, no_lifespan_client, metrics_tracker):
        no_lifespan_client.post("/query", json={"query": "first"})
        no_lifespan_client.post("/query", json={"query": "second"})
        summary = metrics_tracker.summary()
        assert summary["total_queries"] == 2
        assert summary["avg_confidence"] == 0.75


# ---------------------------------------------------------------------------
# /ingest
# ---------------------------------------------------------------------------

class TestIngest:
    def test_ingest_txt_file(self, no_lifespan_client, fake_pipeline):
        files = {"file": ("doc.txt", io.BytesIO(b"some content"), "text/plain")}
        response = no_lifespan_client.post("/ingest", files=files)
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["chunks_created"] == 7
        assert body["source"] == "doc.txt"
        # Pipeline.ingest received the saved path (not the original filename)
        assert len(fake_pipeline.ingest_calls) == 1
        path, extract_metadata = fake_pipeline.ingest_calls[0]
        assert path.endswith("doc.txt")
        assert extract_metadata is True  # default

    def test_ingest_with_metadata_disabled(self, no_lifespan_client, fake_pipeline):
        files = {"file": ("doc.txt", io.BytesIO(b"x"), "text/plain")}
        response = no_lifespan_client.post(
            "/ingest", files=files, data={"extract_metadata": "false"}
        )
        assert response.status_code == 200
        _, extract_metadata = fake_pipeline.ingest_calls[0]
        assert extract_metadata is False

    def test_ingest_unsupported_extension_rejected(self, no_lifespan_client):
        files = {"file": ("doc.docx", io.BytesIO(b"x"), "application/octet-stream")}
        response = no_lifespan_client.post("/ingest", files=files)
        assert response.status_code == 400
        assert "Unsupported" in response.json()["detail"]

    def test_ingest_failure_returns_500(self, no_lifespan_client, fake_pipeline):
        def boom(path, extract_metadata=True):
            raise RuntimeError("disk full")
        fake_pipeline.ingest = boom
        files = {"file": ("doc.txt", io.BytesIO(b"x"), "text/plain")}
        response = no_lifespan_client.post("/ingest", files=files)
        assert response.status_code == 500
        assert "disk full" in response.json()["detail"]


# ---------------------------------------------------------------------------
# /metrics
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_empty_metrics(self, no_lifespan_client):
        response = no_lifespan_client.get("/metrics")
        assert response.status_code == 200
        body = response.json()
        assert body["total_queries"] == 0
        assert body["avg_confidence"] == 0.0
        assert body["strategy_breakdown"] == {}

    def test_metrics_after_queries(self, no_lifespan_client, metrics_tracker):
        no_lifespan_client.post("/query", json={"query": "a"})
        no_lifespan_client.post("/query", json={"query": "b", "strategy": "hybrid"})
        no_lifespan_client.post("/query", json={"query": "c", "strategy": "structured"})

        response = no_lifespan_client.get("/metrics")
        body = response.json()
        assert body["total_queries"] == 3
        assert body["strategy_breakdown"] == {"rag": 1, "hybrid": 1, "structured": 1}
        assert body["grounded_rate"] == 1.0
        assert body["gave_up_rate"] == 0.0


# ---------------------------------------------------------------------------
# MetricsTracker (unit-level)
# ---------------------------------------------------------------------------

class TestMetricsTracker:
    def test_low_confidence_rate(self):
        tracker = MetricsTracker()
        tracker.record({"strategy_used": "rag", "confidence": 0.3, "latency_ms": 100, "retry_count": 0, "grounded": False, "gave_up": False})
        tracker.record({"strategy_used": "rag", "confidence": 0.9, "latency_ms": 200, "retry_count": 0, "grounded": True, "gave_up": False})
        summary = tracker.summary()
        assert summary["total_queries"] == 2
        # One below 0.6 threshold
        assert summary["low_confidence_rate"] == 0.5
        assert summary["grounded_rate"] == 0.5

    def test_gave_up_rate(self):
        tracker = MetricsTracker()
        tracker.record({"strategy_used": "rag", "confidence": 0.0, "latency_ms": 50, "retry_count": 3, "grounded": False, "gave_up": True})
        tracker.record({"strategy_used": "hybrid", "confidence": 0.8, "latency_ms": 150, "retry_count": 0, "grounded": True, "gave_up": False})
        summary = tracker.summary()
        assert summary["gave_up_rate"] == 0.5
        assert summary["avg_retry_count"] == 1.5

    def test_reset(self):
        tracker = MetricsTracker()
        tracker.record({"strategy_used": "rag", "confidence": 0.5, "latency_ms": 100, "retry_count": 0, "grounded": True, "gave_up": False})
        tracker.reset()
        assert tracker.summary()["total_queries"] == 0
