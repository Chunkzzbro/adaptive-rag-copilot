"""FastAPI app — endpoints for /ingest, /query, /metrics, /health."""
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
import structlog

from .models import (
    HealthResponse,
    IngestResponse,
    MetricsSummary,
    QueryRequest,
    QueryResponse,
)
from .metrics import MetricsTracker
from config.settings import settings
from pipeline import Phase3Pipeline

log = structlog.get_logger()

UPLOAD_DIR = Path("data/uploads")
ALLOWED_EXTS = {".pdf", ".txt"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("api_startup_begin")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    app.state.pipeline = Phase3Pipeline()
    app.state.metrics = MetricsTracker()
    log.info("api_startup_complete")
    yield
    log.info("api_shutdown")


app = FastAPI(
    title="Adaptive Knowledge Copilot",
    description="Production-grade adaptive RAG system with multi-strategy retrieval",
    version="1.0.0",
    lifespan=lifespan,
)


# --- Dependencies (overridable for tests) ---

def get_pipeline(request: Request) -> Phase3Pipeline:
    return request.app.state.pipeline


def get_metrics(request: Request) -> MetricsTracker:
    return request.app.state.metrics


# --- Endpoints ---

@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        llm_backend=settings.llm_backend,
        chat_model=settings.active_chat_model,
        embedding_model=settings.active_embedding_model,
        qdrant_mode=settings.qdrant_mode,
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    file: UploadFile = File(...),
    extract_metadata: bool = Form(True),
    pipeline: Phase3Pipeline = Depends(get_pipeline),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type {suffix!r}. Allowed: {sorted(ALLOWED_EXTS)}",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    save_path = UPLOAD_DIR / f"{uuid.uuid4().hex}_{file.filename}"
    try:
        with save_path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
    finally:
        file.file.close()

    try:
        chunks_created = pipeline.ingest(str(save_path), extract_metadata=extract_metadata)
    except Exception as e:
        log.error("ingest_failed", error=str(e), file=file.filename)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    log.info("ingest_complete", file=file.filename, chunks=chunks_created)
    return IngestResponse(
        status="ok",
        chunks_created=chunks_created,
        source=file.filename,
    )


@app.post("/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    pipeline: Phase3Pipeline = Depends(get_pipeline),
    metrics: MetricsTracker = Depends(get_metrics),
):
    try:
        result = pipeline.query(request.query, strategy_override=request.strategy)
    except Exception as e:
        log.error("query_failed", error=str(e), query=request.query[:60])
        raise HTTPException(status_code=500, detail=f"Query failed: {e}")

    metrics.record(result)
    return QueryResponse(**result)


@app.get("/metrics", response_model=MetricsSummary)
async def metrics_summary(metrics: MetricsTracker = Depends(get_metrics)):
    return MetricsSummary(**metrics.summary())
