from typing import List, Optional, Literal
from pydantic import BaseModel, Field


StrategyName = Literal["rag", "hybrid", "structured"]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    strategy: Optional[StrategyName] = Field(
        None, description="Override routing: 'rag' | 'hybrid' | 'structured' | None (auto)"
    )


class SourceChunk(BaseModel):
    chunk_id: str
    text: str
    source: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    strategy_used: str
    confidence: float
    latency_ms: float
    retry_count: int
    grounded: bool
    gave_up: bool = False
    final_query: Optional[str] = None


class IngestResponse(BaseModel):
    status: str
    chunks_created: int
    source: str


class MetricsSummary(BaseModel):
    total_queries: int
    avg_confidence: float
    avg_latency_ms: float
    avg_retry_count: float
    strategy_breakdown: dict[str, int]
    low_confidence_rate: float
    grounded_rate: float
    gave_up_rate: float


class HealthResponse(BaseModel):
    status: str
    llm_backend: str
    chat_model: str
    embedding_model: str
    qdrant_mode: str
