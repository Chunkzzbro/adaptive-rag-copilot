from typing import List, Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    strategy: Optional[str] = Field(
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


class IngestResponse(BaseModel):
    status: str
    chunks_created: int
    source: str


class MetricsSummary(BaseModel):
    total_queries: int
    avg_confidence: float
    avg_latency_ms: float
    strategy_breakdown: dict[str, int]
    low_confidence_rate: float
