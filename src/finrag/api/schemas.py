"""Request/response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    strategy: str = Field("hybrid_rerank", description="One of finrag.retrieval.ALL_STRATEGIES")
    top_k: int = Field(6, ge=1, le=50)
    filters: dict[str, Any] | None = None


class RetrievedChunkSchema(BaseModel):
    chunk_id: str
    score: float
    rank: int
    text: str
    cik: str
    form: str
    fiscal_year: int
    fiscal_period: str
    section_id: str


class QueryResponse(BaseModel):
    answer: str
    retrieved: list[RetrievedChunkSchema]
    latency_ms: float
    model: str
    strategy: str
    abstained: bool


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    chunks_indexed: int
