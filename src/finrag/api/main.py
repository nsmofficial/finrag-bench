"""FastAPI app.

Endpoints:
  GET  /healthz             — health probe
  POST /query               — answer a question (non-streaming)
  POST /query/stream        — same, SSE-streamed tokens
  POST /retrieve            — return retrieved chunks only (no LLM call)
  GET  /strategies          — list available strategies

The app holds a *single* indexed corpus in memory across requests. For multi-tenant
or large-scale deployments swap the InMemoryRegistry below for a Postgres-backed one.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from sse_starlette.sse import EventSourceResponse

from finrag import __version__
from finrag.api.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse,
    RetrievedChunkSchema,
)
from finrag.config import get_settings
from finrag.embeddings.factory import build_embedder
from finrag.generation.pipeline import RAGPipeline
from finrag.llm.factory import build_llm
from finrag.logging import configure_logging, get_logger
from finrag.observability.tracing import setup_tracing
from finrag.retrieval import ALL_STRATEGIES
from finrag.retrieval.base import RetrievalContext
from finrag.retrieval.factory import build_retriever
from finrag.types import Chunk
from finrag.vectorstore.factory import build_vector_store


log = get_logger(__name__)


class AppState:
    chunks: list[Chunk] = []
    ctx: RetrievalContext | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    setup_tracing()
    settings = get_settings()
    log.info("api.startup", version=__version__)
    embedder = build_embedder(settings.finrag_default_embedder)
    store = build_vector_store(settings.finrag_vector_backend)
    llm = build_llm(settings.finrag_default_llm)
    AppState.ctx = RetrievalContext(
        chunks=AppState.chunks,
        vector_store=store,
        embedder=embedder,
        llm=llm,
        collection="finrag",
    )
    yield
    log.info("api.shutdown")


app = FastAPI(
    title="FinRAG-Bench API",
    version=__version__,
    description="RAG over SEC filings — query, stream, retrieve, benchmark.",
    lifespan=lifespan,
)


@app.get("/healthz", response_model=HealthResponse)
async def healthz() -> HealthResponse:
    return HealthResponse(version=__version__, chunks_indexed=len(AppState.chunks))


@app.get("/strategies")
async def strategies() -> dict[str, list[str]]:
    return {"strategies": list(ALL_STRATEGIES)}


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest) -> QueryResponse:
    pipeline = _build_pipeline(req.strategy, req.top_k)
    result = await pipeline.answer("ad-hoc", req.question)
    return QueryResponse(
        answer=result.answer,
        retrieved=[
            RetrievedChunkSchema(
                chunk_id=rc.chunk.chunk_id,
                score=rc.score,
                rank=rc.rank,
                text=rc.chunk.text,
                cik=rc.chunk.cik,
                form=rc.chunk.form,
                fiscal_year=rc.chunk.fiscal_year,
                fiscal_period=rc.chunk.fiscal_period,
                section_id=rc.chunk.section_id,
            )
            for rc in result.retrieved
        ],
        latency_ms=result.latency_ms,
        model=result.model,
        strategy=result.retriever_name,
        abstained=result.abstained,
    )


@app.post("/query/stream")
async def query_stream(req: QueryRequest):
    pipeline = _build_pipeline(req.strategy, req.top_k)
    retrieved = await pipeline.retriever.retrieve(req.question, top_k=req.top_k)
    prompt = pipeline._format_prompt(req.question, retrieved)

    async def gen():
        # First, ship retrieved metadata so the UI can render citations early
        yield {
            "event": "retrieved",
            "data": json.dumps(
                [
                    {"rank": rc.rank, "chunk_id": rc.chunk.chunk_id, "score": rc.score}
                    for rc in retrieved
                ]
            ),
        }
        from finrag.llm.base import Message

        async for tok in pipeline.llm.stream(
            [Message(role="user", content=prompt)], temperature=0.0, max_tokens=600
        ):
            yield {"event": "token", "data": tok}
        yield {"event": "done", "data": "[DONE]"}

    return EventSourceResponse(gen())


@app.post("/retrieve")
async def retrieve_only(req: QueryRequest) -> dict[str, Any]:
    if AppState.ctx is None:
        raise HTTPException(503, "context not initialised")
    retriever = build_retriever(req.strategy, AppState.ctx)
    rcs = await retriever.retrieve(req.question, top_k=req.top_k, filters=req.filters)
    return {
        "retrieved": [
            {
                "chunk_id": rc.chunk.chunk_id,
                "score": rc.score,
                "rank": rc.rank,
                "text": rc.chunk.text,
                "cik": rc.chunk.cik,
                "section_id": rc.chunk.section_id,
            }
            for rc in rcs
        ]
    }


def _build_pipeline(strategy: str, top_k: int) -> RAGPipeline:
    if AppState.ctx is None or AppState.ctx.llm is None:
        raise HTTPException(503, "context not initialised")
    if strategy not in ALL_STRATEGIES:
        raise HTTPException(400, f"unknown strategy: {strategy}")
    retriever = build_retriever(strategy, AppState.ctx)
    return RAGPipeline(retriever=retriever, llm=AppState.ctx.llm, top_k=top_k)
