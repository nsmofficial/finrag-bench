"""Boot the FastAPI app and hit each endpoint via httpx.AsyncClient + ASGI transport.

The app's lifespan would normally spin up real Anthropic + OpenAI + Qdrant clients.
We monkeypatch the factory functions to inject mocks before the lifespan runs."""

from __future__ import annotations

import pytest

faiss = pytest.importorskip("faiss", reason="faiss-cpu not installed")
fastapi = pytest.importorskip("fastapi", reason="fastapi not installed")

import httpx  # noqa: E402

from finrag.api import main as api_main  # noqa: E402
from finrag.types import Chunk  # noqa: E402
from finrag.vectorstore.faiss_store import FaissStore  # noqa: E402
from tests.test_integration import HashingEmbedder, MockLLM  # noqa: E402


@pytest.fixture(autouse=True)
def patch_providers(monkeypatch):
    """Replace LLM/embedder/vectorstore factories with mocks for the lifespan call."""
    monkeypatch.setattr(api_main, "build_llm", lambda d: MockLLM())
    monkeypatch.setattr(api_main, "build_embedder", lambda d: HashingEmbedder(64))
    monkeypatch.setattr(api_main, "build_vector_store", lambda b=None: FaissStore())

    # Pre-populate AppState.chunks so /retrieve has something to work with
    chunks = [
        Chunk(
            chunk_id="c-001",
            text="Apple net sales were $383.3 billion in fiscal 2023.",
            cik="0000320193",
            accession_number="acc-1",
            form="10-K",
            fiscal_year=2023,
            fiscal_period="FY",
            section_id="item_8",
        ),
        Chunk(
            chunk_id="c-002",
            text="Microsoft revenue was $211.9 billion in fiscal 2023.",
            cik="0000789019",
            accession_number="acc-2",
            form="10-K",
            fiscal_year=2023,
            fiscal_period="FY",
            section_id="item_7",
        ),
    ]
    api_main.AppState.chunks = chunks


@pytest.mark.asyncio
async def test_healthz_responds():
    transport = httpx.ASGITransport(app=api_main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with api_main.app.router.lifespan_context(api_main.app):
            r = await client.get("/healthz")
            assert r.status_code == 200
            data = r.json()
            assert data["status"] == "ok"
            assert "version" in data
            assert data["chunks_indexed"] == 2


@pytest.mark.asyncio
async def test_strategies_endpoint():
    transport = httpx.ASGITransport(app=api_main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with api_main.app.router.lifespan_context(api_main.app):
            r = await client.get("/strategies")
            assert r.status_code == 200
            data = r.json()
            assert "strategies" in data
            assert "bm25" in data["strategies"]
            assert "hybrid_rerank" in data["strategies"]
            assert len(data["strategies"]) == 13


@pytest.mark.asyncio
async def test_retrieve_endpoint():
    """Hit /retrieve and check we get hydrated chunks back."""
    # We need the FAISS store inside RetrievalContext to be populated. Hook the
    # vector_store to upsert at startup.
    transport = httpx.ASGITransport(app=api_main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with api_main.app.router.lifespan_context(api_main.app):
            ctx = api_main.AppState.ctx
            assert ctx is not None
            await ctx.vector_store.ensure_collection(ctx.collection, ctx.embedder.dim)
            embs = await ctx.embedder.embed_texts([c.text for c in api_main.AppState.chunks])
            await ctx.vector_store.upsert(ctx.collection, api_main.AppState.chunks, embs)

            r = await client.post(
                "/retrieve",
                json={"question": "Apple net sales 2023", "strategy": "bm25", "top_k": 5},
            )
            assert r.status_code == 200, r.text
            data = r.json()
            assert "retrieved" in data
            assert len(data["retrieved"]) >= 1
            assert "Apple" in data["retrieved"][0]["text"]


@pytest.mark.asyncio
async def test_query_endpoint_full_rag():
    transport = httpx.ASGITransport(app=api_main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with api_main.app.router.lifespan_context(api_main.app):
            ctx = api_main.AppState.ctx
            assert ctx is not None
            await ctx.vector_store.ensure_collection(ctx.collection, ctx.embedder.dim)
            embs = await ctx.embedder.embed_texts([c.text for c in api_main.AppState.chunks])
            await ctx.vector_store.upsert(ctx.collection, api_main.AppState.chunks, embs)

            r = await client.post(
                "/query",
                json={"question": "Apple net sales 2023", "strategy": "bm25", "top_k": 3},
            )
            assert r.status_code == 200, r.text
            data = r.json()
            assert data["answer"]
            assert data["strategy"] == "bm25"
            assert data["model"] == "mock:llm"
            assert len(data["retrieved"]) >= 1


@pytest.mark.asyncio
async def test_query_unknown_strategy_returns_400():
    transport = httpx.ASGITransport(app=api_main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with api_main.app.router.lifespan_context(api_main.app):
            r = await client.post(
                "/query",
                json={"question": "test", "strategy": "totally_made_up", "top_k": 3},
            )
            assert r.status_code == 400


@pytest.mark.asyncio
async def test_query_validates_input():
    transport = httpx.ASGITransport(app=api_main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with api_main.app.router.lifespan_context(api_main.app):
            r = await client.post("/query", json={"question": "ab"})  # too short
            assert r.status_code == 422
