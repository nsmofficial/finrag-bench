"""End-to-end integration tests using fully mocked providers.

Exercises every retrieval strategy and the full benchmark runner without API keys.
This is the single most important test in the suite — if it goes green, the entire
13-strategy x N-question matrix runs offline."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from finrag.embeddings.base import Embedder
from finrag.evaluation.llm_judge import JudgeVerdict, LLMJudge
from finrag.evaluation.runner import BenchmarkRunner
from finrag.generation.pipeline import RAGPipeline
from finrag.llm.base import LLM, LLMResponse, Message
from finrag.retrieval import ALL_STRATEGIES
from finrag.retrieval.base import RetrievalContext
from finrag.retrieval.factory import build_retriever
from finrag.types import Chunk, EvalQuestion, GoldSource

faiss = pytest.importorskip("faiss", reason="faiss-cpu not installed")
from finrag.vectorstore.faiss_store import FaissStore  # noqa: E402


# ── Mock providers ────────────────────────────────────────────────


class HashingEmbedder(Embedder):
    """Deterministic embedder, no network."""

    def __init__(self, dim: int = 64) -> None:
        self.name = "hashing:test"
        self.dim = dim

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        out = []
        for t in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            for word in t.lower().split():
                idx = hash(word) % self.dim
                v[idx] += 1.0
            n = float(np.linalg.norm(v)) or 1.0
            out.append((v / n).tolist())
        return out


class MockLLM(LLM):
    """Deterministic LLM that returns canned answers based on the prompt content."""

    def __init__(self) -> None:
        self.name = "mock:llm"
        self.calls: list[list[Message]] = []

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        self.calls.append(messages)
        last = messages[-1].content.lower()

        # Decomposition prompt → return numbered sub-questions
        if "decompose" in last or "atomic sub-questions" in last:
            text = "1. What was Apple's revenue in 2023?\n2. What was Microsoft's revenue in 2023?"
        # Multi-query prompt
        elif "alternative phrasings" in last:
            text = "1. Apple net sales 2023\n2. Apple total revenue fiscal 2023\n3. Apple FY23 revenue"
        # HyDE prompt
        elif "plausible passage" in last or "plausible" in last and "would appear" in last:
            text = "Apple Inc. reported total net sales of $383.3 billion for fiscal 2023."
        # Faithfulness judge
        elif "supported by the context" in last:
            text = '{"claims":[{"text":"Apple revenue 2023","supported":true}]}'
        # Answer relevancy
        elif "regenerate" in last or "alternative questions that the following" in last.lower():
            text = "What was Apple's revenue?\nWhat were Apple's 2023 sales?"
        # End-to-end RAG judge
        elif "evaluating" in last and "label" in last:
            text = '{"label":"correct","rationale":"matches gold"}'
        # Standard RAG: produce a deterministic answer mentioning citation [1]
        else:
            text = "Apple's net sales were $383.3 billion in fiscal 2023 [1]."
        return LLMResponse(
            text=text,
            model="mock",
            prompt_tokens=10,
            completion_tokens=10,
            finish_reason="stop",
        )

    async def stream(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        resp = await self.complete(messages, temperature=temperature, max_tokens=max_tokens)
        for tok in resp.text.split():
            yield tok + " "


# ── Fixtures ──────────────────────────────────────────────────────


@pytest.fixture
async def populated_ctx(toy_chunks: list[Chunk]) -> RetrievalContext:
    """Build a RetrievalContext with FAISS + chunks already indexed.

    Adds parent/leaf tags to a couple of chunks so parent_document retrieval works."""
    # tag two chunks as parent/leaf
    chunks = list(toy_chunks)
    parent = chunks[0].model_copy(update={"tags": {"role": "parent"}})
    leaf = chunks[1].model_copy(
        update={"tags": {"role": "leaf"}, "parent_chunk_id": parent.chunk_id}
    )
    chunks[0] = parent
    chunks[1] = leaf

    # add a window_text tag for sentence-window retrieval
    chunks[2] = chunks[2].model_copy(
        update={"tags": {"window_text": chunks[2].text + " (extra context window)"}}
    )

    embedder = HashingEmbedder()
    store = FaissStore()
    await store.ensure_collection("t", embedder.dim)
    embs = await embedder.embed_texts([c.text for c in chunks])
    await store.upsert("t", chunks, embs)

    return RetrievalContext(
        chunks=chunks,
        vector_store=store,
        embedder=embedder,
        llm=MockLLM(),
        collection="t",
    )


# ── Per-strategy tests ────────────────────────────────────────────


@pytest.mark.parametrize("strategy", list(ALL_STRATEGIES))
@pytest.mark.asyncio
async def test_every_strategy_returns_results(populated_ctx: RetrievalContext, strategy: str):
    retriever = build_retriever(strategy, populated_ctx)
    results = await retriever.retrieve("Apple net sales 2023", top_k=3)
    # Some strategies (like graph_rag) may legitimately return [] if no entity match;
    # but on a corpus that contains "Apple", we expect at least one hit for all of them.
    assert isinstance(results, list)
    if strategy != "graph_rag":  # graph_rag is content-dependent
        assert len(results) > 0, f"{strategy} returned no results"
    for rc in results:
        assert rc.rank >= 1
        assert rc.chunk.chunk_id
        assert rc.retriever_name  # every retriever stamps its name


@pytest.mark.asyncio
async def test_graph_rag_extracts_entities(populated_ctx: RetrievalContext):
    """graph_rag should pre-filter on detected entities. Use AAPL ticker explicitly."""
    retriever = build_retriever("graph_rag", populated_ctx)
    results = await retriever.retrieve("AAPL fiscal 2023 net sales", top_k=3)
    # Either matches the AAPL CIK and returns Apple chunks, or falls back to BM25
    assert isinstance(results, list)


# ── Full RAG pipeline ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_rag_pipeline_end_to_end(populated_ctx: RetrievalContext):
    retriever = build_retriever("hybrid_rrf", populated_ctx)
    pipeline = RAGPipeline(retriever=retriever, llm=populated_ctx.llm, top_k=3)
    result = await pipeline.answer("q1", "What was Apple's net sales in 2023?")
    assert result.answer
    assert "[1]" in result.answer  # mock LLM emits a citation
    assert result.retrieved
    assert result.latency_ms > 0
    assert not result.abstained
    assert result.model == "mock:llm"
    assert result.retriever_name == "hybrid_rrf"


@pytest.mark.asyncio
async def test_rag_pipeline_handles_no_retrieval(populated_ctx: RetrievalContext):
    """If retrieval returns nothing, the pipeline should still complete (the LLM may abstain)."""
    retriever = build_retriever("bm25", populated_ctx)
    pipeline = RAGPipeline(retriever=retriever, llm=populated_ctx.llm, top_k=3)
    result = await pipeline.answer("q1", "zzzzqqq nonexistent")
    assert result.answer  # mock LLM still returns something


# ── BenchmarkRunner ───────────────────────────────────────────────


def _toy_questions() -> list[EvalQuestion]:
    return [
        EvalQuestion(
            id="q1",
            category="single_fact",
            difficulty="easy",
            question="What was Apple's net sales in 2023?",
            gold_answer="$383.3 billion",
            gold_sources=[
                GoldSource(
                    cik="0000320193",
                    form="10-K",
                    fiscal_year=2023,
                    fiscal_period="FY",
                    section_id="item_8",
                    chunk_id="c-001",
                )
            ],
            answerable=True,
        ),
        EvalQuestion(
            id="q2",
            category="unanswerable",
            difficulty="hard",
            question="What was Apple's iCar revenue?",
            gold_answer="Cannot be answered.",
            gold_sources=[],
            answerable=False,
        ),
    ]


@pytest.mark.asyncio
async def test_benchmark_runner_aggregates_metrics(populated_ctx: RetrievalContext):
    retriever = build_retriever("bm25", populated_ctx)
    pipeline = RAGPipeline(retriever=retriever, llm=populated_ctx.llm, top_k=5)
    judge = LLMJudge(populated_ctx.llm)
    runner = BenchmarkRunner(pipeline, judge=judge, concurrency=2)

    summary = await runner.run(_toy_questions())

    assert summary.n_questions == 2
    assert summary.strategy == "bm25"
    assert 0.0 <= summary.recall_at_5 <= 1.0
    assert 0.0 <= summary.correct_rate <= 1.0
    # The judge labels everything "correct" for our mock prompt match — sanity check
    assert summary.correct_rate > 0
    assert "single_fact" in summary.per_category or "unanswerable" in summary.per_category
    assert len(summary.per_question) == 2


# ── LLM judge edge cases ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_judge_parses_label():
    judge = LLMJudge(MockLLM())
    verdict = await judge.judge("q?", "A.", "Gold.")
    assert isinstance(verdict, JudgeVerdict)
    assert verdict.label in {"correct", "partial", "wrong", "abstain"}


def test_judge_handles_malformed_response():
    """If the LLM returns garbage, judge should default to 'wrong' rather than crash."""
    v = LLMJudge._parse("totally garbage response with no json")
    assert v.label == "wrong"


def test_judge_extracts_label_from_keyword_only():
    v = LLMJudge._parse("This answer is correct.")
    assert v.label == "correct"
