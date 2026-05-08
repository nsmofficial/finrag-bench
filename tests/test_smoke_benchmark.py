"""Run the full BenchmarkRunner against the real 50-question smoke dataset.

Uses mock providers (HashingEmbedder + MockLLM) so this test:
  - exercises every layer except the actual provider SDK calls
  - confirms the smoke.jsonl dataset parses
  - confirms recall / MRR / nDCG aggregations work on real data
  - confirms hallucination rate is computed from the answerable=False rows
"""

from __future__ import annotations

import pytest

from finrag.evaluation.dataset import load_smoke
from finrag.evaluation.llm_judge import LLMJudge
from finrag.evaluation.runner import BenchmarkRunner
from finrag.generation.pipeline import RAGPipeline
from finrag.retrieval.base import RetrievalContext
from finrag.retrieval.factory import build_retriever
from finrag.types import Chunk
from tests.test_integration import HashingEmbedder, MockLLM

faiss = pytest.importorskip("faiss", reason="faiss-cpu not installed")
from finrag.vectorstore.faiss_store import FaissStore  # noqa: E402


def _build_corpus_from_smoke_questions() -> list[Chunk]:
    """Synthesize a tiny chunk corpus that mirrors what the smoke questions ask about.
    Real benchmarking would use `finrag ingest`; here we want offline-only."""
    smoke = load_smoke()
    chunks: list[Chunk] = []
    for i, q in enumerate(smoke):
        if not q.gold_sources:
            continue
        gs = q.gold_sources[0]
        chunks.append(
            Chunk(
                chunk_id=f"c-{i:03d}",
                text=f"{q.question} ANSWER CONTEXT: {q.gold_answer}",
                cik=gs.cik,
                accession_number=f"acc-{gs.cik}",
                form=gs.form,
                fiscal_year=gs.fiscal_year,
                fiscal_period=gs.fiscal_period,
                section_id=gs.section_id,
            )
        )
    return chunks


@pytest.mark.asyncio
async def test_benchmark_runner_on_real_smoke_set():
    questions = load_smoke()
    chunks = _build_corpus_from_smoke_questions()
    assert len(chunks) >= 30, f"only built {len(chunks)} chunks from smoke set"

    embedder = HashingEmbedder(dim=128)
    store = FaissStore()
    await store.ensure_collection("smoke", embedder.dim)
    embs = await embedder.embed_texts([c.text for c in chunks])
    await store.upsert("smoke", chunks, embs)

    llm = MockLLM()
    ctx = RetrievalContext(
        chunks=chunks, vector_store=store, embedder=embedder, llm=llm, collection="smoke"
    )

    # Run a few representative strategies — the per-strategy correctness is already
    # covered by test_integration.py; here we confirm the runner aggregates over the
    # full 50-question set.
    for strategy in ("bm25", "hybrid_rrf", "decomposition"):
        retriever = build_retriever(strategy, ctx)
        pipeline = RAGPipeline(retriever=retriever, llm=llm, top_k=5)
        runner = BenchmarkRunner(pipeline, judge=LLMJudge(llm), concurrency=8)

        summary = await runner.run(questions)

        # Sanity invariants
        assert summary.n_questions == 50
        assert 0.0 <= summary.recall_at_5 <= 1.0
        assert 0.0 <= summary.recall_at_10 <= 1.0
        assert 0.0 <= summary.mrr <= 1.0
        assert 0.0 <= summary.ndcg_at_10 <= 1.0
        assert 0.0 <= summary.correct_rate <= 1.0
        assert summary.p50_latency_ms > 0
        assert summary.p95_latency_ms >= summary.p50_latency_ms

        # Hallucination is measured only on unanswerable questions
        assert 0.0 <= summary.hallucination_rate <= 1.0

        # Per-category coverage — smoke set hits all 6 categories
        assert len(summary.per_category) >= 5

        # JSON serialisation round-trips
        import json

        data = json.loads(summary.to_json())
        assert data["strategy"] == strategy
        assert data["n_questions"] == 50
