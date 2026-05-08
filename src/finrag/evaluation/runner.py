"""Benchmark runner — turns a (strategy × dataset) into a leaderboard row.

What it computes per question:
  retrieval — recall@5, recall@10, MRR, nDCG@10
  end-to-end — judge label, faithfulness, latency, hallucination on unanswerable Qs

Aggregates to a BenchmarkSummary and writes JSON. The CLI calls this directly."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rich.progress import Progress

from finrag.evaluation.llm_judge import JudgeVerdict, LLMJudge
from finrag.evaluation.metrics import (
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
)
from finrag.generation.pipeline import RAGPipeline
from finrag.logging import get_logger
from finrag.types import EvalQuestion

log = get_logger(__name__)


@dataclass(slots=True)
class PerQuestionResult:
    question_id: str
    category: str
    strategy: str
    answer: str
    judge_label: str
    judge_rationale: str
    answerable: bool
    abstained: bool
    recall_at_5: float
    recall_at_10: float
    mrr: float
    ndcg_at_10: float
    latency_ms: float
    retrieved_chunk_ids: list[str]


@dataclass(slots=True)
class BenchmarkSummary:
    strategy: str
    n_questions: int
    recall_at_5: float
    recall_at_10: float
    mrr: float
    ndcg_at_10: float
    correct_rate: float
    partial_rate: float
    wrong_rate: float
    hallucination_rate: float
    abstain_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    per_category: dict[str, dict[str, float]] = field(default_factory=dict)
    per_question: list[PerQuestionResult] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)


class BenchmarkRunner:
    def __init__(
        self,
        pipeline: RAGPipeline,
        judge: LLMJudge | None = None,
        *,
        concurrency: int = 4,
    ) -> None:
        self._pipeline = pipeline
        self._judge = judge
        self._sem = asyncio.Semaphore(concurrency)

    async def run(self, questions: list[EvalQuestion]) -> BenchmarkSummary:
        results: list[PerQuestionResult] = []

        with Progress() as progress:
            task = progress.add_task(
                f"[cyan]{self._pipeline.retriever.name}", total=len(questions)
            )

            async def one(q: EvalQuestion) -> PerQuestionResult:
                async with self._sem:
                    r = await self._evaluate_one(q)
                progress.advance(task)
                return r

            results = await asyncio.gather(*[one(q) for q in questions])

        return self._aggregate(results, self._pipeline.retriever.name)

    async def _evaluate_one(self, q: EvalQuestion) -> PerQuestionResult:
        gen = await self._pipeline.answer(q.id, q.question)
        retrieved_ids = [rc.chunk.chunk_id for rc in gen.retrieved]
        gold_ids = [g.chunk_id for g in q.gold_sources if g.chunk_id]

        recall5 = recall_at_k(retrieved_ids, gold_ids, 5) if gold_ids else 0.0
        recall10 = recall_at_k(retrieved_ids, gold_ids, 10) if gold_ids else 0.0
        mrr = mean_reciprocal_rank(retrieved_ids, gold_ids) if gold_ids else 0.0
        ndcg = ndcg_at_k(retrieved_ids, gold_ids, 10) if gold_ids else 0.0

        verdict: JudgeVerdict
        if self._judge:
            verdict = await self._judge.judge(q.question, gen.answer, q.gold_answer)
        else:
            verdict = JudgeVerdict(label="abstain" if gen.abstained else "wrong", rationale="no judge")

        return PerQuestionResult(
            question_id=q.id,
            category=q.category,
            strategy=self._pipeline.retriever.name,
            answer=gen.answer,
            judge_label=verdict.label,
            judge_rationale=verdict.rationale,
            answerable=q.answerable,
            abstained=gen.abstained,
            recall_at_5=recall5,
            recall_at_10=recall10,
            mrr=mrr,
            ndcg_at_10=ndcg,
            latency_ms=gen.latency_ms,
            retrieved_chunk_ids=retrieved_ids,
        )

    @staticmethod
    def _aggregate(rows: list[PerQuestionResult], strategy: str) -> BenchmarkSummary:
        n = len(rows) or 1
        latencies = sorted(r.latency_ms for r in rows)

        def quantile(p: float) -> float:
            i = min(len(latencies) - 1, int(p * len(latencies)))
            return latencies[i]

        correct = sum(1 for r in rows if r.judge_label == "correct")
        partial = sum(1 for r in rows if r.judge_label == "partial")
        wrong = sum(1 for r in rows if r.judge_label == "wrong")
        abstain = sum(1 for r in rows if r.judge_label == "abstain")

        # hallucination rate = on unanswerable questions, the model answered (didn't abstain)
        unans = [r for r in rows if not r.answerable]
        halluc = sum(1 for r in unans if not r.abstained) / len(unans) if unans else 0.0

        # per-category breakdown
        per_cat: dict[str, dict[str, float]] = {}
        cats = {r.category for r in rows}
        for c in cats:
            sub = [r for r in rows if r.category == c]
            if not sub:
                continue
            per_cat[c] = {
                "n": len(sub),
                "recall_at_5": sum(r.recall_at_5 for r in sub) / len(sub),
                "correct_rate": sum(1 for r in sub if r.judge_label == "correct") / len(sub),
            }

        return BenchmarkSummary(
            strategy=strategy,
            n_questions=n,
            recall_at_5=sum(r.recall_at_5 for r in rows) / n,
            recall_at_10=sum(r.recall_at_10 for r in rows) / n,
            mrr=sum(r.mrr for r in rows) / n,
            ndcg_at_10=sum(r.ndcg_at_10 for r in rows) / n,
            correct_rate=correct / n,
            partial_rate=partial / n,
            wrong_rate=wrong / n,
            hallucination_rate=halluc,
            abstain_rate=abstain / n,
            p50_latency_ms=quantile(0.5),
            p95_latency_ms=quantile(0.95),
            per_category=per_cat,
            per_question=rows,
        )


def write_summary(summary: BenchmarkSummary, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(summary.to_json(), encoding="utf-8")
    log.info("benchmark.write", path=str(output), strategy=summary.strategy)
