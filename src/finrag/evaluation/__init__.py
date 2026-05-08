"""Evaluation harness: retrieval metrics, end-to-end RAGAS-style metrics, LLM-as-judge,
and the runner that turns a strategy + dataset into a leaderboard row."""

from finrag.evaluation.metrics import (
    cohens_kappa,
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
)
from finrag.evaluation.runner import BenchmarkRunner, BenchmarkSummary

__all__ = [
    "BenchmarkRunner",
    "BenchmarkSummary",
    "cohens_kappa",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "recall_at_k",
]
