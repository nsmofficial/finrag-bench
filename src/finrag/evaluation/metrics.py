"""Pure-Python implementations of retrieval and judge-validation metrics.

Kept dependency-light (numpy only) so they're easy to read in code review."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int) -> float:
    if not gold_ids:
        return 0.0
    top = set(retrieved_ids[:k])
    hit = sum(1 for g in gold_ids if g in top)
    return hit / len(gold_ids)


def precision_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int) -> float:
    if k == 0:
        return 0.0
    top = retrieved_ids[:k]
    hit = sum(1 for r in top if r in set(gold_ids))
    return hit / k


def mean_reciprocal_rank(retrieved_ids: Sequence[str], gold_ids: Sequence[str]) -> float:
    gold = set(gold_ids)
    for i, r in enumerate(retrieved_ids, start=1):
        if r in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int, *, gain: float = 1.0
) -> float:
    """Binary-relevance nDCG. Useful when gold_ids are unranked sets."""
    gold = set(gold_ids)
    dcg = 0.0
    for i, r in enumerate(retrieved_ids[:k], start=1):
        if r in gold:
            dcg += gain / math.log2(i + 1)
    ideal = sum(gain / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def cohens_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Inter-rater agreement for two label sequences. Used to validate the LLM judge.

    Standard formula: κ = (p_o − p_e) / (1 − p_e)
    """
    if len(a) != len(b) or not a:
        return 0.0
    labels = sorted(set(a) | set(b))
    idx = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for x, y in zip(a, b, strict=True):
        cm[idx[x], idx[y]] += 1
    n = cm.sum()
    if n == 0:
        return 0.0
    p_o = cm.trace() / n
    row = cm.sum(axis=1) / n
    col = cm.sum(axis=0) / n
    p_e = float((row * col).sum())
    return (p_o - p_e) / (1 - p_e) if p_e < 1 else 1.0
