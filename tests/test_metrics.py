from __future__ import annotations

import math

from finrag.evaluation.metrics import (
    cohens_kappa,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_recall_at_k_basic():
    assert recall_at_k(["a", "b", "c"], ["a"], 5) == 1.0
    assert recall_at_k(["x", "y"], ["a"], 5) == 0.0
    assert recall_at_k(["a", "b"], ["a", "b"], 1) == 0.5


def test_recall_zero_gold():
    assert recall_at_k(["a"], [], 5) == 0.0


def test_precision_at_k():
    assert precision_at_k(["a", "b", "c"], ["a", "c"], 3) == 2 / 3
    assert precision_at_k([], ["a"], 3) == 0.0


def test_mrr():
    assert mean_reciprocal_rank(["x", "a", "y"], ["a"]) == 0.5
    assert mean_reciprocal_rank(["x", "y"], ["a"]) == 0.0
    assert mean_reciprocal_rank(["a"], ["a"]) == 1.0


def test_ndcg_perfect_at_k():
    # All gold items at the top → ideal DCG → nDCG=1
    score = ndcg_at_k(["a", "b", "c"], ["a", "b", "c"], 3)
    assert math.isclose(score, 1.0, rel_tol=1e-9)


def test_ndcg_below_one_when_gold_at_bottom():
    score = ndcg_at_k(["x", "y", "a"], ["a"], 3)
    assert 0.0 < score < 1.0


def test_kappa_perfect_agreement():
    a = ["correct", "wrong", "partial", "correct"]
    assert math.isclose(cohens_kappa(a, a), 1.0, rel_tol=1e-9)


def test_kappa_chance_level():
    # Both raters always pick the same label regardless of input → undefined, return 1
    a = ["correct"] * 10
    b = ["correct"] * 10
    assert cohens_kappa(a, b) == 1.0


def test_kappa_disagreement():
    a = ["correct", "correct", "wrong", "wrong"]
    b = ["wrong", "wrong", "correct", "correct"]
    # Total disagreement → kappa is negative
    assert cohens_kappa(a, b) < 0.0
