from __future__ import annotations

import pytest
from pydantic import ValidationError

from finrag.config import Settings
from finrag.types import Chunk, EvalQuestion, GoldSource


def test_settings_defaults_load(monkeypatch):
    # ensure no env file pollution
    monkeypatch.setenv("FINRAG_VECTOR_BACKEND", "faiss")
    s = Settings(_env_file=None)
    assert s.finrag_vector_backend == "faiss"


def test_chunk_minimum_fields():
    c = Chunk(
        chunk_id="x",
        text="hello",
        cik="0000320193",
        accession_number="a",
        form="10-K",
        fiscal_year=2023,
        fiscal_period="FY",
        section_id="item_7",
    )
    assert c.token_count == 0
    assert c.tags == {}


def test_eval_question_validates_category():
    with pytest.raises(ValidationError):
        EvalQuestion(
            id="q",
            category="bogus",  # type: ignore[arg-type]
            difficulty="easy",
            question="?",
            gold_answer="!",
            gold_sources=[],
            answerable=True,
        )


def test_eval_question_round_trip():
    q = EvalQuestion(
        id="q",
        category="single_fact",
        difficulty="easy",
        question="?",
        gold_answer="!",
        gold_sources=[
            GoldSource(
                cik="0000320193",
                form="10-K",
                fiscal_year=2023,
                fiscal_period="FY",
                section_id="item_8",
            )
        ],
    )
    raw = q.model_dump_json()
    q2 = EvalQuestion.model_validate_json(raw)
    assert q == q2
