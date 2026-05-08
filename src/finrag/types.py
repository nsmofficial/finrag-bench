"""Core domain types. Every module imports from here so we don't get type drift across the codebase."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


FilingType = Literal["10-K", "10-Q", "10-K/A", "10-Q/A"]
QuestionCategory = Literal[
    "single_fact",
    "multi_hop",
    "temporal",
    "table_numerical",
    "unanswerable",
    "aggregation",
]
Difficulty = Literal["easy", "medium", "hard"]


class Filing(BaseModel):
    """A single SEC filing (10-K or 10-Q)."""

    model_config = ConfigDict(frozen=True)

    cik: str = Field(..., description="10-digit zero-padded CIK")
    ticker: str | None = None
    company_name: str
    form: FilingType
    accession_number: str
    fiscal_year: int
    fiscal_period: str = Field(..., description="FY, Q1, Q2, Q3")
    filing_date: date
    period_of_report: date
    primary_doc_url: str
    sector: str | None = None


class Section(BaseModel):
    """A logical section of a filing (Item 1, Item 1A, Item 7 MD&A, ...)."""

    model_config = ConfigDict(frozen=True)

    item_id: str = Field(..., description="e.g. 'item_1a' for Risk Factors")
    title: str
    text: str
    char_offset: int = 0


class Chunk(BaseModel):
    """An indexable unit of text. The atom of retrieval."""

    chunk_id: str
    text: str
    embedding: list[float] | None = None

    # provenance — kept on every chunk so retrieved context is always citable
    cik: str
    accession_number: str
    form: FilingType
    fiscal_year: int
    fiscal_period: str
    section_id: str
    char_offset: int = 0
    token_count: int = 0

    # for parent-document retrieval
    parent_chunk_id: str | None = None
    # for contextual retrieval (Anthropic technique)
    context_prefix: str | None = None
    # arbitrary tags for graph-rag / filtering
    tags: dict[str, str] = Field(default_factory=dict)

    def with_text(self, text: str) -> "Chunk":
        return self.model_copy(update={"text": text})


class RetrievedChunk(BaseModel):
    """A chunk plus its retrieval score, returned by every Retriever."""

    chunk: Chunk
    score: float
    rank: int
    retriever_name: str


class GoldSource(BaseModel):
    cik: str
    form: FilingType
    fiscal_year: int
    fiscal_period: str
    section_id: str
    chunk_id: str | None = None


class EvalQuestion(BaseModel):
    """One row of the evaluation dataset."""

    id: str
    category: QuestionCategory
    difficulty: Difficulty
    question: str
    gold_answer: str
    gold_sources: list[GoldSource]
    answerable: bool = True
    fiscal_period_anchor: str | None = None
    notes: str | None = None


class GenerationResult(BaseModel):
    """Output of a full RAG pipeline for one question."""

    question_id: str
    answer: str
    retrieved: list[RetrievedChunk]
    latency_ms: float
    model: str
    retriever_name: str
    abstained: bool = False
    raw_prompt_tokens: int = 0
    raw_completion_tokens: int = 0
