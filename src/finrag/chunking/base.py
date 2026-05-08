"""Chunker base class + shared utilities.

Tokenisation uses tiktoken (cl100k_base) so chunk sizes are comparable to OpenAI
embedding budgets. Sentence splitting uses a regex sufficient for SEC prose; for
multilingual or noisier corpora swap in pysbd.
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

import tiktoken

from finrag.ingest.parser import ParsedFiling
from finrag.types import Chunk, FilingType


_ENCODER = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_ENCODER.encode(text, disallowed_special=()))


def split_sentences(text: str) -> list[str]:
    # Tolerant splitter — preserves periods inside numbers like "12.3" via lookbehind.
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\(])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def hash_id(*parts: str) -> str:
    h = hashlib.sha1("||".join(parts).encode("utf-8")).hexdigest()
    return h[:16]


@dataclass(slots=True)
class ChunkingConfig:
    target_tokens: int = 384
    overlap_tokens: int = 64
    min_tokens: int = 64
    sentence_window: int = 3  # for sentence-window chunker

    @property
    def name(self) -> str:
        return f"t{self.target_tokens}o{self.overlap_tokens}"


@dataclass(slots=True)
class FilingMetaShim:
    """Minimal metadata needed by chunkers — kept separate from ingest.FilingMeta to
    avoid a hard import cycle."""

    cik: str
    accession_number: str
    form: FilingType
    fiscal_year: int
    fiscal_period: str


class Chunker(ABC):
    """Strategy interface. Each concrete chunker turns a ParsedFiling into chunks."""

    name: str = "base"

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()

    @abstractmethod
    def chunk(self, parsed: ParsedFiling, meta: FilingMetaShim) -> list[Chunk]: ...

    # ── Helpers shared across implementations ─────────────────────
    def _new_chunk(
        self,
        *,
        text: str,
        meta: FilingMetaShim,
        section_id: str,
        char_offset: int,
        parent_chunk_id: str | None = None,
        context_prefix: str | None = None,
        extra_id_parts: tuple[str, ...] = (),
    ) -> Chunk:
        cid = hash_id(
            meta.accession_number, section_id, str(char_offset), *extra_id_parts
        )
        return Chunk(
            chunk_id=cid,
            text=text,
            cik=meta.cik,
            accession_number=meta.accession_number,
            form=meta.form,
            fiscal_year=meta.fiscal_year,
            fiscal_period=meta.fiscal_period,
            section_id=section_id,
            char_offset=char_offset,
            token_count=count_tokens(text),
            parent_chunk_id=parent_chunk_id,
            context_prefix=context_prefix,
        )
