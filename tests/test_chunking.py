from __future__ import annotations

from finrag.chunking.base import ChunkingConfig, FilingMetaShim
from finrag.chunking.contextual import ContextualChunker
from finrag.chunking.fixed import FixedTokenChunker
from finrag.chunking.parent_document import ParentDocumentChunker
from finrag.chunking.semantic import SemanticSectionChunker
from finrag.chunking.sentence_window import SentenceWindowChunker
from finrag.ingest.parser import ParsedFiling
from finrag.types import Section


def make_parsed(text: str) -> ParsedFiling:
    sec = Section(item_id="item_7", title="MD&A", text=text, char_offset=0)
    return ParsedFiling(title="t", full_text=text, sections=[sec])


def make_meta() -> FilingMetaShim:
    return FilingMetaShim(
        cik="0000320193",
        accession_number="acc",
        form="10-K",
        fiscal_year=2023,
        fiscal_period="FY",
    )


def long_text(n: int = 800) -> str:
    return ("Apple net sales were strong in fiscal 2023. " * n).strip()


def test_fixed_chunker_emits_overlapping_chunks():
    chunker = FixedTokenChunker(ChunkingConfig(target_tokens=128, overlap_tokens=32))
    out = chunker.chunk(make_parsed(long_text()), make_meta())
    assert len(out) > 1
    assert all(c.token_count <= 128 for c in out)


def test_sentence_window_includes_window_text():
    chunker = SentenceWindowChunker()
    text = ". ".join([f"This is sentence number {i} containing useful context" for i in range(20)])
    out = chunker.chunk(make_parsed(text + "."), make_meta())
    assert len(out) > 1
    assert all("window_text" in c.tags for c in out)


def test_parent_document_chunker_marks_roles():
    chunker = ParentDocumentChunker(parent_tokens=400, leaf_tokens=120)
    out = chunker.chunk(make_parsed(long_text()), make_meta())
    parents = [c for c in out if c.tags.get("role") == "parent"]
    leaves = [c for c in out if c.tags.get("role") == "leaf"]
    assert parents and leaves
    parent_ids = {p.chunk_id for p in parents}
    assert all(l.parent_chunk_id in parent_ids for l in leaves)


def test_semantic_chunker_basic():
    chunker = SemanticSectionChunker()
    out = chunker.chunk(make_parsed("Short."), make_meta())
    assert len(out) == 1


def test_contextual_chunker_prepends_prefix():
    chunker = ContextualChunker(base=FixedTokenChunker())
    out = chunker.chunk(make_parsed(long_text()), make_meta())
    assert all(c.context_prefix is not None for c in out)
    assert all(c.context_prefix in c.text for c in out)
