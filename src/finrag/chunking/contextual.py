"""Contextual retrieval chunker — Anthropic's chunk-prefixing technique.

Each leaf chunk gets a short LLM-generated prefix that situates it within the parent
document ("This chunk is from Item 7 MD&A of Apple's FY2023 10-K, discussing Services
revenue trends..."). Retrieval embeds [prefix + chunk]; generation sees only the chunk.

This implementation is *prefix-shaped*: it produces a deterministic template prefix
without an LLM call so unit tests run offline. The generation layer can swap in
LLM-generated prefixes by setting `prefix_fn`.
"""

from __future__ import annotations

from collections.abc import Callable

from finrag.chunking.base import Chunker, FilingMetaShim
from finrag.chunking.fixed import FixedTokenChunker
from finrag.ingest.parser import ParsedFiling
from finrag.types import Chunk


PrefixFn = Callable[[Chunk, ParsedFiling], str]


def template_prefix(chunk: Chunk, parsed: ParsedFiling) -> str:
    """Cheap, deterministic prefix — no LLM call. Sufficient for matching company /
    filing / section in queries; LLM-generated prefixes give the largest accuracy lift
    but cost ~one inference call per chunk."""
    return (
        f"[Filing: {chunk.form} | FY{chunk.fiscal_year}{chunk.fiscal_period} "
        f"| Section: {chunk.section_id}]"
    )


class ContextualChunker(Chunker):
    """Wraps any base chunker and prepends a context prefix to every chunk."""

    name = "contextual"

    def __init__(
        self,
        base: Chunker | None = None,
        prefix_fn: PrefixFn | None = None,
        **kw,
    ) -> None:
        super().__init__(**kw)
        self._base = base or FixedTokenChunker(self.config)
        self._prefix_fn = prefix_fn or template_prefix

    def chunk(self, parsed: ParsedFiling, meta: FilingMetaShim) -> list[Chunk]:
        leaves = self._base.chunk(parsed, meta)
        out: list[Chunk] = []
        for leaf in leaves:
            prefix = self._prefix_fn(leaf, parsed)
            new_text = f"{prefix}\n{leaf.text}"
            out.append(
                leaf.model_copy(
                    update={
                        "text": new_text,
                        "context_prefix": prefix,
                    }
                )
            )
        return out
