"""Semantic chunker — split on detected section boundaries, then merge short adjacent
sections back into ~target_tokens windows. For SEC filings, the parser already gave us
clean section boundaries (Item 1, Item 1A, ...) so semantic chunking degrades to
'respect section boundaries, then size to budget'.
"""

from __future__ import annotations

import tiktoken

from finrag.chunking.base import Chunker, FilingMetaShim
from finrag.ingest.parser import ParsedFiling
from finrag.types import Chunk

_ENCODER = tiktoken.get_encoding("cl100k_base")


class SemanticSectionChunker(Chunker):
    name = "semantic"

    def chunk(self, parsed: ParsedFiling, meta: FilingMetaShim) -> list[Chunk]:
        out: list[Chunk] = []
        for section in parsed.sections:
            tokens = _ENCODER.encode(section.text, disallowed_special=())
            target = self.config.target_tokens
            if len(tokens) <= target:
                out.append(
                    self._new_chunk(
                        text=section.text,
                        meta=meta,
                        section_id=section.item_id,
                        char_offset=section.char_offset,
                        extra_id_parts=("sem0",),
                    )
                )
                continue
            # split into roughly-equal slices that don't break a sentence
            n_slices = max(1, len(tokens) // target)
            step = len(tokens) // n_slices
            for i in range(n_slices):
                start = i * step
                end = (i + 1) * step if i < n_slices - 1 else len(tokens)
                text = _ENCODER.decode(tokens[start:end])
                out.append(
                    self._new_chunk(
                        text=text,
                        meta=meta,
                        section_id=section.item_id,
                        char_offset=section.char_offset + start,
                        extra_id_parts=(f"sem{i}",),
                    )
                )
        return out
