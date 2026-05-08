"""Fixed-size token chunker with overlap. The conventional baseline."""

from __future__ import annotations

import tiktoken

from finrag.chunking.base import Chunker, FilingMetaShim
from finrag.ingest.parser import ParsedFiling
from finrag.types import Chunk

_ENCODER = tiktoken.get_encoding("cl100k_base")


class FixedTokenChunker(Chunker):
    name = "fixed"

    def chunk(self, parsed: ParsedFiling, meta: FilingMetaShim) -> list[Chunk]:
        out: list[Chunk] = []
        for section in parsed.sections:
            tokens = _ENCODER.encode(section.text, disallowed_special=())
            step = max(1, self.config.target_tokens - self.config.overlap_tokens)
            for start in range(0, len(tokens), step):
                window = tokens[start : start + self.config.target_tokens]
                if len(window) < self.config.min_tokens and out:
                    break
                text = _ENCODER.decode(window)
                out.append(
                    self._new_chunk(
                        text=text,
                        meta=meta,
                        section_id=section.item_id,
                        char_offset=section.char_offset + start,
                        extra_id_parts=(f"f{start}",),
                    )
                )
        return out
