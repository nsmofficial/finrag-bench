"""Sentence-window chunker — index single sentences, return them with N neighbours.

Implementation: emits one Chunk per sentence; the chunk's text is the centre sentence,
but `tags["window_text"]` carries the wider window the LLM will see at generation time.
The retrieval engine matches on the narrow sentence (cleaner embedding) then expands.
"""

from __future__ import annotations

from finrag.chunking.base import Chunker, FilingMetaShim, split_sentences
from finrag.ingest.parser import ParsedFiling
from finrag.types import Chunk


class SentenceWindowChunker(Chunker):
    name = "sentence_window"

    def chunk(self, parsed: ParsedFiling, meta: FilingMetaShim) -> list[Chunk]:
        out: list[Chunk] = []
        for section in parsed.sections:
            sents = split_sentences(section.text)
            for i, s in enumerate(sents):
                if len(s) < 30:
                    continue
                lo = max(0, i - self.config.sentence_window)
                hi = min(len(sents), i + self.config.sentence_window + 1)
                window = " ".join(sents[lo:hi])

                ch = self._new_chunk(
                    text=s,
                    meta=meta,
                    section_id=section.item_id,
                    char_offset=section.char_offset + i,
                    extra_id_parts=(f"sw{i}",),
                )
                # carry the wider window for generation-time expansion
                tags = dict(ch.tags)
                tags["window_text"] = window
                out.append(ch.model_copy(update={"tags": tags}))
        return out
