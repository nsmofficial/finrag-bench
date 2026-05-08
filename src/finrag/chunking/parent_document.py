"""Parent-document chunker — index small leaves, attach them to large parents.

Retrieve on the small leaf (precise match), but pass the parent at generation time
(broader context). Reduces hallucination on multi-hop questions where adjacent
passages strengthen the answer.
"""

from __future__ import annotations

from finrag.chunking.base import Chunker, FilingMetaShim, count_tokens, hash_id
from finrag.ingest.parser import ParsedFiling
from finrag.types import Chunk

import tiktoken

_ENCODER = tiktoken.get_encoding("cl100k_base")


class ParentDocumentChunker(Chunker):
    """Two-tier chunker: large parents (~1500 tokens) and small leaves (~256 tokens).

    Both are returned; the leaves carry parent_chunk_id pointing back to their parent.
    The retrieval layer indexes only leaves but expands to parents at generation time.
    """

    name = "parent_document"

    def __init__(self, parent_tokens: int = 1500, leaf_tokens: int = 256, **kw) -> None:
        super().__init__(**kw)
        self.parent_tokens = parent_tokens
        self.leaf_tokens = leaf_tokens

    def chunk(self, parsed: ParsedFiling, meta: FilingMetaShim) -> list[Chunk]:
        out: list[Chunk] = []
        for section in parsed.sections:
            tokens = _ENCODER.encode(section.text, disallowed_special=())
            for ps in range(0, len(tokens), self.parent_tokens):
                p_window = tokens[ps : ps + self.parent_tokens]
                if len(p_window) < self.config.min_tokens:
                    continue
                p_text = _ENCODER.decode(p_window)
                p_id = hash_id(meta.accession_number, section.item_id, f"par{ps}")
                parent = Chunk(
                    chunk_id=p_id,
                    text=p_text,
                    cik=meta.cik,
                    accession_number=meta.accession_number,
                    form=meta.form,
                    fiscal_year=meta.fiscal_year,
                    fiscal_period=meta.fiscal_period,
                    section_id=section.item_id,
                    char_offset=section.char_offset + ps,
                    token_count=count_tokens(p_text),
                    tags={"role": "parent"},
                )
                out.append(parent)

                # leaves
                step = max(1, self.leaf_tokens - 32)
                for ls in range(0, len(p_window), step):
                    l_window = p_window[ls : ls + self.leaf_tokens]
                    if len(l_window) < 32:
                        continue
                    l_text = _ENCODER.decode(l_window)
                    l_id = hash_id(p_id, f"leaf{ls}")
                    out.append(
                        Chunk(
                            chunk_id=l_id,
                            text=l_text,
                            cik=meta.cik,
                            accession_number=meta.accession_number,
                            form=meta.form,
                            fiscal_year=meta.fiscal_year,
                            fiscal_period=meta.fiscal_period,
                            section_id=section.item_id,
                            char_offset=section.char_offset + ps + ls,
                            token_count=count_tokens(l_text),
                            parent_chunk_id=p_id,
                            tags={"role": "leaf"},
                        )
                    )
        return out
