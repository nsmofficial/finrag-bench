"""BM25 lexical baseline using rank-bm25 (Okapi BM25)."""

from __future__ import annotations

import re
from typing import Any

from rank_bm25 import BM25Okapi

from finrag.retrieval.base import RetrievalContext, Retriever
from finrag.types import Chunk, RetrievedChunk


_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, ctx: RetrievalContext) -> None:
        super().__init__(ctx)
        if not ctx.chunks:
            raise ValueError("BM25Retriever requires ctx.chunks")
        self._corpus_tokens = [tokenize(c.text) for c in ctx.chunks]
        self._bm25 = BM25Okapi(self._corpus_tokens)
        self._chunks = ctx.chunks

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        toks = tokenize(query)
        if not toks:
            return []
        scores = self._bm25.get_scores(toks)

        # Rank by raw BM25 score. On very small corpora IDF can collapse to 0 for
        # every term, so we additionally keep chunks whose tokens overlap the query at
        # all, with a tiny tiebreaker score. This makes BM25 useful even on the 2-doc
        # smoke harness.
        toks_set = set(toks)
        ranked: list[tuple[Chunk, float]] = []
        for c, s, doc_toks in zip(self._chunks, scores, self._corpus_tokens, strict=True):
            s = float(s)
            if s > 0:
                ranked.append((c, s))
            elif s == 0.0 and toks_set & set(doc_toks):
                ranked.append((c, 1e-6))
        ranked.sort(key=lambda x: x[1], reverse=True)
        if filters:
            ranked = [(c, sc) for c, sc in ranked if self._match(c, filters)]
        return self._wrap(ranked[:top_k])

    @staticmethod
    def _match(chunk: Chunk, filters: dict[str, Any]) -> bool:
        return all(getattr(chunk, k, None) == v for k, v in filters.items())
