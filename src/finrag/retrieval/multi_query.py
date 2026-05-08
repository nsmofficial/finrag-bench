"""Multi-query expansion — generate N paraphrases of the query, retrieve each, fuse with RRF."""

from __future__ import annotations

import re
from typing import Any

from finrag.llm.base import Message
from finrag.retrieval.base import RetrievalContext, Retriever
from finrag.retrieval.dense import DenseRetriever
from finrag.types import RetrievedChunk


_PROMPT = (
    "Generate {n} alternative phrasings of the following question that focus on different "
    "aspects (e.g., specific companies, time periods, financial metrics, accounting concepts). "
    "Output one per line, numbered. Question: {q}"
)


class MultiQueryRetriever(Retriever):
    name = "multi_query"

    def __init__(self, ctx: RetrievalContext, *, n_variants: int = 4, k_fuse: int = 60) -> None:
        super().__init__(ctx)
        if ctx.llm is None:
            raise ValueError("MultiQueryRetriever requires ctx.llm")
        self._n = n_variants
        self._k_fuse = k_fuse
        self._dense = DenseRetriever(ctx, name="dense_for_mq")

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        assert self.ctx.llm is not None
        resp = await self.ctx.llm.complete(
            [Message(role="user", content=_PROMPT.format(n=self._n, q=query))],
            temperature=0.5,
            max_tokens=400,
        )
        variants = [query, *_parse_lines(resp.text)]
        deep_k = max(top_k * 3, 30)

        scores: dict[str, float] = {}
        chunks: dict[str, RetrievedChunk] = {}
        for v in variants:
            results = await self._dense.retrieve(v, top_k=deep_k, filters=filters)
            for rc in results:
                cid = rc.chunk.chunk_id
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (self._k_fuse + rc.rank)
                chunks.setdefault(cid, rc)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return self._wrap([(chunks[cid].chunk, s) for cid, s in ranked])


def _parse_lines(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"^[\s\d\.\)\-•\*]+", "", line).strip()
        if len(line) > 10:
            out.append(line)
    return out
