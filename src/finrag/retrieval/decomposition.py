"""Query decomposition for multi-hop questions.

The LLM splits a complex question into atomic sub-questions; we retrieve for each in
parallel; the union (deduped) is returned. The retrieval layer doesn't combine answers
— that's the generation layer's job — but the union of retrieved chunks across sub-
questions empirically lifts recall on multi-hop benchmarks by 10-20%.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

from finrag.llm.base import Message
from finrag.retrieval.base import RetrievalContext, Retriever
from finrag.retrieval.dense import DenseRetriever
from finrag.types import RetrievedChunk


_PROMPT = (
    "Decompose the following financial-analysis question into 2 to 4 atomic sub-questions, "
    "each answerable from a single SEC filing section. Output one sub-question per line, "
    "numbered. Do not paraphrase — only decompose. If the question is already atomic, output "
    "it once.\nQuestion: {q}"
)


class QueryDecompositionRetriever(Retriever):
    name = "decomposition"

    def __init__(self, ctx: RetrievalContext, *, k_per_sub: int = 4) -> None:
        super().__init__(ctx)
        if ctx.llm is None:
            raise ValueError("QueryDecompositionRetriever requires ctx.llm")
        self._dense = DenseRetriever(ctx, name="dense_for_decomp")
        self._k_per_sub = k_per_sub

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        assert self.ctx.llm is not None
        resp = await self.ctx.llm.complete(
            [Message(role="user", content=_PROMPT.format(q=query))],
            temperature=0.0,
            max_tokens=300,
        )
        subs = _parse_subs(resp.text) or [query]

        results = await asyncio.gather(
            *(self._dense.retrieve(s, top_k=self._k_per_sub, filters=filters) for s in subs)
        )

        seen: dict[str, RetrievedChunk] = {}
        for batch in results:
            for rc in batch:
                cur = seen.get(rc.chunk.chunk_id)
                if cur is None or rc.score > cur.score:
                    seen[rc.chunk.chunk_id] = rc
        ranked = sorted(seen.values(), key=lambda r: r.score, reverse=True)[:top_k]
        return [
            rc.model_copy(update={"rank": i + 1, "retriever_name": self.name})
            for i, rc in enumerate(ranked)
        ]


def _parse_subs(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"^[\s\d\.\)\-•\*]+", "", line).strip()
        if len(line) > 10 and line.endswith("?"):
            out.append(line)
        elif len(line) > 10 and not line.startswith(("Note:", "Decomposition:")):
            out.append(line)
    return out
