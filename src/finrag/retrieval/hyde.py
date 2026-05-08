"""HyDE — Hypothetical Document Embeddings (Gao et al., 2022).

Steps:
  1. Ask the LLM to write a *plausible* answer to the query (a 3-sentence pseudo-doc).
  2. Embed that pseudo-doc.
  3. Search dense index with that embedding (not the original query).

The trick: the pseudo-doc lives in the same space as your corpus chunks, so it usually
matches better than a short, terse query.
"""

from __future__ import annotations

from typing import Any

from finrag.llm.base import Message
from finrag.retrieval.base import RetrievalContext, Retriever
from finrag.retrieval.dense import DenseRetriever
from finrag.types import RetrievedChunk


_PROMPT = (
    "You are answering a financial-research question that will be answered using a search "
    "engine over SEC 10-K and 10-Q filings. Write a short (3 sentence) plausible passage that "
    "would appear in such a filing and would directly answer the question. Use neutral SEC "
    "filing prose. Do not invent specific numbers — keep it generic. Question: {q}"
)


class HyDERetriever(Retriever):
    name = "hyde"

    def __init__(self, ctx: RetrievalContext) -> None:
        super().__init__(ctx)
        if ctx.llm is None or ctx.embedder is None or ctx.vector_store is None:
            raise ValueError("HyDE requires llm, embedder, and vector_store")
        self._dense = DenseRetriever(ctx, name="dense_for_hyde")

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
            temperature=0.2,
            max_tokens=200,
        )
        pseudo_doc = resp.text.strip() or query
        # Run a dense search using the pseudo-doc as the "query"
        return [
            rc.model_copy(update={"retriever_name": self.name})
            for rc in await self._dense.retrieve(pseudo_doc, top_k=top_k, filters=filters)
        ]
