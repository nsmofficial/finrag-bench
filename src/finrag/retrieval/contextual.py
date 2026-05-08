"""Contextual retrieval — chunks were already prefixed at ingestion time. The retriever
itself is a thin wrapper over hybrid+rerank that simply tags the strategy name.

The accuracy gain is *baked into the index* (because embeddings include the prefix);
this class exists so the leaderboard can attribute results to the technique."""

from __future__ import annotations

from typing import Any

from finrag.retrieval.base import RetrievalContext, Retriever
from finrag.retrieval.hybrid import HybridRRFRetriever
from finrag.retrieval.reranker import RerankRetriever
from finrag.types import RetrievedChunk


class ContextualRetriever(Retriever):
    name = "contextual"

    def __init__(self, ctx: RetrievalContext, *, with_rerank: bool = True) -> None:
        super().__init__(ctx)
        base = HybridRRFRetriever(ctx)
        self._inner: Retriever = RerankRetriever(ctx, base) if with_rerank else base

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        results = await self._inner.retrieve(query, top_k=top_k, filters=filters)
        return [r.model_copy(update={"retriever_name": self.name}) for r in results]
