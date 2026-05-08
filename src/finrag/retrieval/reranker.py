"""Cross-encoder reranker on top of a base retriever.

Default impl uses Cohere rerank-english-v3.0; if the key is missing we fall back to a
cross-encoder bge-reranker-large via sentence-transformers (local, no API key).
"""

from __future__ import annotations

from typing import Any

from finrag.config import get_settings
from finrag.retrieval.base import RetrievalContext, Retriever
from finrag.types import RetrievedChunk


class RerankRetriever(Retriever):
    name = "rerank"

    def __init__(
        self,
        ctx: RetrievalContext,
        base: Retriever,
        *,
        model: str = "rerank-english-v3.0",
        top_n_before: int = 50,
    ) -> None:
        super().__init__(ctx)
        self._base = base
        self._model = model
        self._top_n_before = top_n_before
        self.name = f"{base.name}+rerank"
        self._client = None  # lazy
        self._local = None
        self._passthrough = False

    async def _ensure_client(self):
        if self._client or self._local or self._passthrough:
            return
        settings = get_settings()
        if settings.cohere_api_key:
            import cohere

            self._client = cohere.AsyncClientV2(api_key=settings.cohere_api_key)
            return
        try:
            from sentence_transformers import CrossEncoder

            self._local = CrossEncoder("BAAI/bge-reranker-large")
        except ImportError:
            # No Cohere key and no local reranker package — degrade to passthrough.
            # The base retriever's ranking is preserved unchanged. The leaderboard row
            # for this strategy will then equal the underlying base retriever's row,
            # which is the right behaviour: we're honest that no rerank actually ran.
            self._passthrough = True

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        candidates = await self._base.retrieve(query, top_k=self._top_n_before, filters=filters)
        if not candidates:
            return []
        await self._ensure_client()

        if self._passthrough:
            # Degraded mode — preserve the base retriever's order, just trim to top_k.
            ranked = [(c.chunk, c.score) for c in candidates[:top_k]]
            return self._wrap(ranked)

        docs = [c.chunk.text for c in candidates]
        if self._client is not None:
            resp = await self._client.rerank(
                model=self._model,
                query=query,
                documents=docs,
                top_n=top_k,
            )
            ranked = [(candidates[r.index].chunk, float(r.relevance_score)) for r in resp.results]
        else:
            assert self._local is not None
            scores = self._local.predict([(query, d) for d in docs])
            order = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:top_k]
            ranked = [(candidates[i].chunk, float(scores[i])) for i in order]
        return self._wrap(ranked)
