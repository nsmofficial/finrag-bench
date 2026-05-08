"""Dense retriever — embed query, search vector store, hydrate chunks."""

from __future__ import annotations

from typing import Any

from finrag.retrieval.base import RetrievalContext, Retriever
from finrag.types import RetrievedChunk


class DenseRetriever(Retriever):
    """Generic dense retriever. Name is parameterised so the leaderboard can show
    `dense_openai`, `dense_cohere`, `dense_bge` separately."""

    def __init__(self, ctx: RetrievalContext, *, name: str = "dense") -> None:
        super().__init__(ctx)
        if ctx.vector_store is None or ctx.embedder is None:
            raise ValueError("DenseRetriever requires vector_store and embedder")
        self.name = name
        self._chunk_index = {c.chunk_id: c for c in ctx.chunks}

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        assert self.ctx.embedder is not None and self.ctx.vector_store is not None
        q_vec = await self.ctx.embedder.embed_query(query)
        hits = await self.ctx.vector_store.search(
            self.ctx.collection, q_vec, top_k=top_k, filters=filters
        )
        pairs = []
        for h in hits:
            ch = self._chunk_index.get(h.chunk_id)
            if ch is None:
                # fall back: hydrate from payload
                from finrag.types import Chunk

                ch = Chunk.model_validate(h.payload)
            pairs.append((ch, h.score))
        return self._wrap(pairs)
