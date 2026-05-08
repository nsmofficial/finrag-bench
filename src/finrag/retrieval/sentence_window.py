"""Sentence-window retrieval: search single sentences, return them with their window."""

from __future__ import annotations

from typing import Any

from finrag.retrieval.base import RetrievalContext, Retriever
from finrag.retrieval.dense import DenseRetriever
from finrag.types import RetrievedChunk


class SentenceWindowRetriever(Retriever):
    name = "sentence_window"

    def __init__(self, ctx: RetrievalContext) -> None:
        super().__init__(ctx)
        self._dense = DenseRetriever(ctx, name="dense_for_sw")

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        results = await self._dense.retrieve(query, top_k=top_k, filters=filters)
        # Replace .text with the wider window when one exists
        out: list[RetrievedChunk] = []
        for rc in results:
            window = rc.chunk.tags.get("window_text")
            new_chunk = rc.chunk.with_text(window) if window else rc.chunk
            out.append(
                rc.model_copy(update={"chunk": new_chunk, "retriever_name": self.name})
            )
        return out
