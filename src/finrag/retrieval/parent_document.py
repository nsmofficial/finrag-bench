"""Parent-document retrieval: search leaves, expand to parents at delivery time."""

from __future__ import annotations

from typing import Any

from finrag.retrieval.base import RetrievalContext, Retriever
from finrag.retrieval.dense import DenseRetriever
from finrag.types import RetrievedChunk


class ParentDocumentRetriever(Retriever):
    name = "parent_document"

    def __init__(self, ctx: RetrievalContext) -> None:
        super().__init__(ctx)
        # build parent lookup
        self._parents = {c.chunk_id: c for c in ctx.chunks if c.tags.get("role") == "parent"}
        self._dense = DenseRetriever(ctx, name="dense_for_parent")

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        # Restrict the dense search to leaves
        leaf_filter = dict(filters or {})
        # We don't pass tags through Qdrant filters here (tags is dict-typed), so we
        # post-filter in Python instead.
        candidates = await self._dense.retrieve(query, top_k=top_k * 4, filters=filters)
        leaves = [rc for rc in candidates if rc.chunk.tags.get("role") != "parent"]

        seen_parents: set[str] = set()
        out: list[RetrievedChunk] = []
        for rc in leaves:
            parent_id = rc.chunk.parent_chunk_id
            if not parent_id or parent_id in seen_parents:
                continue
            parent = self._parents.get(parent_id)
            if parent is None:
                continue
            seen_parents.add(parent_id)
            out.append(
                RetrievedChunk(
                    chunk=parent,
                    score=rc.score,
                    rank=len(out) + 1,
                    retriever_name=self.name,
                )
            )
            if len(out) >= top_k:
                break
        return out
