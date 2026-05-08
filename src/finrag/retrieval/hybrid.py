"""Hybrid retrieval: BM25 + dense fused with Reciprocal Rank Fusion (Cormack et al.)."""

from __future__ import annotations

from typing import Any

from finrag.retrieval.base import RetrievalContext, Retriever
from finrag.retrieval.bm25 import BM25Retriever
from finrag.retrieval.dense import DenseRetriever
from finrag.types import RetrievedChunk


class HybridRRFRetriever(Retriever):
    """RRF fusion of two ranked lists.

    score(d) = Σ_i 1 / (k + rank_i(d))
    k = 60 is the canonical default from Cormack et al. (2009).
    """

    name = "hybrid_rrf"

    def __init__(self, ctx: RetrievalContext, *, k: int = 60) -> None:
        super().__init__(ctx)
        self._bm25 = BM25Retriever(ctx)
        self._dense = DenseRetriever(ctx, name="dense_for_hybrid")
        self._k = k

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        # Pull deeper from each leg so fusion has options
        deep_k = max(top_k * 4, 40)
        bm = await self._bm25.retrieve(query, top_k=deep_k, filters=filters)
        de = await self._dense.retrieve(query, top_k=deep_k, filters=filters)

        scores: dict[str, float] = {}
        chunks: dict[str, RetrievedChunk] = {}
        for rc in bm:
            scores[rc.chunk.chunk_id] = scores.get(rc.chunk.chunk_id, 0.0) + 1.0 / (self._k + rc.rank)
            chunks[rc.chunk.chunk_id] = rc
        for rc in de:
            scores[rc.chunk.chunk_id] = scores.get(rc.chunk.chunk_id, 0.0) + 1.0 / (self._k + rc.rank)
            chunks.setdefault(rc.chunk.chunk_id, rc)

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return self._wrap([(chunks[cid].chunk, sc) for cid, sc in ranked])
