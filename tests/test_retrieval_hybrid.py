from __future__ import annotations

import math

import pytest

from finrag.embeddings.base import Embedder
from finrag.retrieval.base import RetrievalContext
from finrag.retrieval.hybrid import HybridRRFRetriever

faiss = pytest.importorskip("faiss", reason="faiss-cpu not installed")
from finrag.vectorstore.faiss_store import FaissStore  # noqa: E402


class HashingEmbedder(Embedder):
    """Deterministic, dependency-free embedder for tests."""

    def __init__(self, dim: int = 64) -> None:
        self.name = "hashing:test"
        self.dim = dim

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        out = []
        for t in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            for word in t.lower().split():
                idx = hash(word) % self.dim
                v[idx] += 1.0
            n = float(np.linalg.norm(v)) or 1.0
            out.append((v / n).tolist())
        return out


@pytest.mark.asyncio
async def test_hybrid_rrf_returns_results(toy_chunks):
    embedder = HashingEmbedder()
    store = FaissStore()
    await store.ensure_collection("t", embedder.dim)

    embs = await embedder.embed_texts([c.text for c in toy_chunks])
    await store.upsert("t", toy_chunks, embs)

    ctx = RetrievalContext(
        chunks=toy_chunks,
        vector_store=store,
        embedder=embedder,
        collection="t",
    )
    out = await HybridRRFRetriever(ctx).retrieve("Apple net sales 2023", top_k=3)
    assert out
    # All scores should be small positive RRF values
    assert all(rc.score > 0 and not math.isnan(rc.score) for rc in out)
