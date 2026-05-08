"""In-memory FAISS-backed VectorStore. Used for unit tests and local-only runs.

Indexes use IndexFlatIP — vectors must be L2-normalised (every Embedder enforces this).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from finrag.types import Chunk
from finrag.vectorstore.base import SearchHit, VectorStore


class FaissStore(VectorStore):
    def __init__(self) -> None:
        try:
            import faiss  # noqa: F401
        except ImportError as e:
            raise RuntimeError("faiss-cpu is required for FaissStore") from e
        self._collections: dict[str, dict[str, Any]] = {}

    async def ensure_collection(self, name: str, dim: int) -> None:
        import faiss

        if name in self._collections:
            return
        index = faiss.IndexFlatIP(dim)
        self._collections[name] = {
            "dim": dim,
            "index": index,
            "ids": [],  # row → chunk_id
            "chunks": {},  # chunk_id → Chunk
        }

    async def upsert(
        self, collection: str, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None:
        col = self._collections[collection]
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        arr = np.asarray(embeddings, dtype=np.float32)
        col["index"].add(arr)
        for ch in chunks:
            col["ids"].append(ch.chunk_id)
            col["chunks"][ch.chunk_id] = ch

    async def search(
        self,
        collection: str,
        query_vec: list[float],
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        col = self._collections[collection]
        q = np.asarray([query_vec], dtype=np.float32)
        scores, idxs = col["index"].search(q, min(top_k * 4, max(top_k, len(col["ids"]))))
        hits: list[SearchHit] = []
        for score, row in zip(scores[0], idxs[0], strict=True):
            if row == -1:
                continue
            cid = col["ids"][row]
            chunk = col["chunks"][cid]
            if filters and not self._matches(chunk, filters):
                continue
            hits.append(
                SearchHit(
                    chunk_id=cid,
                    score=float(score),
                    payload=chunk.model_dump(exclude={"embedding"}),
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    async def get_chunks(self, collection: str, chunk_ids: list[str]) -> list[Chunk]:
        col = self._collections[collection]
        return [col["chunks"][cid] for cid in chunk_ids if cid in col["chunks"]]

    async def delete_collection(self, name: str) -> None:
        self._collections.pop(name, None)

    @staticmethod
    def _matches(chunk: Chunk, filters: dict[str, Any]) -> bool:
        for k, v in filters.items():
            if getattr(chunk, k, None) != v:
                return False
        return True
