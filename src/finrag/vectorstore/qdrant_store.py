"""Qdrant-backed VectorStore. Stores the full Chunk JSON in payload for hydration."""

from __future__ import annotations

import json
import uuid
from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from finrag.config import get_settings
from finrag.logging import get_logger
from finrag.types import Chunk
from finrag.vectorstore.base import SearchHit, VectorStore


log = get_logger(__name__)


class QdrantStore(VectorStore):
    def __init__(self, url: str | None = None, api_key: str | None = None) -> None:
        settings = get_settings()
        self._client = AsyncQdrantClient(
            url=url or settings.qdrant_url,
            api_key=api_key or settings.qdrant_api_key,
        )

    async def ensure_collection(self, name: str, dim: int) -> None:
        cols = await self._client.get_collections()
        existing = {c.name for c in cols.collections}
        if name in existing:
            return
        await self._client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        log.info("qdrant.create_collection", name=name, dim=dim)

    async def upsert(
        self, collection: str, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        points = []
        for ch, vec in zip(chunks, embeddings, strict=True):
            payload = json.loads(ch.model_dump_json(exclude={"embedding"}))
            points.append(
                PointStruct(
                    id=self._uuid_for(ch.chunk_id),
                    vector=vec,
                    payload=payload,
                )
            )
        await self._client.upsert(collection_name=collection, points=points)

    async def search(
        self,
        collection: str,
        query_vec: list[float],
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        qfilter = self._build_filter(filters) if filters else None
        res = await self._client.search(
            collection_name=collection,
            query_vector=query_vec,
            limit=top_k,
            query_filter=qfilter,
            with_payload=True,
        )
        return [
            SearchHit(chunk_id=r.payload["chunk_id"], score=r.score, payload=r.payload)
            for r in res
        ]

    async def get_chunks(self, collection: str, chunk_ids: list[str]) -> list[Chunk]:
        if not chunk_ids:
            return []
        flt = Filter(
            should=[
                FieldCondition(key="chunk_id", match=MatchValue(value=cid))
                for cid in chunk_ids
            ]
        )
        res = await self._client.scroll(
            collection_name=collection,
            scroll_filter=flt,
            limit=len(chunk_ids),
            with_payload=True,
        )
        out = [Chunk.model_validate(r.payload) for r in res[0]]
        return out

    async def delete_collection(self, name: str) -> None:
        await self._client.delete_collection(collection_name=name)

    # ── helpers ───────────────────────────────────────────────────
    @staticmethod
    def _uuid_for(chunk_id: str) -> str:
        # Qdrant point IDs must be uuid or int — derive deterministically from chunk_id.
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))

    @staticmethod
    def _build_filter(filters: dict[str, Any]) -> Filter:
        must = [
            FieldCondition(key=k, match=MatchValue(value=v)) for k, v in filters.items()
        ]
        return Filter(must=must)
