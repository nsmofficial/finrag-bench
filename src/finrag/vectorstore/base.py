"""Vector store interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from finrag.types import Chunk


@dataclass(slots=True)
class SearchHit:
    chunk_id: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)


class VectorStore(ABC):
    @abstractmethod
    async def ensure_collection(self, name: str, dim: int) -> None: ...

    @abstractmethod
    async def upsert(
        self, collection: str, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None: ...

    @abstractmethod
    async def search(
        self,
        collection: str,
        query_vec: list[float],
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]: ...

    @abstractmethod
    async def get_chunks(self, collection: str, chunk_ids: list[str]) -> list[Chunk]: ...

    @abstractmethod
    async def delete_collection(self, name: str) -> None: ...
