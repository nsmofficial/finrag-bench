"""Base Retriever interface + a small RetrievalContext that holds the things every
retriever needs: a corpus of chunks (in-memory), a vector store handle, and an
embedder. Concrete retrievers ask for the bits they care about."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from finrag.embeddings.base import Embedder
from finrag.llm.base import LLM
from finrag.types import Chunk, RetrievedChunk
from finrag.vectorstore.base import VectorStore


@dataclass(slots=True)
class RetrievalContext:
    """Read-only context handed to every Retriever at construction.

    Some retrievers only use a subset (BM25 doesn't need an embedder; Dense doesn't need
    raw chunks once the vector store is populated). Treat each field as optional unless
    the retriever's docstring says otherwise.
    """

    chunks: list[Chunk] = field(default_factory=list)
    vector_store: VectorStore | None = None
    collection: str = "finrag"
    embedder: Embedder | None = None
    llm: LLM | None = None
    extras: dict[str, Any] = field(default_factory=dict)


class Retriever(ABC):
    """All retrieval strategies share this signature."""

    name: str

    def __init__(self, ctx: RetrievalContext) -> None:
        self.ctx = ctx

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]: ...

    def _wrap(self, hits: list[tuple[Chunk, float]]) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(chunk=ch, score=float(s), rank=i + 1, retriever_name=self.name)
            for i, (ch, s) in enumerate(hits)
        ]
