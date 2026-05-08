"""Pick a VectorStore based on env config (or override at the call site)."""

from __future__ import annotations

from finrag.config import get_settings
from finrag.vectorstore.base import VectorStore


def build_vector_store(backend: str | None = None) -> VectorStore:
    backend = (backend or get_settings().finrag_vector_backend).lower()
    if backend == "qdrant":
        from finrag.vectorstore.qdrant_store import QdrantStore

        return QdrantStore()
    if backend == "faiss":
        from finrag.vectorstore.faiss_store import FaissStore

        return FaissStore()
    raise ValueError(f"unknown vector backend: {backend}")
