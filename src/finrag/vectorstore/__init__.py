"""Vector store abstraction. Qdrant (prod) and FAISS (in-memory, tests)."""

from finrag.vectorstore.base import SearchHit, VectorStore
from finrag.vectorstore.factory import build_vector_store

__all__ = ["SearchHit", "VectorStore", "build_vector_store"]
