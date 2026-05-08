"""Embedding providers behind one async interface."""

from finrag.embeddings.base import Embedder
from finrag.embeddings.factory import build_embedder

__all__ = ["Embedder", "build_embedder"]
