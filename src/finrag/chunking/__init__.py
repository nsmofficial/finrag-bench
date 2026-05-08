"""Chunking strategies. Five implementations behind one Chunker interface."""

from finrag.chunking.base import Chunker, ChunkingConfig
from finrag.chunking.contextual import ContextualChunker
from finrag.chunking.fixed import FixedTokenChunker
from finrag.chunking.parent_document import ParentDocumentChunker
from finrag.chunking.semantic import SemanticSectionChunker
from finrag.chunking.sentence_window import SentenceWindowChunker

__all__ = [
    "Chunker",
    "ChunkingConfig",
    "ContextualChunker",
    "FixedTokenChunker",
    "ParentDocumentChunker",
    "SemanticSectionChunker",
    "SentenceWindowChunker",
]


def chunker_from_name(name: str, **kwargs) -> Chunker:
    """Factory: build a chunker by name. Used by config files / CLI flags."""
    name = name.lower()
    if name == "fixed":
        return FixedTokenChunker(**kwargs)
    if name == "sentence_window":
        return SentenceWindowChunker(**kwargs)
    if name == "parent_document":
        return ParentDocumentChunker(**kwargs)
    if name == "semantic":
        return SemanticSectionChunker(**kwargs)
    if name == "contextual":
        return ContextualChunker(**kwargs)
    raise ValueError(f"unknown chunker: {name}")
