"""Build an Embedder from a descriptor like 'openai:text-embedding-3-large' or 'bge:bge-large-en-v1.5'."""

from __future__ import annotations

from finrag.embeddings.base import Embedder


def build_embedder(descriptor: str) -> Embedder:
    if ":" not in descriptor:
        raise ValueError(f"embedder descriptor must be 'provider:model', got {descriptor!r}")
    provider, _, model = descriptor.partition(":")
    provider = provider.lower()
    if provider == "openai":
        from finrag.embeddings.openai_embed import OpenAIEmbedder

        return OpenAIEmbedder(model=model)
    if provider == "cohere":
        from finrag.embeddings.cohere_embed import CohereEmbedder

        return CohereEmbedder(model=model)
    if provider == "bge":
        from finrag.embeddings.bge_embed import BGEEmbedder

        return BGEEmbedder(model=f"BAAI/{model}" if not model.startswith("BAAI/") else model)
    raise ValueError(f"unknown embedder provider: {provider}")
