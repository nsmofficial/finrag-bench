"""Cohere embeddings (embed-english-v3.0)."""

from __future__ import annotations

from finrag.config import get_settings
from finrag.embeddings.base import Embedder


class CohereEmbedder(Embedder):
    def __init__(self, model: str = "embed-english-v3.0") -> None:
        import cohere

        settings = get_settings()
        if not settings.cohere_api_key:
            raise RuntimeError("COHERE_API_KEY is not set")
        self._client = cohere.AsyncClientV2(api_key=settings.cohere_api_key)
        self._model = model
        self.name = f"cohere:{model}"
        self.dim = 1024  # v3 returns 1024-d

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 96):
            batch = texts[i : i + 96]
            resp = await self._client.embed(
                texts=batch,
                model=self._model,
                input_type="search_document",
                embedding_types=["float"],
            )
            out.extend(resp.embeddings.float)
        return [self._l2_normalize(v) for v in out]

    async def embed_query(self, text: str) -> list[float]:
        resp = await self._client.embed(
            texts=[text],
            model=self._model,
            input_type="search_query",
            embedding_types=["float"],
        )
        return self._l2_normalize(resp.embeddings.float[0])
