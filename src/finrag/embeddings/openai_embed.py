"""OpenAI embeddings."""

from __future__ import annotations

from finrag.config import get_settings
from finrag.embeddings.base import Embedder


_DIMS = {
    "text-embedding-3-large": 3072,
    "text-embedding-3-small": 1536,
    "text-embedding-ada-002": 1536,
}


class OpenAIEmbedder(Embedder):
    def __init__(self, model: str = "text-embedding-3-large") -> None:
        from openai import AsyncOpenAI

        settings = get_settings()
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        self._model = model
        self.name = f"openai:{model}"
        self.dim = _DIMS.get(model, 1536)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        # OpenAI handles batches up to ~2048 inputs; we batch defensively at 100.
        out: list[list[float]] = []
        for i in range(0, len(texts), 100):
            batch = texts[i : i + 100]
            resp = await self._client.embeddings.create(model=self._model, input=batch)
            out.extend([d.embedding for d in resp.data])
        return [self._l2_normalize(v) for v in out]
