"""BGE-large via sentence-transformers — runs locally, no API key required."""

from __future__ import annotations

from finrag.embeddings.base import Embedder


class BGEEmbedder(Embedder):
    def __init__(self, model: str = "BAAI/bge-large-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model)
        self.name = f"bge:{model.split('/')[-1]}"
        self.dim = self._model.get_sentence_embedding_dimension() or 1024

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        # SentenceTransformer is synchronous — we accept the cost; ingestion is offline.
        # `normalize_embeddings=True` does L2 norm in C, faster than our Python helper.
        embs = self._model.encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        return embs.tolist()

    async def embed_query(self, text: str) -> list[float]:
        # BGE expects a query prefix for asymmetric retrieval.
        prompt = f"Represent this sentence for searching relevant passages: {text}"
        embs = self._model.encode([prompt], normalize_embeddings=True)
        return embs[0].tolist()
