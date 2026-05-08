"""Embedding base class. All providers normalise to L2 unit length so cosine ≈ dot."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    name: str
    dim: int

    @abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]:
        out = await self.embed_texts([text])
        return out[0]

    @staticmethod
    def _l2_normalize(vec: list[float]) -> list[float]:
        a = np.asarray(vec, dtype=np.float32)
        n = float(np.linalg.norm(a))
        if n == 0:
            return vec
        return (a / n).tolist()
