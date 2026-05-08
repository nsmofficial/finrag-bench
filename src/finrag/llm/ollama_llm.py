"""Ollama (local) provider — exposes any GGUF model running on localhost."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx

from finrag.config import get_settings
from finrag.llm.base import LLM, LLMResponse, Message


class OllamaLLM(LLM):
    def __init__(self, model: str = "llama3.1:8b") -> None:
        settings = get_settings()
        self._base = settings.ollama_base_url.rstrip("/")
        self._model = model
        self.name = f"ollama:{model}"

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{self._base}/api/chat",
                json={
                    "model": self._model,
                    "messages": [{"role": m.role, "content": m.content} for m in messages],
                    "stream": False,
                    "options": {"temperature": temperature, "num_predict": max_tokens},
                },
            )
            resp.raise_for_status()
            data = resp.json()
        return LLMResponse(
            text=data["message"]["content"],
            model=self._model,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            finish_reason="stop",
        )

    async def stream(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        import json

        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST",
                f"{self._base}/api/chat",
                json={
                    "model": self._model,
                    "messages": [{"role": m.role, "content": m.content} for m in messages],
                    "stream": True,
                    "options": {"temperature": temperature, "num_predict": max_tokens},
                },
            ) as resp:
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    payload = json.loads(line)
                    if payload.get("done"):
                        return
                    msg = payload.get("message", {}).get("content", "")
                    if msg:
                        yield msg
