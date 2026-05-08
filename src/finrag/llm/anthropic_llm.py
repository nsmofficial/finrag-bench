"""Anthropic Claude provider."""

from __future__ import annotations

from collections.abc import AsyncIterator

from finrag.config import get_settings
from finrag.llm.base import LLM, LLMResponse, Message


class AnthropicLLM(LLM):
    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        from anthropic import AsyncAnthropic

        settings = get_settings()
        if not settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self._client = AsyncAnthropic(api_key=settings.anthropic_api_key)
        self._model = model
        self.name = f"anthropic:{model}"

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        system, msgs = self._split_system(messages)
        resp = await self._client.messages.create(
            model=self._model,
            system=system or None,
            messages=msgs,
            temperature=temperature,
            max_tokens=max_tokens,
            stop_sequences=stop,
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return LLMResponse(
            text=text,
            model=self._model,
            prompt_tokens=resp.usage.input_tokens,
            completion_tokens=resp.usage.output_tokens,
            finish_reason=resp.stop_reason,
        )

    async def stream(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        system, msgs = self._split_system(messages)
        async with self._client.messages.stream(
            model=self._model,
            system=system or None,
            messages=msgs,
            temperature=temperature,
            max_tokens=max_tokens,
        ) as stream:
            async for chunk in stream.text_stream:
                yield chunk

    @staticmethod
    def _split_system(messages: list[Message]) -> tuple[str, list[dict]]:
        system_parts = [m.content for m in messages if m.role == "system"]
        msgs = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        return "\n\n".join(system_parts), msgs
