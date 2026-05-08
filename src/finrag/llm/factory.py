"""Build an LLM by descriptor — 'anthropic:claude-sonnet-4-6', 'openai:gpt-4o-mini',
'ollama:llama3.1:8b'. The descriptor format keeps CLI flags / config files terse."""

from __future__ import annotations

from finrag.llm.base import LLM


def build_llm(descriptor: str) -> LLM:
    if ":" not in descriptor:
        raise ValueError(
            f"LLM descriptor must be 'provider:model', got {descriptor!r}"
        )
    provider, _, model = descriptor.partition(":")
    provider = provider.lower()

    if provider == "anthropic":
        from finrag.llm.anthropic_llm import AnthropicLLM

        return AnthropicLLM(model=model)
    if provider == "openai":
        from finrag.llm.openai_llm import OpenAILLM

        return OpenAILLM(model=model)
    if provider == "ollama":
        from finrag.llm.ollama_llm import OllamaLLM

        return OllamaLLM(model=model)
    raise ValueError(f"unknown LLM provider: {provider}")
