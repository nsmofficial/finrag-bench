"""Centralised configuration. All env vars resolve here so the rest of the code never reads os.environ directly."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM providers ─────────────────────────────────────────────
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"

    # ── Embedding / rerank providers ──────────────────────────────
    cohere_api_key: str | None = None
    voyage_api_key: str | None = None

    # ── Vector store ──────────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    finrag_vector_backend: Literal["qdrant", "faiss"] = "qdrant"

    # ── Postgres ──────────────────────────────────────────────────
    postgres_url: str = "postgresql+psycopg://finrag:finrag@localhost:5432/finrag"

    # ── SEC EDGAR ─────────────────────────────────────────────────
    sec_user_agent: str = "FinRAG-Bench research apps@example.com"

    # ── Defaults ──────────────────────────────────────────────────
    finrag_default_llm: str = "anthropic:claude-sonnet-4-6"
    finrag_default_judge_llm: str = "anthropic:claude-opus-4-6"
    finrag_default_embedder: str = "openai:text-embedding-3-large"
    finrag_default_reranker: str = "cohere:rerank-english-v3.0"

    # ── Observability ─────────────────────────────────────────────
    otel_exporter_otlp_endpoint: str | None = None
    otel_service_name: str = "finrag-bench"

    # ── Paths ─────────────────────────────────────────────────────
    finrag_cache_dir: Path = Field(default=Path("./data/cache"))
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @property
    def cache_dir(self) -> Path:
        self.finrag_cache_dir.mkdir(parents=True, exist_ok=True)
        return self.finrag_cache_dir


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Singleton settings accessor. Cached so we read .env once per process."""
    return Settings()
