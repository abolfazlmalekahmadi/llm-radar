from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/llmradar/config.py -> repo root is parents[2]
REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """All runtime configuration. Override with LLMRADAR_* env vars or a .env file."""

    model_config = SettingsConfigDict(
        env_prefix="LLMRADAR_",
        # The project's .env lives at the repo root (docker-compose reads it too), so read
        # it regardless of the working directory; a cwd .env still overrides it if present.
        env_file=[str(REPO_ROOT / ".env"), ".env"],
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "dev"
    log_level: str = "INFO"

    # Database. Defaults to a SQLite file so a local run needs zero setup;
    # docker-compose sets a PostgreSQL URL for the real thing.
    database_url: str = f"sqlite:///{REPO_ROOT / 'llmradar.db'}"
    sources_file: Path = REPO_ROOT / "sources.yaml"
    gpu_catalog_file: Path = REPO_ROOT / "gpu_catalog.yaml"
    gpu_sources_file: Path = REPO_ROOT / "gpu_sources.yaml"
    gpu_cache_file: Path = REPO_ROOT / "gpu_live.json"
    gpu_refresh_interval: int = 1800  # seconds between live GPU price refreshes
    runpod_api_key: str | None = None

    # News translation (EN -> FA) for the Persian-first Metis Radar UI.
    # Uses the chat endpoint above; cached in a gitignored JSON file.
    translate_cache_file: Path = REPO_ROOT / "news_i18n.json"
    translate_enabled: bool = True
    translate_interval: int = 900  # seconds between translation passes
    translate_batch: int = 40      # newest news items translated per pass

    # Crawling
    user_agent: str = "LLMRadar/0.1 (+https://example.com/llm-radar; contact: ops@example.com)"
    http_timeout: float = 30.0
    http_max_retries: int = 3
    domain_min_interval: float = 2.0  # seconds between requests to the same host (spec §4.6)
    circuit_breaker_threshold: int = 5  # consecutive failures before a source is parked (spec §4.7)

    # OpenRouter
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_api_key: str | None = None
    # When ingesting, fetch per-provider endpoints for at most this many models per pass
    # (new + most recent + everything with a matching model row). 0 = unlimited.
    openrouter_endpoints_budget: int = 40

    # LLM classifier (stage 4)
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-4-5"

    # Radar Advisor — agentic chat (any OpenAI-compatible endpoint).
    # No endpoint ships with the project: leave these empty and set real values in
    # your own .env (gitignored), or let each user enter theirs in ⚙ Settings.
    chat_base_url: str = ""
    chat_api_key: str | None = None
    chat_model: str = ""
    chat_timeout: float = 120.0

    # Telegram bot (stage 5)
    telegram_bot_token: str | None = None

    cors_origins: list[str] = ["http://localhost:3000"]


@lru_cache
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
