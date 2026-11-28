"""Slim runtime config for the public agent kit (no payments / OSS secrets)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[1]  # .../backend


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_prefix="TM_",
        extra="ignore",
    )

    app_name: str = "quanthealth-agent"
    ai_base_url: str = "http://localhost:4000"
    ai_api_key: str = "sk-local-dev"
    ai_model: str = "fast"
    ai_timeout: float = 25.0
    ai_max_retries: int = 3
    llm_enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8011
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173"


@lru_cache
def get_settings() -> Settings:
    return Settings()
