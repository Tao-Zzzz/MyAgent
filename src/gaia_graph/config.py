"""Configuration loading for Gaia Graph."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Runtime settings for model access."""

    openai_api_key: str | None
    openai_base_url: str | None
    openai_model: str
    openai_embedding_model: str


def load_settings(model: str | None = None) -> Settings:
    """Load settings from `.env` and environment variables."""

    load_dotenv()
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
        openai_model=model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
        openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small",
    )
