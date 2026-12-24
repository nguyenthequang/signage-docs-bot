"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    return int(value.strip())


@dataclass(frozen=True)
class Settings:
    api_key: str
    vector_store_id: str | None
    vector_store_name: str
    zendesk_base_url: str
    zendesk_locale: str
    max_articles: int
    output_dir: Path
    chunk_max_tokens: int
    chunk_overlap_tokens: int
    dry_run: bool
    request_timeout_seconds: float = 30.0
    max_workers: int = 4

    @classmethod
    def from_env(cls, *, require_api_key: bool = True) -> "Settings":
        load_dotenv()

        api_key = (os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
        dry_run = _parse_bool(os.getenv("DRY_RUN"), default=False)

        if require_api_key and not dry_run and not api_key:
            raise ValueError(
                "Missing API key. Set API_KEY or OPENAI_API_KEY in the environment "
                "(or pass -e API_KEY=... to docker run)."
            )

        vector_store_id = (os.getenv("VECTOR_STORE_ID") or "").strip() or None
        vector_store_name = (
            os.getenv("VECTOR_STORE_NAME") or "signage-kb-store"
        ).strip()
        zendesk_base_url = (
            os.getenv("ZENDESK_BASE_URL") or "https://support.optisigns.com"
        ).rstrip("/")
        zendesk_locale = (os.getenv("ZENDESK_LOCALE") or "en-us").strip()
        max_articles = _parse_int(os.getenv("MAX_ARTICLES"), default=75)
        output_dir = Path((os.getenv("OUTPUT_DIR") or "data/articles").strip())
        chunk_max_tokens = _parse_int(os.getenv("CHUNK_MAX_TOKENS"), default=800)
        chunk_overlap_tokens = _parse_int(os.getenv("CHUNK_OVERLAP_TOKENS"), default=150)

        if chunk_overlap_tokens >= chunk_max_tokens:
            raise ValueError(
                f"CHUNK_OVERLAP_TOKENS ({chunk_overlap_tokens}) must be smaller than "
                f"CHUNK_MAX_TOKENS ({chunk_max_tokens})."
            )

        return cls(
            api_key=api_key,
            vector_store_id=vector_store_id,
            vector_store_name=vector_store_name,
            zendesk_base_url=zendesk_base_url,
            zendesk_locale=zendesk_locale,
            max_articles=max_articles,
            output_dir=output_dir,
            chunk_max_tokens=chunk_max_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
            dry_run=dry_run,
        )
