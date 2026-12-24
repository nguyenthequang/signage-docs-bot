"""Main entrypoint for Help Center scraping, Markdown normalization, and Vector Store delta sync."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.chunking import estimate_chunks
from src.cleaner import clean_article, save_articles
from src.config import Settings
from src.scraper import fetch_articles

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%SZ",
)
logger = logging.getLogger("signage-docs-bot")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape Help Center articles to clean Markdown and delta-sync to an OpenAI Vector Store."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scrape, clean, save Markdown files, and log chunk stats without calling OpenAI.",
    )
    parser.add_argument(
        "--max-articles",
        type=int,
        default=None,
        help="Override MAX_ARTICLES (0 = all published articles).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override OUTPUT_DIR where cleaned <slug>.md files are saved.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = Settings.from_env(require_api_key=not args.dry_run)

    dry_run = args.dry_run or settings.dry_run
    max_articles = (
        args.max_articles if args.max_articles is not None else settings.max_articles
    )
    output_dir = args.output_dir if args.output_dir is not None else settings.output_dir

    logger.info(
        "Starting Help Center sync (base_url=%s, locale=%s, max_articles=%s, dry_run=%s)",
        settings.zendesk_base_url,
        settings.zendesk_locale,
        max_articles if max_articles > 0 else "all",
        dry_run,
    )

    raw_articles = fetch_articles(
        base_url=settings.zendesk_base_url,
        locale=settings.zendesk_locale,
        max_articles=max_articles,
        timeout_seconds=settings.request_timeout_seconds,
    )
    cleaned_articles = [clean_article(article) for article in raw_articles]
    written_paths = save_articles(cleaned_articles, output_dir)

    total_tokens = 0
    total_chunks = 0
    for article in cleaned_articles:
        tokens, chunks = estimate_chunks(
            article.markdown,
            max_chunk_size_tokens=settings.chunk_max_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
        )
        total_tokens += tokens
        total_chunks += chunks

    logger.info(
        "Saved %d clean Markdown files to %s (total_tokens=%d, estimated_chunks=%d, "
        "chunk_max=%d, overlap=%d)",
        len(written_paths),
        output_dir,
        total_tokens,
        total_chunks,
        settings.chunk_max_tokens,
        settings.chunk_overlap_tokens,
    )

    if dry_run:
        logger.info("Dry-run enabled; skipping OpenAI Vector Store upload.")
        return 0

    from src.sync import sync_articles_to_vector_store

    summary = sync_articles_to_vector_store(cleaned_articles, settings)
    logger.info(
        "Sync complete | vector_store_id=%s | added=%d updated=%d skipped=%d failed=%d "
        "| files_embedded=%d chunks_embedded=%d | total_store_files=%d total_store_chunks=%d",
        summary.vector_store_id,
        summary.added,
        summary.updated,
        summary.skipped,
        summary.failed,
        summary.files_embedded,
        summary.chunks_embedded,
        summary.total_store_files,
        summary.total_store_chunks,
    )
    return 0 if summary.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
