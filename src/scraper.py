"""Zendesk Help Center API scraper with pagination and retries."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RawArticle:
    """Raw article payload fetched from the Zendesk Help Center API."""

    id: str
    title: str
    slug: str
    html_url: str
    updated_at: str
    created_at: str
    section_id: int | None
    label_names: tuple[str, ...]
    body_html: str
    vote_count: int = 0
    vote_sum: int = 0


def build_slug(article_id: str | int, html_url: str, title: str) -> str:
    """Build a deterministic, collision-free, filesystem-safe slug for an article."""
    path_segment = urlparse(html_url).path.rstrip("/").split("/")[-1]
    candidate = path_segment if path_segment else f"{article_id}-{title}"

    # Normalize to lowercase alphanumeric + hyphens
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", candidate).strip("-").lower()
    if not slug.startswith(str(article_id)):
        slug = f"{article_id}-{slug}" if slug else str(article_id)
    return slug[:110].rstrip("-")


def _get_json_with_retries(
    client: httpx.Client,
    url: str,
    *,
    max_retries: int = 4,
    backoff_seconds: float = 1.5,
) -> dict:
    """Perform a GET request with exponential backoff on transient/rate-limit errors."""
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.get(url)
            if response.status_code == 429:
                retry_after = float(
                    response.headers.get("Retry-After", backoff_seconds * attempt)
                )
                logger.warning(
                    "Rate limited by Zendesk (429). Sleeping %.1fs (attempt %d/%d).",
                    retry_after,
                    attempt,
                    max_retries,
                )
                time.sleep(retry_after)
                continue

            if response.status_code >= 500:
                delay = backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "Zendesk returned HTTP %d. Retrying in %.1fs (attempt %d/%d).",
                    response.status_code,
                    delay,
                    attempt,
                    max_retries,
                )
                time.sleep(delay)
                continue

            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as exc:
            last_error = exc
            if attempt == max_retries:
                break
            delay = backoff_seconds * (2 ** (attempt - 1))
            logger.warning(
                "HTTP error fetching %s: %s. Retrying in %.1fs (attempt %d/%d).",
                url,
                exc,
                delay,
                attempt,
                max_retries,
            )
            time.sleep(delay)

    raise RuntimeError(f"Failed to fetch {url} after {max_retries} attempts") from last_error


def fetch_articles(
    base_url: str = "https://support.optisigns.com",
    locale: str = "en-us",
    *,
    max_articles: int = 75,
    per_page: int = 100,
    timeout_seconds: float = 30.0,
) -> list[RawArticle]:
    """Fetch published Help Center articles via the Zendesk v2 REST API.

    When ``max_articles > 0``, all published articles are ranked by engagement
    (``vote_count``, ``vote_sum``, then ``updated_at`` descending) so core
    high-traffic guides are prioritized over low-traffic posts.

    Args:
        base_url: Help Center base URL (no trailing slash required).
        locale: Zendesk locale code (e.g. 'en-us').
        max_articles: Maximum number of published articles to return (0 = all).
        per_page: Page size for Zendesk pagination (max 100).
        timeout_seconds: HTTP request timeout.
    """
    page_size = min(max(per_page, 1), 100)
    next_url: str | None = (
        f"{base_url.rstrip('/')}/api/v2/help_center/{locale}/articles.json"
        f"?per_page={page_size}"
    )
    articles: list[RawArticle] = []
    seen_ids: set[str] = set()
    page_num = 0

    headers = {
        "User-Agent": "signage-docs-bot/1.0 (+HelpCenterSync)",
        "Accept": "application/json",
    }

    with httpx.Client(headers=headers, timeout=timeout_seconds, follow_redirects=True) as client:
        while next_url:
            page_num += 1
            payload = _get_json_with_retries(client, next_url)
            page_items = payload.get("articles") or []
            logger.info(
                "Fetched page %d (%d raw items, total reported=%s)",
                page_num,
                len(page_items),
                payload.get("count"),
            )

            for item in page_items:
                if item.get("draft"):
                    continue
                body_html = (item.get("body") or "").strip()
                if not body_html:
                    continue

                article_id = str(item["id"])
                if article_id in seen_ids:
                    continue
                seen_ids.add(article_id)

                title = (item.get("title") or "").strip() or f"Article {article_id}"
                html_url = (item.get("html_url") or "").strip()
                slug = build_slug(article_id, html_url, title)

                articles.append(
                    RawArticle(
                        id=article_id,
                        title=title,
                        slug=slug,
                        html_url=html_url,
                        updated_at=(item.get("updated_at") or "").strip(),
                        created_at=(item.get("created_at") or "").strip(),
                        section_id=item.get("section_id"),
                        label_names=tuple(item.get("label_names") or ()),
                        body_html=body_html,
                        vote_count=int(item.get("vote_count") or 0),
                        vote_sum=int(item.get("vote_sum") or 0),
                    )
                )

            next_url = payload.get("next_page")

    articles.sort(
        key=lambda a: (a.vote_count, a.vote_sum, a.updated_at),
        reverse=True,
    )
    if max_articles > 0 and len(articles) > max_articles:
        logger.info(
            "Selected top %d of %d published articles (ranked by engagement & recency).",
            max_articles,
            len(articles),
        )
        articles = articles[:max_articles]
    else:
        logger.info("Fetched %d published non-empty articles.", len(articles))

    return articles
