"""Programmatic OpenAI Vector Store upload and stateless delta synchronization."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from openai import OpenAI

from src.chunking import estimate_chunks
from src.cleaner import CleanedArticle
from src.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExistingStoreFile:
    """Metadata for a file already attached to the OpenAI Vector Store."""

    file_id: str
    article_id: str
    content_hash: str
    updated_at: str
    status: str


@dataclass(frozen=True)
class DeltaPlan:
    """Categorized sync operations computed before touching the Vector Store."""

    to_add: list[CleanedArticle]
    to_update: list[tuple[CleanedArticle, list[ExistingStoreFile]]]
    skipped: list[CleanedArticle]


@dataclass(frozen=True)
class SyncSummary:
    """Structured counts logged at the end of each sync job."""

    vector_store_id: str
    added: int
    updated: int
    skipped: int
    failed: int
    files_embedded: int
    chunks_embedded: int
    total_store_files: int
    total_store_chunks: int


def compute_delta(
    articles: list[CleanedArticle],
    existing_by_article_id: dict[str, list[ExistingStoreFile]],
) -> DeltaPlan:
    """Compare freshly scraped articles against existing Vector Store file metadata."""
    to_add: list[CleanedArticle] = []
    to_update: list[tuple[CleanedArticle, list[ExistingStoreFile]]] = []
    skipped: list[CleanedArticle] = []

    for article in articles:
        existing = existing_by_article_id.get(article.id, [])
        if not existing:
            to_add.append(article)
            continue

        # Skip only when a single completed file matches the current content hash
        if (
            len(existing) == 1
            and existing[0].status == "completed"
            and existing[0].content_hash == article.content_hash
        ):
            skipped.append(article)
        else:
            to_update.append((article, existing))

    return DeltaPlan(to_add=to_add, to_update=to_update, skipped=skipped)


def get_or_create_vector_store(client: OpenAI, settings: Settings) -> str:
    """Resolve VECTOR_STORE_ID or find/create a store by VECTOR_STORE_NAME."""
    if settings.vector_store_id:
        store = client.vector_stores.retrieve(settings.vector_store_id)
        logger.info("Using configured Vector Store: %s (%s)", store.id, store.name)
        return store.id

    for store in client.vector_stores.list(limit=100):
        if store.name == settings.vector_store_name and store.status != "expired":
            logger.info("Found existing Vector Store by name: %s (%s)", store.id, store.name)
            return store.id

    created = client.vector_stores.create(name=settings.vector_store_name)
    logger.info("Created new Vector Store: %s (%s)", created.id, created.name)
    return created.id


def load_existing_store_files(
    client: OpenAI, vector_store_id: str
) -> dict[str, list[ExistingStoreFile]]:
    """Load article metadata stored directly on Vector Store file attributes."""
    by_article_id: dict[str, list[ExistingStoreFile]] = {}
    total_listed = 0

    for vs_file in client.vector_stores.files.list(
        vector_store_id=vector_store_id, limit=100
    ):
        total_listed += 1
        attrs = getattr(vs_file, "attributes", None) or {}
        article_id = str(attrs.get("article_id") or "").strip()
        if not article_id:
            continue

        entry = ExistingStoreFile(
            file_id=vs_file.id,
            article_id=article_id,
            content_hash=str(attrs.get("content_hash") or "").strip(),
            updated_at=str(attrs.get("updated_at") or "").strip(),
            status=str(vs_file.status),
        )
        by_article_id.setdefault(article_id, []).append(entry)

    logger.info(
        "Loaded %d existing files (%d tracked articles) from Vector Store %s",
        total_listed,
        len(by_article_id),
        vector_store_id,
    )
    return by_article_id


def _upload_and_attach_article(
    client: OpenAI,
    vector_store_id: str,
    article: CleanedArticle,
    settings: Settings,
) -> tuple[str, int]:
    """Upload Markdown via OpenAI Files API, attach with static chunking, and poll until ready."""
    uploaded = client.files.create(
        file=(article.filename, article.markdown.encode("utf-8"), "text/markdown"),
        purpose="assistants",
    )

    attributes = {
        "article_id": article.id,
        "content_hash": article.content_hash,
        "updated_at": article.updated_at,
        "slug": article.slug[:120],
        "article_url": article.html_url[:500],
    }
    chunking_strategy = {
        "type": "static",
        "static": {
            "max_chunk_size_tokens": settings.chunk_max_tokens,
            "chunk_overlap_tokens": settings.chunk_overlap_tokens,
        },
    }

    vs_file = client.vector_stores.files.create_and_poll(
        file_id=uploaded.id,
        vector_store_id=vector_store_id,
        attributes=attributes,
        chunking_strategy=chunking_strategy,
    )

    if vs_file.status != "completed":
        error_detail = getattr(vs_file, "last_error", None)
        _safe_delete_file(client, vector_store_id, uploaded.id)
        raise RuntimeError(
            f"Indexing failed for article {article.id} ({article.filename}): "
            f"status={vs_file.status}, error={error_detail}"
        )

    _, chunks = estimate_chunks(
        article.markdown,
        max_chunk_size_tokens=settings.chunk_max_tokens,
        chunk_overlap_tokens=settings.chunk_overlap_tokens,
    )
    return uploaded.id, chunks


def _safe_delete_file(client: OpenAI, vector_store_id: str, file_id: str) -> None:
    """Detach a file from the Vector Store and remove the underlying OpenAI File object."""
    try:
        client.vector_stores.files.delete(
            file_id=file_id, vector_store_id=vector_store_id
        )
    except Exception as exc:
        logger.warning(
            "Could not detach old file %s from store %s: %s",
            file_id,
            vector_store_id,
            exc,
        )

    try:
        client.files.delete(file_id)
    except Exception as exc:
        logger.warning("Could not delete old file object %s: %s", file_id, exc)


def sync_articles_to_vector_store(
    articles: list[CleanedArticle],
    settings: Settings,
    *,
    client: OpenAI | None = None,
) -> SyncSummary:
    """Delta-sync cleaned Markdown articles into an OpenAI Vector Store."""
    openai_client = client or OpenAI(api_key=settings.api_key)
    vector_store_id = get_or_create_vector_store(openai_client, settings)
    existing_by_id = load_existing_store_files(openai_client, vector_store_id)

    plan = compute_delta(articles, existing_by_id)
    logger.info(
        "Delta plan computed: to_add=%d, to_update=%d, skipped=%d",
        len(plan.to_add),
        len(plan.to_update),
        len(plan.skipped),
    )

    added = 0
    updated = 0
    failed = 0
    chunks_embedded = 0

    def _process_add(article: CleanedArticle) -> tuple[str, int]:
        _, chunks = _upload_and_attach_article(
            openai_client, vector_store_id, article, settings
        )
        return "added", chunks

    def _process_update(
        article: CleanedArticle, old_files: list[ExistingStoreFile]
    ) -> tuple[str, int]:
        _, chunks = _upload_and_attach_article(
            openai_client, vector_store_id, article, settings
        )
        for old in old_files:
            _safe_delete_file(openai_client, vector_store_id, old.file_id)
        return "updated", chunks

    work_items = len(plan.to_add) + len(plan.to_update)
    if work_items > 0:
        workers = max(1, min(settings.max_workers, work_items))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {}
            for article in plan.to_add:
                futures[executor.submit(_process_add, article)] = ("add", article)
            for article, old_files in plan.to_update:
                futures[executor.submit(_process_update, article, old_files)] = (
                    "update",
                    article,
                )

            for future in as_completed(futures):
                op, article = futures[future]
                try:
                    kind, chunks = future.result()
                    chunks_embedded += chunks
                    if kind == "added":
                        added += 1
                    else:
                        updated += 1
                    logger.info(
                        "[%s] %s (%d chunks)", kind.upper(), article.filename, chunks
                    )
                except Exception as exc:
                    failed += 1
                    logger.error(
                        "[FAILED] %s during %s: %s", article.filename, op, exc
                    )

    total_store_chunks = sum(
        estimate_chunks(
            a.markdown,
            max_chunk_size_tokens=settings.chunk_max_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
        )[1]
        for a in articles
    )

    return SyncSummary(
        vector_store_id=vector_store_id,
        added=added,
        updated=updated,
        skipped=len(plan.skipped),
        failed=failed,
        files_embedded=added + updated,
        chunks_embedded=chunks_embedded,
        total_store_files=added + updated + len(plan.skipped),
        total_store_chunks=total_store_chunks,
    )
