"""Unit tests for delta detection and mocked OpenAI Vector Store synchronization."""

from pathlib import Path
from types import SimpleNamespace

from src.cleaner import CleanedArticle
from src.config import Settings
from src.sync import ExistingStoreFile, compute_delta, sync_articles_to_vector_store


def _make_article(article_id: str, content_hash: str, body: str = "Sample body") -> CleanedArticle:
    return CleanedArticle(
        id=article_id,
        title=f"Article {article_id}",
        slug=f"{article_id}-article",
        html_url=f"https://support.optisigns.com/hc/en-us/articles/{article_id}",
        updated_at="2026-12-01T00:00:00Z",
        markdown=f"# Article {article_id}\n\n{body}\n",
        content_hash=content_hash,
    )


def test_compute_delta_classifies_added_updated_and_skipped() -> None:
    articles = [
        _make_article("1", "hash-1-same"),
        _make_article("2", "hash-2-new"),
        _make_article("3", "hash-3-brand-new"),
        _make_article("4", "hash-4-retry"),
    ]
    existing = {
        "1": [ExistingStoreFile("file_1", "1", "hash-1-same", "2026-12-01T00:00:00Z", "completed")],
        "2": [ExistingStoreFile("file_2_old", "2", "hash-2-old", "2026-11-01T00:00:00Z", "completed")],
        "4": [ExistingStoreFile("file_4_bad", "4", "hash-4-retry", "2026-12-01T00:00:00Z", "failed")],
    }

    plan = compute_delta(articles, existing)

    assert [a.id for a in plan.to_add] == ["3"]
    assert [a.id for a in plan.skipped] == ["1"]
    assert [a.id for a, _ in plan.to_update] == ["2", "4"]
    assert plan.to_update[0][1][0].file_id == "file_2_old"


class _FakeFilesAPI:
    def __init__(self) -> None:
        self.created: list[str] = []
        self.deleted: list[str] = []

    def create(self, *, file, purpose: str):
        filename = file[0]
        file_id = f"file_new_{len(self.created) + 1}"
        self.created.append(filename)
        return SimpleNamespace(id=file_id)

    def delete(self, file_id: str):
        self.deleted.append(file_id)
        return SimpleNamespace(id=file_id, deleted=True)


class _FakeVectorStoreFilesAPI:
    def __init__(self, initial_files: list[SimpleNamespace]) -> None:
        self.initial_files = initial_files
        self.attached: list[dict] = []
        self.detached: list[str] = []

    def list(self, *, vector_store_id: str, limit: int = 100):
        return list(self.initial_files)

    def create_and_poll(self, *, file_id: str, vector_store_id: str, attributes: dict, chunking_strategy: dict):
        self.attached.append(
            {
                "file_id": file_id,
                "vector_store_id": vector_store_id,
                "attributes": attributes,
                "chunking_strategy": chunking_strategy,
            }
        )
        return SimpleNamespace(id=file_id, status="completed", attributes=attributes)

    def delete(self, *, file_id: str, vector_store_id: str):
        self.detached.append(file_id)
        return SimpleNamespace(id=file_id, deleted=True)


class _FakeOpenAIClient:
    def __init__(self, initial_files: list[SimpleNamespace]) -> None:
        self.files = _FakeFilesAPI()
        self.vs_files = _FakeVectorStoreFilesAPI(initial_files)
        self.vector_stores = SimpleNamespace(
            retrieve=lambda store_id: SimpleNamespace(id=store_id, name="signage-kb-store", status="completed"),
            list=lambda limit=100: [],
            create=lambda name: SimpleNamespace(id="vs_created", name=name, status="completed"),
            files=self.vs_files,
        )


def test_sync_articles_uploads_only_delta_and_deletes_old_versions() -> None:
    articles = [
        _make_article("1", "hash-1-unchanged"),
        _make_article("2", "hash-2-updated"),
        _make_article("3", "hash-3-added"),
    ]
    initial_store_files = [
        SimpleNamespace(
            id="file_1",
            status="completed",
            attributes={"article_id": "1", "content_hash": "hash-1-unchanged", "updated_at": "2026-12-01T00:00:00Z"},
        ),
        SimpleNamespace(
            id="file_2_old",
            status="completed",
            attributes={"article_id": "2", "content_hash": "hash-2-old", "updated_at": "2026-11-01T00:00:00Z"},
        ),
    ]
    fake_client = _FakeOpenAIClient(initial_store_files)
    settings = Settings(
        api_key="test-key",
        vector_store_id="vs_test123",
        vector_store_name="signage-kb-store",
        zendesk_base_url="https://support.optisigns.com",
        zendesk_locale="en-us",
        max_articles=75,
        output_dir=Path("data/articles"),
        chunk_max_tokens=800,
        chunk_overlap_tokens=150,
        dry_run=False,
        max_workers=2,
    )

    summary = sync_articles_to_vector_store(articles, settings, client=fake_client)

    assert summary.vector_store_id == "vs_test123"
    assert summary.added == 1
    assert summary.updated == 1
    assert summary.skipped == 1
    assert summary.failed == 0
    assert summary.files_embedded == 2
    assert summary.chunks_embedded == 2
    assert summary.total_store_files == 3

    # Ensure only the updated old version was removed from both the vector store and Files API
    assert fake_client.vs_files.detached == ["file_2_old"]
    assert fake_client.files.deleted == ["file_2_old"]
    assert len(fake_client.vs_files.attached) == 2
    assert all(
        item["chunking_strategy"]["type"] == "static"
        and item["chunking_strategy"]["static"]["max_chunk_size_tokens"] == 800
        for item in fake_client.vs_files.attached
    )
