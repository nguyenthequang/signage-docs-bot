# signage-docs-bot

Automated Help Center scraper, Markdown normalizer, and daily delta-sync worker for an OpenAI Vector Store support assistant.

## Setup

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.sample .env
```

Set `API_KEY` (or `OPENAI_API_KEY`) in `.env`. `VECTOR_STORE_ID` is optional — if omitted, the worker automatically reuses or creates `signage-kb-store`.

## Run Locally & via Docker

```bash
# Scrape, clean, and count chunks without calling OpenAI
python main.py --dry-run

# Full sync (scrape -> clean -> delta upload -> log counts)
python main.py

# Unit tests
pytest -v

# Docker (runs once and exits 0)
docker build -t signage-docs-bot .
docker run --rm -e API_KEY=sk-... signage-docs-bot main.py
```

## Chunking & Delta Sync Strategy

- **Article selection & cleaning:** Fetches published articles via the Zendesk Help Center v2 API, selects the top 75 by engagement and recency (`MAX_ARTICLES=75`, configurable to `0` for all 399), strips scripts/nav/base64 noise, converts callouts to blockquotes, preserves headings, fenced code blocks, tables, and relative links, and embeds `Article URL:` in both the top metadata block and footer.
- **Chunking:** Uses OpenAI static chunking (`max_chunk_size_tokens=800`, `chunk_overlap_tokens=150`, totaling 214 chunks across 75 files). 800-token chunks keep multi-step setup guides together with their caveats and `Article URL:` metadata, while 150-token overlap preserves context across section boundaries.
- **Stateless delta sync:** Each uploaded file stores `article_id`, SHA-256 `content_hash`, and `updated_at` in OpenAI Vector Store `attributes`. On every daily run, unchanged files are skipped, new articles are uploaded, and updated articles replace and delete their superseded vector store + file objects — requiring no external state database across ephemeral container runs.

## Daily Cloud Job & Logs

Deployed on **Google Cloud Run Jobs** (`signage-docs-sync`, `us-central1`) triggered daily at `0 2 * * *` (UTC) via **Cloud Scheduler**.

- **Last run log artifact:** [`docs/last-run.log`](docs/last-run.log) (`Execution signage-docs-sync-dfrlx` — `added=0 updated=0 skipped=75 failed=0`, `exit(0)`)
- **Cloud Run Logs & Scheduler Trigger:** [`docs/gcp-logs.jpg`](docs/gcp-logs.jpg) · [`docs/gcp-trigger.png`](docs/gcp-trigger.png)

## Assistant Sanity Check

Prompt: **"How do I add a YouTube video?"** (OpenAI Playground connected via File Search to API-populated `signage-kb-store`):

| System Prompt & File Search Query | Grounded Answer & Source Citation |
|---|---|
| ![Playground prompt and file search](docs/sanity-check-1.png) | ![Playground answer with citation](docs/sanity-check-2.png) |
