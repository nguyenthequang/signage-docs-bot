"""Unit tests for HTML sanitization and Markdown normalization."""

from src.cleaner import clean_article, html_to_markdown
from src.scraper import RawArticle


def test_html_to_markdown_preserves_structure_and_strips_noise() -> None:
    sample_html = """
    <nav class="breadcrumbs"><a href="/">Home</a></nav>
    <script>alert("tracking");</script>
    <style>.hidden { display: none; }</style>
    <p><a name="Setup"></a></p>
    <h2><span style="color:#333;">Setup Guide</span></h2>
    <p>See <a href="/hc/en-us/articles/12345">Getting Started</a> or jump to <a href="#Tips">Tips</a>.</p>
    <pre><code class="language-json">{"screen": "lobby", "muted": true}</code></pre>
    <img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==" alt="inline" />
    <img src="https://example.com/mce.png" alt="mceclip0.png" />
    <img src="https://example.com/ui.png" alt="YouTube settings dialog" />
    """

    md = html_to_markdown(sample_html)

    assert "alert(" not in md
    assert "breadcrumbs" not in md
    assert "data:image/" not in md
    assert "mceclip0.png" not in md

    assert "## Setup Guide" in md
    assert "[Getting Started](/hc/en-us/articles/12345)" in md
    assert "[Tips](#Tips)" in md
    assert '```json\n{"screen": "lobby", "muted": true}\n```' in md
    assert "![YouTube settings dialog](https://example.com/ui.png)" in md


def test_callout_table_converted_while_data_table_preserved() -> None:
    sample_html = """
    <table>
      <tr><td><strong>NOTE</strong></td></tr>
      <tr><td>Works on any plan.</td></tr>
    </table>
    <table>
      <tr><th>Device</th><th>Free Plan</th></tr>
      <tr><td>Raspberry Pi</td><td>Yes</td></tr>
    </table>
    """

    md = html_to_markdown(sample_html)

    assert "> **NOTE:**" in md
    assert "> Works on any plan." in md
    assert "| Device | Free Plan |" in md
    assert "| Raspberry Pi | Yes |" in md


def test_clean_article_injects_article_url_and_deterministic_hash() -> None:
    raw = RawArticle(
        id="360051014713",
        title="How to Use YouTube with OptiSigns",
        slug="360051014713-how-to-use-youtube-with-optisigns",
        html_url="https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns",
        updated_at="2026-11-25T18:07:32Z",
        created_at="2020-07-01T00:00:00Z",
        section_id=123,
        label_names=("youtube",),
        body_html="<p>Paste your video link and click <strong>Save</strong>.</p>",
    )

    cleaned_1 = clean_article(raw)
    cleaned_2 = clean_article(raw)

    assert cleaned_1.filename == "360051014713-how-to-use-youtube-with-optisigns.md"
    assert cleaned_1.content_hash == cleaned_2.content_hash
    assert cleaned_1.markdown.count(f"Article URL: {raw.html_url}") == 2
    assert "# How to Use YouTube with OptiSigns" in cleaned_1.markdown
