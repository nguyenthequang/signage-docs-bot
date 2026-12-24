"""HTML sanitization and clean Markdown conversion for Help Center articles."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup, Comment, Tag
from markdownify import MarkdownConverter

from src.scraper import RawArticle

# Tags that carry no documentation content (navigation, chrome, ads, scripts)
NOISE_TAGS = (
    "script",
    "style",
    "noscript",
    "nav",
    "header",
    "footer",
    "form",
    "button",
    "svg",
    "canvas",
)

# CSS class/id fragments commonly associated with nav, breadcrumbs, ads, or voting chrome
NOISE_SELECTOR = (
    ".breadcrumbs, .article-votes, .article-relatives, .article-footer, "
    ".share, .advertisement, .ad-banner, [role='navigation'], [role='banner']"
)

# Filename-like default alt texts Zendesk inserts for unlabeled screenshots
GENERIC_ALT_PATTERN = re.compile(
    r"^(mceclip\d+|image\d*|screenshot\d*|img_\d+|untitled)(\.[a-z0-9]{2,5})?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CleanedArticle:
    """Normalized Markdown article ready for disk persistence and vector indexing."""

    id: str
    title: str
    slug: str
    html_url: str
    updated_at: str
    markdown: str
    content_hash: str

    @property
    def filename(self) -> str:
        return f"{self.slug}.md"


class _CleanMarkdownConverter(MarkdownConverter):
    """Markdownify converter tuned for Zendesk Help Center articles."""

    def convert_pre(self, el: Tag, text: str, *args, **kwargs) -> str:
        """Preserve fenced code blocks and detect language hints if present."""
        code_tag = el.find("code")
        code_el = code_tag if isinstance(code_tag, Tag) else el

        language = ""
        classes = list(code_el.get("class") or []) + list(el.get("class") or [])
        for cls in classes:
            match = re.match(r"^(?:language|lang)-([a-zA-Z0-9_+-]+)$", cls)
            if match:
                language = match.group(1).lower()
                break

        raw_code = code_el.get_text()
        raw_code = raw_code.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
        if not raw_code.strip():
            return ""
        return f"\n\n```{language}\n{raw_code}\n```\n\n"

    def convert_img(self, el: Tag, text: str, *args, **kwargs) -> str:
        """Keep meaningful alt-text images; drop decorative or base64 data-URI images."""
        src = (el.get("src") or "").strip()
        alt = re.sub(r"\s+", " ", (el.get("alt") or "").strip())

        if not src or src.startswith("data:image/"):
            return ""
        if not alt or GENERIC_ALT_PATTERN.match(alt):
            return ""
        return f"![{alt}]({src})"

    def convert_a(self, el: Tag, text: str, *args, **kwargs) -> str:
        """Preserve relative links and external URLs cleanly."""
        href = (el.get("href") or "").strip()
        label = re.sub(r"\s+", " ", text or "").strip()
        if not href:
            return label
        if not label:
            return ""
        return f"[{label}]({href})"


def _sanitize_soup(soup: BeautifulSoup) -> None:
    """Remove non-content noise while preserving structure, links, callouts, tables, and code."""
    # Remove HTML comments
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()

    # Remove noise tags and known nav/ad selectors
    for tag in soup.find_all(NOISE_TAGS):
        tag.decompose()
    for tag in soup.select(NOISE_SELECTOR):
        tag.decompose()

    # Replace embedded video iframes with a clean link; drop empty/ad iframes
    for iframe in soup.find_all("iframe"):
        src = (iframe.get("src") or "").strip()
        if src and any(host in src.lower() for host in ("youtube.com", "youtu.be", "vimeo.com", "loom.com")):
            link = soup.new_tag("a", href=src)
            link.string = f"Embedded Video ({src})"
            iframe.replace_with(link)
        else:
            iframe.decompose()

    # Remove empty anchor bookmarks like <a name="Section"></a>
    for anchor in soup.find_all("a"):
        if not anchor.get("href") and not anchor.get_text(strip=True):
            anchor.decompose()

    # Drop 1x1 tracking pixels and inline base64 data-URI images
    for img in soup.find_all("img"):
        src = (img.get("src") or "").strip()
        width = str(img.get("width") or "").strip()
        height = str(img.get("height") or "").strip()
        if src.startswith("data:image/") or (width == "1" and height == "1"):
            img.decompose()

    # Unwrap styling-only wrapper spans/fonts so headings and inline formatting stay clean
    for wrapper in soup.find_all(["span", "font"]):
        wrapper.unwrap()

    # Convert Zendesk 1-column TIP/NOTE/WARNING/IMPORTANT layout tables into clean blockquotes
    callout_labels = {"TIP", "NOTE", "IMPORTANT", "WARNING", "CAUTION", "INFO"}
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if len(rows) < 2:
            continue
        row_cells = [row.find_all(["td", "th"], recursive=False) for row in rows]
        if not all(len(cells) == 1 for cells in row_cells):
            continue
        first_text = row_cells[0][0].get_text(" ", strip=True).rstrip(":").upper()
        if first_text in callout_labels:
            bq = soup.new_tag("blockquote")
            header_p = soup.new_tag("p")
            strong = soup.new_tag("strong")
            strong.string = f"{first_text}:"
            header_p.append(strong)
            bq.append(header_p)
            for cells in row_cells[1:]:
                cell = cells[0]
                if cell.get_text(strip=True):
                    content_p = soup.new_tag("p")
                    for child in list(cell.contents):
                        content_p.append(child.extract())
                    bq.append(content_p)
            table.replace_with(bq)

    # Remove empty paragraphs/divs that contain no text and no meaningful media
    for block in soup.find_all(["p", "div"]):
        if not block.get_text(strip=True) and not block.find(["img", "table", "pre", "hr"]):
            block.decompose()


def _normalize_markdown(text: str) -> str:
    """Normalize whitespace, Unicode quirks, and Markdown list/heading formatting."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")

    # Tighten list items where Zendesk HTML placed a newline before <strong>/<p>
    text = re.sub(r"^([ \t]*(?:[-*+]|\d+\.))\s*\n[ \t]*", r"\1 ", text, flags=re.MULTILINE)

    # Ensure blank line before headings (outside fenced code blocks)
    lines = text.split("\n")
    normalized_lines: list[str] = []
    in_code_fence = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            normalized_lines.append(line.rstrip())
            continue

        if in_code_fence:
            normalized_lines.append(line.rstrip())
            continue

        cleaned_line = line.rstrip()
        if re.match(r"^#{1,6}\s+", cleaned_line) and normalized_lines and normalized_lines[-1] != "":
            normalized_lines.append("")
        normalized_lines.append(cleaned_line)

    result = "\n".join(normalized_lines)
    # Collapse 3+ consecutive newlines into at most 2
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def html_to_markdown(html: str) -> str:
    """Convert raw Help Center HTML into clean Markdown."""
    if not html or not html.strip():
        return ""

    soup = BeautifulSoup(html, "lxml")
    body = soup.body if soup.body else soup
    _sanitize_soup(body)

    converter = _CleanMarkdownConverter(
        heading_style="ATX",
        bullets="-",
        strong_em_symbol="*",
        escape_asterisks=False,
        escape_underscores=False,
    )
    raw_md = converter.convert_soup(body)
    return _normalize_markdown(raw_md)


def clean_article(article: RawArticle) -> CleanedArticle:
    """Convert a RawArticle into a CleanedArticle with canonical Article URL metadata and SHA-256 hash."""
    body_md = html_to_markdown(article.body_html)

    header_lines = [
        f"# {article.title}",
        "",
        f"Article URL: {article.html_url}",
        f"Article ID: {article.id}",
    ]
    if article.updated_at:
        header_lines.append(f"Last Updated: {article.updated_at}")

    sections = [
        "\n".join(header_lines),
        "---",
        body_md,
        "---",
        f"Article URL: {article.html_url}",
    ]
    markdown = "\n\n".join(part for part in sections if part) + "\n"
    content_hash = hashlib.sha256(markdown.encode("utf-8")).hexdigest()

    return CleanedArticle(
        id=article.id,
        title=article.title,
        slug=article.slug,
        html_url=article.html_url,
        updated_at=article.updated_at,
        markdown=markdown,
        content_hash=content_hash,
    )


def save_articles(articles: list[CleanedArticle], output_dir: Path) -> list[Path]:
    """Write cleaned Markdown articles to disk as `<slug>.md`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []
    for article in articles:
        target = output_dir / article.filename
        target.write_text(article.markdown, encoding="utf-8", newline="\n")
        written_paths.append(target)
    return written_paths
