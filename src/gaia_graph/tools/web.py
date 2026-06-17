"""Web search and fetch tools.

The search tool is deterministic by default so tests do not need network access.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class WebSearchResult:
    title: str
    snippet: str
    url: str | None = None
    source_id: str | None = None


@dataclass(frozen=True)
class WebFetchResult:
    title: str
    snippet: str
    url: str


def mock_web_search(query: str) -> list[WebSearchResult]:
    """Return stable search results for local tests and examples."""

    normalized_query = " ".join(query.split())
    return [
        WebSearchResult(
            title=f"Mock result for {normalized_query}",
            snippet=f"Mock evidence snippet about {normalized_query}.",
            url=f"https://example.com/search?q={normalized_query.replace(' ', '+')}",
        )
    ]


def web_fetch(url: str, timeout: float = 10.0) -> WebFetchResult:
    """Fetch a URL and extract a title plus short text snippet."""

    request = Request(url, headers={"User-Agent": "gaia-graph/0.1"})
    with urlopen(request, timeout=timeout) as response:
        html = response.read().decode("utf-8", errors="replace")
    title, snippet = extract_html_text(html)
    return WebFetchResult(title=title or url, snippet=snippet, url=url)


def extract_html_text(html: str, max_chars: int = 500) -> tuple[str, str]:
    """Extract title and readable text from a small HTML document."""

    parser = _TextExtractor()
    parser.feed(html)
    text = " ".join(" ".join(parser.text_parts).split())
    return parser.title.strip(), text[:max_chars]


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self.text_parts: list[str] = []
        self._in_title = False
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            self._in_title = True
        if tag in {"script", "style", "noscript"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag in {"script", "style", "noscript"} and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        cleaned = re.sub(r"\s+", " ", data).strip()
        if not cleaned:
            return
        if self._in_title:
            self.title += f" {cleaned}" if self.title else cleaned
        elif not self._skip_depth:
            self.text_parts.append(cleaned)
