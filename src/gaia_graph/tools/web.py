"""Web search and fetch tools.

The search tool is deterministic by default so tests do not need network access.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
from urllib.parse import parse_qs, quote_plus, unquote, urlparse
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


def duckduckgo_html_search(query: str, *, max_results: int = 3, timeout: float = 5.0) -> list[WebSearchResult]:
    """Search DuckDuckGo's HTML endpoint without adding a search SDK dependency."""

    normalized_query = " ".join(query.split())
    if not normalized_query:
        raise ValueError("query is required")

    request = Request(
        f"https://duckduckgo.com/html/?q={quote_plus(normalized_query)}",
        headers={"User-Agent": "gaia-graph/0.1"},
    )
    with urlopen(request, timeout=timeout) as response:
        html = response.read().decode("utf-8", errors="replace")
    return parse_duckduckgo_html(html, max_results=max_results)


def parse_duckduckgo_html(html: str, *, max_results: int = 3) -> list[WebSearchResult]:
    """Parse result links and snippets from DuckDuckGo HTML search output."""

    parser = _DuckDuckGoResultParser()
    parser.feed(html)
    results: list[WebSearchResult] = []
    for item in parser.results:
        title = " ".join(item["title"].split())
        snippet = " ".join(item["snippet"].split())
        url = _normalize_duckduckgo_url(item["url"])
        if title and (snippet or url):
            results.append(WebSearchResult(title=title, snippet=snippet or title, url=url))
        if len(results) >= max_results:
            break
    return results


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
    parts = parser.main_text_parts or parser.text_parts
    text = " ".join(" ".join(parts).split())
    if not text and parser.meta_description:
        text = parser.meta_description
    return parser.title.strip(), text[:max_chars]


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self.text_parts: list[str] = []
        self.main_text_parts: list[str] = []
        self.meta_description = ""
        self._in_title = False
        self._skip_depth = 0
        self._main_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = {name.lower(): value or "" for name, value in attrs}
        if tag == "meta" and attrs_dict.get("name", "").lower() == "description":
            self.meta_description = attrs_dict.get("content", "").strip()
        if tag == "title":
            self._in_title = True
        if tag in {"article", "main"}:
            self._main_depth += 1
        if tag in {"script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag in {"article", "main"} and self._main_depth:
            self._main_depth -= 1
        if tag in {"script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg"} and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        cleaned = re.sub(r"\s+", " ", unescape(data)).strip()
        if not cleaned:
            return
        if self._in_title:
            self.title += f" {cleaned}" if self.title else cleaned
        elif not self._skip_depth:
            if self._main_depth:
                self.main_text_parts.append(cleaned)
            else:
                self.text_parts.append(cleaned)


class _DuckDuckGoResultParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._current: dict[str, str] | None = None
        self._capture: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = {name.lower(): value or "" for name, value in attrs}
        class_name = attrs_dict.get("class", "")
        if tag == "a" and "result__a" in class_name:
            self._current = {"title": "", "snippet": "", "url": attrs_dict.get("href", "")}
            self._capture = "title"
        elif self._current is not None and "result__snippet" in class_name:
            self._capture = "snippet"

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._capture == "title":
            self._capture = None
        elif tag in {"a", "div"} and self._current and self._current["title"] and self._current["snippet"]:
            self.results.append(self._current)
            self._current = None
            self._capture = None

    def handle_data(self, data: str) -> None:
        if self._current is None or self._capture is None:
            return
        cleaned = re.sub(r"\s+", " ", unescape(data)).strip()
        if cleaned:
            self._current[self._capture] = f"{self._current[self._capture]} {cleaned}".strip()


def _normalize_duckduckgo_url(url: str) -> str | None:
    if not url:
        return None
    parsed = urlparse(unescape(url))
    if (parsed.netloc.endswith("duckduckgo.com") or not parsed.netloc) and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        return unquote(target) or None
    return unescape(url)
