"""Local tool registry."""

from gaia_graph.tools.base import ToolCall, ToolResult
from gaia_graph.tools.files import pdf_extract_text, read_csv_file, read_text_file, summarize_table
from gaia_graph.tools.local import execute_tool, python_eval
from gaia_graph.tools.web import (
    WebFetchResult,
    WebSearchResult,
    duckduckgo_html_search,
    mock_web_search,
    parse_duckduckgo_html,
    web_fetch,
)

__all__ = [
    "ToolCall",
    "ToolResult",
    "WebFetchResult",
    "WebSearchResult",
    "execute_tool",
    "mock_web_search",
    "pdf_extract_text",
    "python_eval",
    "read_csv_file",
    "read_text_file",
    "summarize_table",
    "web_fetch",
]
