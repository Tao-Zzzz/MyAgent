"""Structured tool selection helpers for model-driven routing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from gaia_graph.tools import ToolCall


@dataclass(frozen=True)
class ToolSpec:
    """A whitelist entry for one tool the model may request."""

    name: str
    description: str
    args_schema: dict[str, str]


TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="calculator",
        description="Evaluate a plain arithmetic expression.",
        args_schema={"expression": "string arithmetic expression such as '2 + 3 * 4'"},
    ),
    ToolSpec(
        name="date_tool",
        description="Work with ISO dates or years.",
        args_schema={
            "action": "one of: weekday, date_difference, year_difference",
            "start": "start ISO date or year when needed",
            "end": "end ISO date or year when needed",
            "value": "single ISO date when action=weekday",
        },
    ),
    ToolSpec(
        name="text_search",
        description="Search for a keyword inside a provided text snippet.",
        args_schema={
            "keyword": "string to find",
            "text": "text to search inside",
        },
    ),
    ToolSpec(
        name="python_eval",
        description="Evaluate a restricted Python expression for deterministic local computation.",
        args_schema={"expression": "single Python expression"},
    ),
    ToolSpec(
        name="web_search",
        description="Search the web and return evidence snippets.",
        args_schema={
            "query": "search query string",
            "real_search": "boolean; true uses live DuckDuckGo HTML search",
        },
    ),
    ToolSpec(
        name="web_fetch",
        description="Fetch one URL and extract readable text.",
        args_schema={"url": "http or https URL"},
    ),
)

_TOOL_NAMES = {spec.name for spec in TOOL_SPECS}


def tool_specs_prompt() -> str:
    """Render the whitelisted tool schema for the model prompt."""

    lines = []
    for spec in TOOL_SPECS:
        lines.append(f"- {spec.name}: {spec.description}")
        for key, value in spec.args_schema.items():
            lines.append(f"  - {key}: {value}")
    return "\n".join(lines)


def parse_tool_selection(payload: str, *, use_real_search: bool) -> list[ToolCall]:
    """Parse model JSON into validated tool calls."""

    data = _coerce_json(payload)
    if not isinstance(data, dict):
        return []
    items = data.get("tool_calls", [])
    if not isinstance(items, list):
        return []

    calls: list[ToolCall] = []
    for item in items[:4]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        if name not in _TOOL_NAMES:
            continue
        raw_args = item.get("args", {})
        args = raw_args if isinstance(raw_args, dict) else {}
        validated = _sanitize_args(name, args, use_real_search=use_real_search)
        if validated is None:
            continue
        calls.append(ToolCall(name=name, args=validated))
    return calls


def _coerce_json(payload: str) -> Any:
    text = payload.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            return {}
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return {}


def _sanitize_args(name: str, args: dict[str, Any], *, use_real_search: bool) -> dict[str, Any] | None:
    if name == "calculator":
        expression = str(args.get("expression", "")).strip()
        return {"expression": expression} if expression else None

    if name == "python_eval":
        expression = str(args.get("expression", "")).strip()
        return {"expression": expression} if expression else None

    if name == "text_search":
        keyword = str(args.get("keyword", "")).strip()
        text = str(args.get("text", "")).strip()
        return {"keyword": keyword, "text": text} if keyword and text else None

    if name == "date_tool":
        action = str(args.get("action", "")).strip()
        if action not in {"weekday", "date_difference", "year_difference"}:
            return None
        sanitized: dict[str, Any] = {"action": action}
        for key in ("start", "end", "value"):
            if key in args and str(args[key]).strip():
                sanitized[key] = str(args[key]).strip()
        return sanitized

    if name == "web_search":
        query = str(args.get("query", "")).strip()
        if not query:
            return None
        return {"query": query, "real_search": use_real_search}

    if name == "web_fetch":
        url = str(args.get("url", "")).strip()
        if not url.startswith(("http://", "https://")):
            return None
        return {"url": url}

    return None
