"""Researcher node that turns web tool outputs into evidence records."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from gaia_graph.attachments import ParsedFile
from gaia_graph.evidence import Evidence
from gaia_graph.state import AgentState


def researcher(state: AgentState) -> dict[str, list[Evidence] | list[ParsedFile] | list[str]]:
    """Collect evidence from successful web tool results."""

    evidence = list(state["evidence"])
    parsed_files = list(state["parsed_files"])
    for result in state["tool_results"]:
        if not result.success:
            continue
        payload = result.data
        if result.name == "web_search" and isinstance(payload, list):
            evidence.extend(_evidence_from_search_result(item) for item in payload)
        elif result.name == "web_fetch" and isinstance(payload, dict):
            evidence.append(_evidence_from_fetch_result(payload))
        elif result.name in {"read_text_file", "read_csv_file", "pdf_extract_text"} and isinstance(payload, dict):
            parsed_files.append(_parsed_file_from_tool_result(payload))

    return {
        "evidence": evidence,
        "parsed_files": parsed_files,
        "logs": state["logs"] + [f"researcher: collected {len(evidence)} evidence item(s)"],
    }


def _evidence_from_search_result(item: dict[str, Any]) -> Evidence:
    return Evidence(
        source_type="web_search",
        title=str(item.get("title", "")),
        snippet=str(item.get("snippet", "")),
        url=_optional_string(item.get("url")),
        source_id=_optional_string(item.get("source_id")),
        retrieved_at=_now_iso(),
    )


def _evidence_from_fetch_result(item: dict[str, Any]) -> Evidence:
    return Evidence(
        source_type="web_fetch",
        title=str(item.get("title", "")),
        snippet=str(item.get("snippet", "")),
        url=str(item.get("url", "")),
        retrieved_at=_now_iso(),
    )


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _parsed_file_from_tool_result(item: dict[str, Any]) -> ParsedFile:
    return ParsedFile(
        path=str(item.get("path", "")),
        file_type=str(item.get("file_type", "")),
        summary=str(item.get("summary", "")),
        content=str(item.get("content", "")),
        rows=_optional_int(item.get("rows")),
        columns=_optional_int(item.get("columns")),
    )


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)
