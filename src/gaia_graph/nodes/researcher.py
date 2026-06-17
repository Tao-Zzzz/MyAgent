"""Researcher node that turns web tool outputs into evidence records."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from gaia_graph.evidence import Evidence
from gaia_graph.state import AgentState


def researcher(state: AgentState) -> dict[str, list[Evidence] | list[str]]:
    """Collect evidence from successful web tool results."""

    evidence = list(state["evidence"])
    for result in state["tool_results"]:
        if not result.success or result.name not in {"web_search", "web_fetch"}:
            continue
        payload = result.data
        if result.name == "web_search" and isinstance(payload, list):
            evidence.extend(_evidence_from_search_result(item) for item in payload)
        elif result.name == "web_fetch" and isinstance(payload, dict):
            evidence.append(_evidence_from_fetch_result(payload))

    return {
        "evidence": evidence,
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
