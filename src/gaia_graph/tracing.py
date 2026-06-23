"""Structured execution tracing."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TraceEvent:
    """One structured event emitted during an agent run."""

    node: str
    event_type: str
    message: str
    timestamp: str
    data: dict[str, Any]


def make_trace_event(
    node: str,
    event_type: str,
    message: str,
    data: dict[str, Any] | None = None,
) -> TraceEvent:
    return TraceEvent(
        node=node,
        event_type=event_type,
        message=message,
        timestamp=datetime.now(UTC).isoformat(),
        data=data or {},
    )


def trace_to_json(trace: list[TraceEvent]) -> str:
    return json.dumps([asdict(event) for event in trace], indent=2)


def write_trace_file(path: str | Path, trace: list[TraceEvent]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(trace_to_json(trace), encoding="utf-8")
