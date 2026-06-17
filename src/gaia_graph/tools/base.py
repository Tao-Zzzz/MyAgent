"""Shared tool data structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    """A structured request to execute one tool."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    """A structured result returned by one tool."""

    name: str
    success: bool
    output: str
    error: str | None = None
    data: Any | None = None
