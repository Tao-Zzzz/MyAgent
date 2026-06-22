"""Attachment records passed to the agent."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Attachment:
    """A user-provided file path available to file tools."""

    path: str


@dataclass(frozen=True)
class ParsedFile:
    """Structured summary returned by file parsing tools."""

    path: str
    file_type: str
    summary: str
    content: str = ""
    rows: int | None = None
    columns: int | None = None
