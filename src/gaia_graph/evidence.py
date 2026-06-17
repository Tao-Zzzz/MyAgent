"""Evidence records collected by the agent."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Evidence:
    """A source-backed snippet that can support an answer."""

    source_type: str
    title: str
    snippet: str
    retrieved_at: str
    url: str | None = None
    source_id: str | None = None

    @property
    def reference(self) -> str:
        return self.url or self.source_id or ""
