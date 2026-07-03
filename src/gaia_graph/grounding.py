"""Grounding records that connect answer claims to source chunks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GroundingClaim:
    """A claim that must be supported by a cited local document chunk."""

    claim: str
    source_ref: str
    source_path: str
    source_text: str
    score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "claim": self.claim,
            "source_ref": self.source_ref,
            "source_path": self.source_path,
            "source_text": self.source_text,
            "score": self.score,
        }
