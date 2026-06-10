"""Minimal agent surface for the initial project skeleton."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentResponse:
    """Placeholder response returned by the stage 0 agent."""

    question: str
    answer: str


def answer_question(question: str) -> AgentResponse:
    """Return a deterministic placeholder answer for a question."""

    normalized_question = question.strip()
    if not normalized_question:
        raise ValueError("question must not be empty")

    return AgentResponse(
        question=normalized_question,
        answer=f"Placeholder answer for: {normalized_question}",
    )
