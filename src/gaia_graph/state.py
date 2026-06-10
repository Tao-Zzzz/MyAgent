"""State schema for the Gaia Graph agent."""

from __future__ import annotations

from typing import TypedDict


class AgentState(TypedDict):
    """Shared state passed between LangGraph nodes."""

    question: str
    plan: str
    draft_answer: str
    final_answer: str
    logs: list[str]


def initial_state(question: str) -> AgentState:
    normalized_question = question.strip()
    if not normalized_question:
        raise ValueError("question must not be empty")

    return {
        "question": normalized_question,
        "plan": "",
        "draft_answer": "",
        "final_answer": "",
        "logs": [],
    }
