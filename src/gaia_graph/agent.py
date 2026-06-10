"""Public agent surface."""

from __future__ import annotations

from dataclasses import dataclass

from gaia_graph.graph import run_graph


@dataclass(frozen=True)
class AgentResponse:
    """Response returned by the graph-backed agent."""

    question: str
    answer: str
    plan: str
    draft_answer: str
    logs: list[str]


def answer_question(question: str) -> AgentResponse:
    """Run the LangGraph workflow and return the final answer."""

    state = run_graph(question)
    return AgentResponse(
        question=state["question"],
        answer=state["final_answer"],
        plan=state["plan"],
        draft_answer=state["draft_answer"],
        logs=state["logs"],
    )
