"""Solver node."""

from __future__ import annotations

from gaia_graph.state import AgentState


def solver(state: AgentState) -> dict[str, str | list[str]]:
    """Produce a deterministic draft answer from the plan."""

    draft_answer = f"Draft answer for: {state['question']}"
    return {
        "draft_answer": draft_answer,
        "logs": state["logs"] + ["solver: produced a mock draft answer"],
    }
