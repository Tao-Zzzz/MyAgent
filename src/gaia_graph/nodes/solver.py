"""Solver node."""

from __future__ import annotations

from gaia_graph.state import AgentState


def solver(state: AgentState) -> dict[str, str | list[str]]:
    """Produce a draft answer from the plan."""

    draft_answer = state["model_client"].solve(state["question"], state["plan"])
    return {
        "draft_answer": draft_answer,
        "logs": state["logs"] + ["solver: produced a model-backed draft answer"],
    }
