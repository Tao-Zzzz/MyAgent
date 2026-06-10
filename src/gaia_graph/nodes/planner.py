"""Planner node."""

from __future__ import annotations

from gaia_graph.state import AgentState


def planner(state: AgentState) -> dict[str, str | list[str]]:
    """Create a plan for the question."""

    plan = state["model_client"].plan(state["question"])
    return {
        "plan": plan,
        "logs": state["logs"] + ["planner: created a model-backed plan"],
    }
