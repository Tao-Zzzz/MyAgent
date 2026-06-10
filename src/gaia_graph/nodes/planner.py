"""Planner node."""

from __future__ import annotations

from gaia_graph.state import AgentState


def planner(state: AgentState) -> dict[str, str | list[str]]:
    """Create a small deterministic plan for the question."""

    plan = f"Understand the question, solve it directly, and format the answer: {state['question']}"
    return {
        "plan": plan,
        "logs": state["logs"] + ["planner: created a direct solving plan"],
    }
