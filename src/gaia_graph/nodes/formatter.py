"""Formatter node."""

from __future__ import annotations

from gaia_graph.state import AgentState


def formatter(state: AgentState) -> dict[str, str | list[str]]:
    """Format the draft answer into the final answer field."""

    final_answer = state["draft_answer"] or f"No answer could be produced for: {state['question']}"
    return {
        "final_answer": final_answer,
        "logs": state["logs"] + ["formatter: wrote final_answer"],
    }
