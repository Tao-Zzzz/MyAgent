"""Formatter node."""

from __future__ import annotations

from gaia_graph.answer import Answer, build_answer, render_answer
from gaia_graph.state import AgentState


def formatter(state: AgentState) -> dict[str, Answer | str | list[str]]:
    """Format the draft answer into a structured Answer object."""

    answer = build_answer(
        question=state["question"],
        draft_answer=state["draft_answer"],
        verifier_passed=state["verifier_passed"],
        failure_reasons=state["failure_reasons"],
        tool_calls=state["tool_calls"],
        tool_results=state["tool_results"],
        evidence=state["evidence"],
        diagnostics=state["verification_diagnostics"],
    )
    return {
        "answer": answer,
        "final_answer": render_answer(answer, state["output_mode"]),
        "logs": state["logs"] + ["formatter: wrote final_answer"],
    }
