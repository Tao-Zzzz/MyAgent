"""Verifier node."""

from __future__ import annotations

from typing import Any

from gaia_graph.state import AgentState


def verifier(state: AgentState) -> dict[str, dict[str, Any] | list[str]]:
    """Run lightweight checks over the draft answer and tool results."""

    errors = [result for result in state["tool_results"] if not result.success]
    successful_outputs = [result.output for result in state["tool_results"] if result.success]
    missing_tool_usage = bool(successful_outputs) and not any(
        output and output in state["draft_answer"] for output in successful_outputs
    )

    passed = bool(state["draft_answer"]) and not errors and not missing_tool_usage
    reasons: list[str] = []
    if not state["draft_answer"]:
        reasons.append("missing draft answer")
    if errors:
        reasons.extend(f"{result.name}: {result.error}" for result in errors)
    if missing_tool_usage:
        reasons.append("draft answer did not include tool result")

    return {
        "verification": {"passed": passed, "reasons": reasons},
        "logs": state["logs"] + [f"verifier: {'passed' if passed else 'failed'}"],
    }
