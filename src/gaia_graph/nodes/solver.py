"""Solver node."""

from __future__ import annotations

from gaia_graph.state import AgentState


def solver(state: AgentState) -> dict[str, str | list[str]]:
    """Produce a draft answer from the plan."""

    if state["evidence"]:
        evidence_summary = "; ".join(
            f"{item.title}: {item.snippet}" for item in state["evidence"][:3]
        )
        draft_answer = f"Answer based on evidence: {evidence_summary}"
        return {
            "draft_answer": draft_answer,
            "logs": state["logs"] + ["solver: produced an evidence-backed draft answer"],
        }

    if state["parsed_files"]:
        file_summary = "; ".join(
            f"{item.file_type} {item.summary}" for item in state["parsed_files"][:3]
        )
        draft_answer = f"Answer based on parsed files: {file_summary}"
        return {
            "draft_answer": draft_answer,
            "logs": state["logs"] + ["solver: produced a file-backed draft answer"],
        }

    successful_results = [
        result
        for result in state["tool_results"]
        if result.success and result.name not in {"web_search", "web_fetch"}
    ]
    if successful_results:
        joined_outputs = "; ".join(f"{result.name}={result.output}" for result in successful_results)
        draft_answer = f"Answer based on tool results: {joined_outputs}"
    else:
        draft_answer = state["model_client"].solve(state["question"], state["plan"])
    return {
        "draft_answer": draft_answer,
        "logs": state["logs"] + ["solver: produced a model-backed draft answer"],
    }
