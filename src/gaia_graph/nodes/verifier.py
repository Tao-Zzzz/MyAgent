"""Verifier node."""

from __future__ import annotations

from typing import Any

from gaia_graph.state import AgentState


def verifier(state: AgentState) -> dict[str, bool | int | dict[str, Any] | list[str]]:
    """Run lightweight checks over the draft answer and tool results."""

    next_iteration = state["iteration"] + 1
    evidence_tools = {"web_search", "web_fetch"}
    file_tools = {"read_text_file", "read_csv_file", "summarize_table", "pdf_extract_text"}
    errors = [result for result in state["tool_results"] if not result.success]
    successful_outputs = [
        result.output
        for result in state["tool_results"]
        if result.success and result.name not in evidence_tools | file_tools
    ]
    missing_tool_usage = bool(successful_outputs) and not any(
        output and output in state["draft_answer"] for output in successful_outputs
    )
    needs_evidence = any(call.name in evidence_tools for call in state["tool_calls"])
    missing_evidence = needs_evidence and not state["evidence"]
    invalid_evidence_source = any(not item.reference for item in state["evidence"])
    missing_evidence_usage = bool(state["evidence"]) and not any(
        item.snippet and item.snippet in state["draft_answer"] for item in state["evidence"]
    )
    needs_file_parsing = any(
        call.name in {"read_text_file", "read_csv_file", "pdf_extract_text"} for call in state["tool_calls"]
    )
    missing_parsed_files = needs_file_parsing and not state["parsed_files"]
    missing_file_usage = bool(state["parsed_files"]) and not any(
        item.summary and item.summary in state["draft_answer"] for item in state["parsed_files"]
    )

    passed = (
        bool(state["draft_answer"])
        and not errors
        and not missing_tool_usage
        and not missing_evidence
        and not invalid_evidence_source
        and not missing_evidence_usage
        and not missing_parsed_files
        and not missing_file_usage
    )
    reasons: list[str] = []
    if not state["draft_answer"]:
        reasons.append("missing draft answer")
    if errors:
        reasons.extend(f"{result.name}: {result.error}" for result in errors)
    if missing_tool_usage:
        reasons.append("draft answer did not include tool result")
    if missing_evidence:
        reasons.append("missing evidence")
    if invalid_evidence_source:
        reasons.append("evidence is missing url or source_id")
    if missing_evidence_usage:
        reasons.append("draft answer did not include evidence snippet")
    if missing_parsed_files:
        reasons.append("missing parsed files")
    if missing_file_usage:
        reasons.append("draft answer did not include parsed file summary")
    if not passed and next_iteration >= state["max_iterations"]:
        reasons.append("maximum iterations reached")
    elif not passed and _has_unrecoverable_live_search_error(state):
        next_iteration = state["max_iterations"]
        reasons.append("live search failed; not retrying network request")

    return {
        "verification": {"passed": passed, "reasons": reasons},
        "verifier_passed": passed,
        "failure_reasons": reasons,
        "iteration": next_iteration,
        "logs": state["logs"] + [f"verifier: {'passed' if passed else 'failed'}"],
    }


def _has_unrecoverable_live_search_error(state: AgentState) -> bool:
    return any(call.name == "web_search" and call.args.get("real_search") for call in state["tool_calls"]) and any(
        result.name == "web_search" and not result.success for result in state["tool_results"]
    )
