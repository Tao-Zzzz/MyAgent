"""Verifier node."""

from __future__ import annotations

from typing import Any

from gaia_graph.state import AgentState


def verifier(state: AgentState) -> dict[str, bool | int | dict[str, Any] | list[Any]]:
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
    if state["retrieval_warning"] == "insufficient_grounding":
        missing_file_usage = False
    grounding_reasons = _grounding_failure_reasons(state)
    unresolved_retry_failure = _has_unresolved_retry_failure(state, errors)

    passed = (
        bool(state["draft_answer"])
        and not errors
        and not missing_tool_usage
        and not missing_evidence
        and not invalid_evidence_source
        and not missing_evidence_usage
        and not missing_parsed_files
        and not missing_file_usage
        and not grounding_reasons
        and not unresolved_retry_failure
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
    reasons.extend(grounding_reasons)
    if unresolved_retry_failure:
        reasons.append("retry did not recover from previous tool failure")
    if not passed and next_iteration >= state["max_iterations"]:
        reasons.append("maximum iterations reached")
    elif not passed and _has_unrecoverable_live_search_error(state):
        next_iteration = state["max_iterations"]
        reasons.append("live search failed; not retrying network request")

    diagnostics = _build_diagnostics(
        draft_answer=state["draft_answer"],
        errors=errors,
        missing_tool_usage=missing_tool_usage,
        missing_evidence=missing_evidence,
        invalid_evidence_source=invalid_evidence_source,
        missing_evidence_usage=missing_evidence_usage,
        missing_parsed_files=missing_parsed_files,
        missing_file_usage=missing_file_usage,
        grounding_reasons=grounding_reasons,
        unresolved_retry_failure=unresolved_retry_failure,
        max_iterations_reached="maximum iterations reached" in reasons,
        unrecoverable_live_search=not passed and _has_unrecoverable_live_search_error(state),
        retrieval_warning=state["retrieval_warning"],
    )
    if passed:
        diagnostics = []

    return {
        "verification": _verification_payload(
            passed,
            reasons,
            state["retrieval_warning"],
            diagnostics,
        ),
        "verifier_passed": passed,
        "failure_reasons": reasons,
        "verification_diagnostics": diagnostics,
        "iteration": next_iteration,
        "logs": state["logs"] + [f"verifier: {'passed' if passed else 'failed'}"],
    }


def _verification_payload(
    passed: bool,
    reasons: list[str],
    retrieval_warning: str,
    diagnostics: list[dict[str, str]],
) -> dict[str, Any]:
    payload: dict[str, Any] = {"passed": passed, "reasons": reasons}
    if retrieval_warning:
        payload["warnings"] = [retrieval_warning]
    if not passed and diagnostics:
        payload["diagnostics"] = diagnostics
    return payload


def _build_diagnostics(
    *,
    draft_answer: str,
    errors: list[Any],
    missing_tool_usage: bool,
    missing_evidence: bool,
    invalid_evidence_source: bool,
    missing_evidence_usage: bool,
    missing_parsed_files: bool,
    missing_file_usage: bool,
    grounding_reasons: list[str],
    unresolved_retry_failure: bool,
    max_iterations_reached: bool,
    unrecoverable_live_search: bool,
    retrieval_warning: str,
) -> list[dict[str, str]]:
    diagnostics: list[dict[str, str]] = []
    if not draft_answer:
        diagnostics.append(
            _diagnostic(
                code="missing_draft_answer",
                category="answer_generation",
                severity="high",
                message="The solver did not produce a draft answer.",
                suggested_action="Inspect planner and solver inputs before retrying.",
            )
        )
    for result in errors:
        diagnostics.append(
            _diagnostic(
                code="tool_error",
                category="tool_execution",
                severity="high",
                message=f"{result.name} failed: {result.error}",
                suggested_action="Review tool arguments and decide whether the router should choose a fallback tool.",
            )
        )
    if missing_tool_usage:
        diagnostics.append(
            _diagnostic(
                code="missing_tool_usage",
                category="tool_usage",
                severity="medium",
                message="The draft answer did not include the successful non-evidence tool result.",
                suggested_action="Revise the solver so the answer cites or incorporates the computed tool output.",
            )
        )
    if missing_evidence:
        diagnostics.append(
            _diagnostic(
                code="missing_evidence",
                category="evidence",
                severity="high",
                message="The workflow requested web evidence but collected none.",
                suggested_action="Re-run retrieval or switch to a different source strategy before answering.",
            )
        )
    if invalid_evidence_source:
        diagnostics.append(
            _diagnostic(
                code="invalid_evidence_source",
                category="evidence",
                severity="high",
                message="Collected evidence is missing a URL or source identifier.",
                suggested_action="Normalize evidence records before they reach the verifier.",
            )
        )
    if missing_evidence_usage:
        diagnostics.append(
            _diagnostic(
                code="missing_evidence_usage",
                category="evidence",
                severity="medium",
                message="The draft answer did not quote or use the collected evidence snippet.",
                suggested_action="Update the solver to bind the final claim to one of the evidence snippets.",
            )
        )
    if missing_parsed_files:
        diagnostics.append(
            _diagnostic(
                code="missing_parsed_files",
                category="file_parsing",
                severity="high",
                message="A file-reading tool was selected but no parsed file record was produced.",
                suggested_action="Inspect file parsing failures and ensure researcher converts tool output into ParsedFile records.",
            )
        )
    if missing_file_usage:
        diagnostics.append(
            _diagnostic(
                code="missing_file_usage",
                category="file_grounding",
                severity="medium",
                message="The draft answer ignored the parsed-file summary.",
                suggested_action="Revise the solver so the answer cites the parsed file or derived result explicitly.",
            )
        )
    for reason in grounding_reasons:
        diagnostics.append(
            _diagnostic(
                code="grounding_failure",
                category="grounding",
                severity="high",
                message=reason,
                suggested_action="Use retrieved chunk references and keep each claim text traceable to its source text.",
            )
        )
    if unresolved_retry_failure:
        diagnostics.append(
            _diagnostic(
                code="unresolved_retry_failure",
                category="retry",
                severity="medium",
                message="A previous tool failure was not meaningfully recovered before the next answer attempt.",
                suggested_action="Change the next tool plan instead of only reformatting the answer.",
            )
        )
    if retrieval_warning:
        diagnostics.append(
            _diagnostic(
                code="retrieval_warning",
                category="retrieval",
                severity="medium",
                message=f"Retriever warning: {retrieval_warning}.",
                suggested_action="Broaden or improve retrieval before trusting the answer.",
            )
        )
    if unrecoverable_live_search:
        diagnostics.append(
            _diagnostic(
                code="live_search_unrecoverable",
                category="network",
                severity="medium",
                message="Live search failed and the workflow intentionally avoided repeating the same network request.",
                suggested_action="Retry later, switch back to mock search, or introduce a different search backend.",
            )
        )
    if max_iterations_reached:
        diagnostics.append(
            _diagnostic(
                code="max_iterations_reached",
                category="control_flow",
                severity="medium",
                message="The graph reached the configured verifier retry limit.",
                suggested_action="Raise max_iterations only after addressing the underlying failure mode.",
            )
        )
    return diagnostics


def _diagnostic(
    *,
    code: str,
    category: str,
    severity: str,
    message: str,
    suggested_action: str,
) -> dict[str, str]:
    return {
        "code": code,
        "category": category,
        "severity": severity,
        "message": message,
        "suggested_action": suggested_action,
    }


def _has_unrecoverable_live_search_error(state: AgentState) -> bool:
    return any(call.name == "web_search" and call.args.get("real_search") for call in state["tool_calls"]) and any(
        result.name == "web_search" and not result.success for result in state["tool_results"]
    )


def _grounding_failure_reasons(state: AgentState) -> list[str]:
    if not state["grounding"]:
        return []

    parsed_paths = {item.path for item in state["parsed_files"]}
    reasons: list[str] = []
    for claim in state["grounding"]:
        if not claim.source_ref:
            reasons.append("grounding claim is missing source ref")
        if claim.source_path not in parsed_paths:
            reasons.append(f"grounding source was not parsed: {claim.source_path}")
        if claim.source_ref and claim.source_ref not in state["draft_answer"]:
            reasons.append(f"draft answer did not cite grounding source: {claim.source_ref}")
        if not claim.claim.strip():
            reasons.append("grounding claim is empty")
        elif not _claim_supported_by_source(claim.claim, claim.source_text):
            reasons.append(f"grounding claim is not supported by source text: {claim.source_ref}")
        if claim.claim and claim.claim not in state["draft_answer"]:
            reasons.append(f"draft answer did not include grounded claim: {claim.source_ref}")
    return reasons


def _claim_supported_by_source(claim: str, source_text: str) -> bool:
    if not claim.strip() or not source_text.strip():
        return False
    if claim in source_text:
        return True
    normalized_claim = _strip_answer_prefix(claim)
    if normalized_claim in source_text:
        return True
    claim_terms = _meaningful_terms(claim)
    if not claim_terms:
        return False
    source = source_text.lower()
    matched = sum(1 for term in claim_terms if term in source_text or term in source)
    return matched / len(claim_terms) >= 0.6


def _strip_answer_prefix(claim: str) -> str:
    return claim.split("；", 1)[1].strip() if "；" in claim else claim


def _meaningful_terms(value: str) -> list[str]:
    import re

    terms = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]{2,}", value.lower())
    return [term for term in terms if len(term) >= 2]


def _has_unresolved_retry_failure(state: AgentState, current_errors: list[Any]) -> bool:
    if state["iteration"] <= 0:
        return False
    if current_errors:
        return False
    if any(result.success and result.output and result.output in state["draft_answer"] for result in state["tool_results"]):
        return False
    for entry in state["tool_history"]:
        results = entry.get("results")
        if isinstance(results, list) and any(isinstance(result, dict) and result.get("success") is False for result in results):
            return True
    return False
