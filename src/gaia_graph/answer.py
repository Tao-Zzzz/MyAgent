"""Structured answer formatting for exact-match style tasks."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime

from gaia_graph.evidence import Evidence
from gaia_graph.tools import ToolCall, ToolResult


@dataclass(frozen=True)
class Answer:
    """Final answer object produced by the formatter node."""

    value: str
    confidence: float
    unit: str | None
    explanation: str
    evidence_ids: list[str]
    failure_reasons: list[str]
    diagnostics: list[dict[str, str]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def empty_answer() -> Answer:
    """Return an empty answer placeholder for initial graph state."""

    return Answer(
        value="",
        confidence=0.0,
        unit=None,
        explanation="",
        evidence_ids=[],
        failure_reasons=[],
        diagnostics=[],
    )


def build_answer(
    *,
    question: str,
    draft_answer: str,
    verifier_passed: bool,
    failure_reasons: list[str],
    tool_calls: list[ToolCall],
    tool_results: list[ToolResult],
    evidence: list[Evidence],
    diagnostics: list[dict[str, str]] | None = None,
) -> Answer:
    """Build a structured exact-match answer from graph state."""

    raw_value = _extract_value(question, draft_answer, tool_results, evidence)
    value = normalize_answer_value(raw_value)
    explanation = draft_answer or f"No answer could be produced for: {question}"
    return Answer(
        value=value,
        confidence=0.9 if verifier_passed else 0.2,
        unit=_infer_unit(tool_calls),
        explanation=explanation,
        evidence_ids=_evidence_ids(evidence),
        failure_reasons=list(failure_reasons),
        diagnostics=list(diagnostics or []),
    )


def render_answer(answer: Answer, mode: str = "concise") -> str:
    """Render an Answer for CLI or response output."""

    if mode == "concise":
        return answer.value
    if mode == "json":
        return json.dumps(answer.to_dict(), indent=2, sort_keys=True)
    if mode != "full":
        raise ValueError(f"unsupported output mode: {mode}")

    lines = [
        f"Answer: {answer.value}",
        f"Confidence: {answer.confidence:.2f}",
    ]
    if answer.unit:
        lines.append(f"Unit: {answer.unit}")
    if answer.explanation:
        lines.append(f"Explanation: {answer.explanation}")
    if answer.evidence_ids:
        lines.append(f"Evidence IDs: {', '.join(answer.evidence_ids)}")
    if answer.failure_reasons:
        lines.append(f"Failure reasons: {'; '.join(answer.failure_reasons)}")
    if answer.diagnostics:
        lines.append("Diagnostics:")
        for item in answer.diagnostics:
            code = item.get("code", "unknown")
            action = item.get("suggested_action", "")
            lines.append(f"- {code}: {item.get('message', '')}")
            if action:
                lines.append(f"  Suggested action: {action}")
    return "\n".join(lines)


def normalize_answer_value(value: str) -> str:
    """Normalize the final answer value before exact-match scoring."""

    normalized = re.sub(r"\s+", " ", value.strip())
    normalized = _normalize_whole_date(normalized)
    normalized = _normalize_thousands_numbers(normalized)
    normalized = _normalize_integer_decimals(normalized)
    return normalized


def normalize_for_exact_match(value: str) -> str:
    """Normalize strings for case-insensitive exact-match comparison."""

    return normalize_answer_value(value).lower()


def _extract_value(
    question: str,
    draft_answer: str,
    tool_results: list[ToolResult],
    evidence: list[Evidence],
) -> str:
    successful_results = [
        result
        for result in tool_results
        if result.success
        and result.name not in {"web_search", "web_fetch", "read_text_file", "read_csv_file", "pdf_extract_text"}
    ]
    if successful_results:
        return "; ".join(result.output for result in successful_results)

    parsed_file_summaries = [
        str(result.data.get("summary", result.output))
        for result in tool_results
        if result.success
        and result.name in {"read_text_file", "read_csv_file", "pdf_extract_text"}
        and isinstance(result.data, dict)
    ]
    if parsed_file_summaries:
        file_answer = _extract_file_answer_from_draft(draft_answer)
        if file_answer:
            return file_answer
        return "; ".join(parsed_file_summaries)

    if evidence:
        return "; ".join(item.snippet for item in evidence[:3])

    return draft_answer or f"No answer could be produced for: {question}"


def _infer_unit(tool_calls: list[ToolCall]) -> str | None:
    for call in tool_calls:
        if call.name != "date_tool":
            continue
        action = call.args.get("action")
        if action == "date_difference":
            return "days"
        if action == "year_difference":
            return "years"
    return None


def _extract_file_answer_from_draft(draft_answer: str) -> str | None:
    match = re.search(
        r"^Answer based on parsed files:\s*(?P<answer>.+?)(?:\s+\[Source:|\.\s+Rationale:|\.\s+Source:)",
        draft_answer,
        flags=re.DOTALL,
    )
    if not match:
        return None
    answer = match.group("answer").strip()
    return answer or None


def _evidence_ids(evidence: list[Evidence]) -> list[str]:
    return [
        item.source_id or item.url or f"evidence-{index}"
        for index, item in enumerate(evidence, start=1)
    ]


def _normalize_whole_date(value: str) -> str:
    for date_format in ("%Y/%m/%d", "%m/%d/%Y", "%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(value, date_format).date().isoformat()
        except ValueError:
            continue
    return value


def _normalize_thousands_numbers(value: str) -> str:
    pattern = re.compile(r"(?<!\w)([+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?)(?!\w)")
    return pattern.sub(lambda match: match.group(1).replace(",", ""), value)


def _normalize_integer_decimals(value: str) -> str:
    pattern = re.compile(r"(?<![\w.])([+-]?\d+)\.0+\b")
    return pattern.sub(lambda match: match.group(1), value)
