"""Solver node."""

from __future__ import annotations

import csv
import re
from io import StringIO

from gaia_graph.attachments import ParsedFile
from gaia_graph.retrieval import RetrievalHit, retrieve_chunks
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
        answer = _answer_from_parsed_files(state["question"], state["parsed_files"])
        source_summary = "; ".join(item.summary for item in state["parsed_files"][:3])
        draft_answer = f"Answer based on parsed files: {answer}. Source: {source_summary}"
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


def _answer_from_parsed_files(question: str, parsed_files: list[ParsedFile]) -> str:
    lowered = question.lower()
    if any(word in lowered for word in ("summarize", "summary", "shape", "row", "column")):
        return "; ".join(item.summary for item in parsed_files[:3])

    policy_answer = _answer_from_vendor_policy(question, parsed_files)
    if policy_answer:
        return policy_answer

    for parsed_file in parsed_files:
        if parsed_file.file_type == "csv":
            csv_answer = _answer_from_csv(question, parsed_file)
            if csv_answer:
                return csv_answer

    text_answer = _answer_from_text_knowledge_base(question, parsed_files)
    if text_answer:
        return text_answer

    return "; ".join(item.summary for item in parsed_files[:3])


def _answer_from_vendor_policy(question: str, parsed_files: list[ParsedFile]) -> str | None:
    lowered = question.lower()
    if not any(word in lowered for word in ("recommend", "recommended", "policy", "choose", "select")):
        return None

    csv_file = next((item for item in parsed_files if item.file_type == "csv"), None)
    text = " ".join(item.content for item in parsed_files if item.file_type in {"txt", "pdf"})
    if not csv_file or not text:
        return None

    rows = list(csv.DictReader(StringIO(csv_file.content)))
    if not rows or "security_score" not in rows[0] or "total_score" not in rows[0]:
        return None

    threshold = _extract_minimum_threshold(text, "security_score") or 0.0
    eligible = [row for row in rows if _is_number(row.get("security_score", "")) and float(row["security_score"]) >= threshold]
    if not eligible:
        return "No eligible vendor"

    selected = max(
        eligible,
        key=lambda row: (
            float(row.get("total_score", "0")),
            float(row.get("support_score", "0")) if _is_number(row.get("support_score", "")) else 0.0,
        ),
    )
    identity = _identity_value(selected) or "Unknown vendor"
    answer = f"{identity} ({_format_number(float(selected['total_score']))})"
    excluded = [
        f"{_identity_value(row) or 'Unknown vendor'} security_score {row.get('security_score', '')} below {threshold:g}"
        for row in rows
        if _is_number(row.get("security_score", "")) and float(row["security_score"]) < threshold
    ]
    rationale_parts = [
        f"Policy requires security_score at least {threshold:g}",
        f"{identity} qualifies with security_score {selected.get('security_score', '')}, total_score {selected.get('total_score', '')}, support_score {selected.get('support_score', '')}",
    ]
    if excluded:
        rationale_parts.append(f"Excluded: {'; '.join(excluded)}")
    return f"{answer}. Rationale: {'; '.join(rationale_parts)}"


def _answer_from_csv(question: str, parsed_file: ParsedFile) -> str | None:
    lowered = question.lower()

    rows = list(csv.DictReader(StringIO(parsed_file.content)))
    if not rows:
        return None

    if any(word in lowered for word in ("how many", "count", "number of")):
        return str(len(rows))

    numeric_columns = [
        column
        for column in rows[0]
        if all(_is_number(row.get(column, "")) for row in rows if row.get(column, "") != "")
    ]
    if not numeric_columns:
        return None

    target_column = _select_numeric_column(lowered, numeric_columns)
    if any(word in lowered for word in ("highest", "largest", "maximum", "max")):
        winning_row = max(rows, key=lambda row: float(row.get(target_column, "0")))
        identity = _identity_value(winning_row)
        if any(word in lowered for word in ("who", "person", "name", "vendor", "supplier", "candidate")) and identity:
            return identity
        return _format_number(float(winning_row.get(target_column, "0")))

    if any(word in lowered for word in ("lowest", "smallest", "minimum", "min")):
        winning_row = min(rows, key=lambda row: float(row.get(target_column, "0")))
        identity = _identity_value(winning_row)
        if any(word in lowered for word in ("who", "person", "name", "vendor", "supplier", "candidate")) and identity:
            return identity
        return _format_number(float(winning_row.get(target_column, "0")))

    if any(word in lowered for word in ("average", "mean")):
        values = [float(row[target_column]) for row in rows if row.get(target_column, "") != ""]
        if values:
            return _format_number(sum(values) / len(values))

    return None


def _answer_from_text_content(question: str, content: str) -> str | None:
    lowered = question.lower()
    cleaned = " ".join(content.split())
    if not cleaned:
        return None

    if "answer" in lowered:
        match = re.search(r"\banswer\s+is\s+(.+?)(?:[.;]|$)", cleaned, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()

    if any(phrase in lowered for phrase in ("what text", "what does", "content", "say")):
        return cleaned

    return None


def _answer_from_text_knowledge_base(question: str, parsed_files: list[ParsedFile]) -> str | None:
    direct_answers: list[str] = []
    for parsed_file in parsed_files:
        if not parsed_file.content or parsed_file.file_type not in {"txt", "pdf"}:
            continue
        direct_answer = _answer_from_text_content(question, parsed_file.content)
        if direct_answer:
            direct_answers.append(direct_answer)

    if direct_answers:
        return direct_answers[0]

    hits = retrieve_chunks(question, parsed_files, limit=4)
    if not hits:
        return None

    primary = hits[0]
    answer = f"{primary.chunk.text} [Source: {primary.ref}; Score: {primary.score:.2f}]"
    if len(hits) == 1:
        return answer
    supporting = "; ".join(_format_supporting_hit(hit) for hit in hits[1:4])
    return f"{answer}. Supporting snippets: {supporting}"


def _is_number(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def _format_number(value: float) -> str:
    return str(int(value)) if value.is_integer() else str(round(value, 6))


def _identity_value(row: dict[str, str]) -> str | None:
    for column in ("vendor", "supplier", "candidate", "company", "name", "person"):
        if column in row and row[column]:
            return str(row[column])
    return None


def _select_numeric_column(lowered_question: str, numeric_columns: list[str]) -> str:
    normalized_question = _normalize_column_text(lowered_question)
    for column in numeric_columns:
        if _normalize_column_text(column) in normalized_question:
            return column

    question_words = set(re.findall(r"[a-z0-9]+", normalized_question))
    for column in numeric_columns:
        column_words = set(re.findall(r"[a-z0-9]+", _normalize_column_text(column)))
        if column_words and column_words.issubset(question_words):
            return column
    return numeric_columns[0]


def _normalize_column_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _extract_minimum_threshold(text: str, field_name: str) -> float | None:
    normalized_field = re.escape(field_name)
    match = re.search(rf"{normalized_field}\s+is\s+at\s+least\s+(\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
    if not match:
        return None
    return float(match.group(1))


def _most_relevant_text_segment(question: str, content: str) -> str | None:
    parsed_file = ParsedFile(path="inline-text", file_type="txt", summary="Inline text", content=content)
    hits = retrieve_chunks(question, [parsed_file], limit=1)
    if not hits:
        return None
    return hits[0].chunk.text


def _format_supporting_hit(hit: RetrievalHit) -> str:
    return f"{hit.ref}: {hit.chunk.text}"
