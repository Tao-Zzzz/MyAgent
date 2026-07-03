"""Solver node."""

from __future__ import annotations

import csv
import re
from io import StringIO

from gaia_graph.attachments import ParsedFile
from gaia_graph.grounding import GroundingClaim
from gaia_graph.retrieval import RetrievalHit, retrieve_chunks, tokenize
from gaia_graph.state import AgentState

MIN_RETRIEVAL_SCORE = 0.2


def solver(state: AgentState) -> dict[str, str | list[str] | list[GroundingClaim]]:
    """Produce a draft answer from the plan."""

    if state["evidence"]:
        evidence_summary = "; ".join(
            f"{item.title}: {item.snippet}" for item in state["evidence"][:3]
        )
        draft_answer = f"Answer based on evidence: {evidence_summary}"
        return {
            "draft_answer": draft_answer,
            "grounding": [],
            "logs": state["logs"] + ["solver: produced an evidence-backed draft answer"],
        }

    if state["parsed_files"]:
        answer, grounding, retrieval_warning = _answer_from_parsed_files(state)
        source_summary = "; ".join(item.summary for item in state["parsed_files"][:3])
        draft_answer = f"Answer based on parsed files: {answer}. Source: {source_summary}"
        return {
            "draft_answer": draft_answer,
            "grounding": grounding,
            "retrieval_warning": retrieval_warning,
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
        "grounding": [],
        "logs": state["logs"] + ["solver: produced a model-backed draft answer"],
    }


def _answer_from_parsed_files(state: AgentState) -> tuple[str, list[GroundingClaim], str]:
    question = state["question"]
    parsed_files = state["parsed_files"]
    lowered = question.lower()
    if any(word in lowered for word in ("summarize", "summary", "shape", "row", "column")):
        return "; ".join(item.summary for item in parsed_files[:3]), [], ""

    policy_answer = _answer_from_vendor_policy(question, parsed_files)
    if policy_answer:
        return policy_answer, [], ""

    for parsed_file in parsed_files:
        if parsed_file.file_type == "csv":
            csv_answer = _answer_from_csv(question, parsed_file)
            if csv_answer:
                return csv_answer, [], ""

    text_answer, grounding, retrieval_warning = _answer_from_text_knowledge_base(state)
    if text_answer:
        return text_answer, grounding, retrieval_warning

    return _insufficient_grounding_answer(), [], "insufficient_grounding"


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


def _answer_from_text_knowledge_base(state: AgentState) -> tuple[str | None, list[GroundingClaim], str]:
    question = state["question"]
    parsed_files = state["parsed_files"]
    focus_question = _focus_question(question)
    direct_answers: list[str] = []
    for parsed_file in parsed_files:
        if not parsed_file.content or parsed_file.file_type not in {"txt", "pdf"}:
            continue
        direct_answer = _answer_from_text_content(focus_question, parsed_file.content)
        if direct_answer:
            direct_answers.append(direct_answer)

    if direct_answers:
        return direct_answers[0], [], ""

    hits = retrieve_chunks(
        question,
        parsed_files,
        limit=4,
        embedding_backend=state["embedding_backend"] if state["use_hybrid_retrieval"] else None,
    )
    if not hits:
        return _insufficient_grounding_answer(), [], "insufficient_grounding"

    best_sentence = _best_extractable_sentence(focus_question, hits)
    if best_sentence:
        primary_hit, sentence = best_sentence
        compressed = _compress_extractive_answer(focus_question, sentence)
        answer = f"{compressed} [Source: {primary_hit.ref}; Score: {primary_hit.score:.2f}]"
        grounding = [
            GroundingClaim(
                claim=compressed,
                source_ref=primary_hit.ref,
                source_path=primary_hit.chunk.source_path,
                source_text=sentence,
                score=primary_hit.score,
            )
        ]
        return answer, grounding, ""

    if hits[0].score < MIN_RETRIEVAL_SCORE:
        return _insufficient_grounding_answer(), [], "insufficient_grounding"

    primary = hits[0]
    answer = f"{primary.chunk.text} [Source: {primary.ref}; Score: {primary.score:.2f}]"
    grounding = [
        GroundingClaim(
            claim=primary.chunk.text,
            source_ref=primary.ref,
            source_path=primary.chunk.source_path,
            source_text=primary.chunk.text,
            score=primary.score,
        )
    ]
    if len(hits) == 1:
        return answer, grounding, ""
    supporting = "; ".join(_format_supporting_hit(hit) for hit in hits[1:4])
    return f"{answer}. Supporting snippets: {supporting}", grounding, ""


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


def _best_extractable_sentence(question: str, hits: list[RetrievalHit]) -> tuple[RetrievalHit, str] | None:
    retrieval_terms = set(tokenize(question))
    query_tokens = {term for term in retrieval_terms if re.fullmatch(r"[a-z0-9_]+", term)}
    chinese_terms = {term for term in retrieval_terms if not re.fullmatch(r"[a-z0-9_]+", term)}
    best: tuple[float, RetrievalHit, str] | None = None
    for hit in hits:
        for sentence in _candidate_sentences(hit.chunk.text):
            score = _sentence_score(question, sentence, hit, query_tokens, chinese_terms)
            if best is None or score > best[0]:
                best = (score, hit, sentence)
    if not best or best[0] <= 0:
        return None
    return best[1], best[2]


def _candidate_sentences(text: str) -> list[str]:
    normalized = text.replace("\r", "\n")
    parts = [
        re.sub(r"\s+", " ", part).strip(" ;")
        for part in re.split(r"(?<=[。！？.!?])\s*|\n+", normalized)
        if part.strip()
    ]
    candidates: list[str] = []
    for part in parts:
        if "：" in part:
            head, tail = part.split("：", 1)
            if tail.strip():
                candidates.append(tail.strip())
            candidates.append(part.strip())
        else:
            candidates.append(part.strip())
    return list(dict.fromkeys(candidate for candidate in candidates if candidate))


def _sentence_score(
    question: str,
    sentence: str,
    hit: RetrievalHit,
    query_tokens: set[str],
    chinese_terms: set[str],
) -> float:
    lowered_question = question.lower()
    lowered_sentence = sentence.lower()
    score = hit.score
    score += sum(1.8 for term in chinese_terms if term in sentence)
    score += sum(1.2 for term in query_tokens if term in lowered_sentence)

    if _asks_duration(lowered_question) and re.search(r"\d+(?:\.\d+)?\s*(?:个)?(?:自然日|工作日|日|天|小时|分钟|周|月|年)内?", sentence):
        score += 8
    if _asks_quantity(lowered_question) and re.search(r"\d+(?:\.\d+)?\s*(?:家|个|次|天|周|月|年)", sentence):
        score += 8
    if _asks_yes_no(lowered_question):
        if any(word in sentence for word in ("不得", "不能", "不可以", "禁止", "允许", "可以", "需要")):
            score += 7
    if any(term in lowered_question for term in ("超过", "over", "more than")) and any(term in sentence for term in ("超过", "高于", "大于")):
        score += 6
    if any(term in lowered_question for term in ("审批", "批准", "approve")) and any(term in sentence for term in ("审批", "批准")):
        score += 5
    if len(sentence) <= 120:
        score += 1.5
    elif len(sentence) >= 220:
        score -= 2
    return score


def _compress_extractive_answer(question: str, sentence: str) -> str:
    lowered_question = question.lower()
    compact = re.sub(r"\s+", " ", sentence).strip()

    duration_match = re.search(r"(\d+(?:\.\d+)?\s*(?:个)?(?:自然日|工作日|日|天|小时|分钟|周|月|年)内?)", compact)
    quantity_match = re.search(r"(\d+(?:\.\d+)?\s*(?:家|个|次|天|周|月|年))", compact)

    if _asks_duration(lowered_question) and duration_match:
        span = duration_match.group(1)
        if any(word in compact for word in ("响应", "首次响应")):
            return f"{span}{'首次响应' if '首次响应' in compact else '响应'}"
        if "提交" in compact:
            return f"{span}提交"
        if "补齐" in compact:
            return f"{span}补齐审批材料"
        return span

    if _asks_quantity(lowered_question) and quantity_match:
        span = quantity_match.group(1)
        if "供应商" in compact or "候选供应商" in compact:
            return f"{span}家供应商"
        if "远程办公" in compact:
            return f"{span}远程办公"
        return span

    if _asks_yes_no(lowered_question):
        if any(word in compact for word in ("不得", "不能", "不可以", "禁止")):
            prohibited = _most_relevant_clause(lowered_question, compact, markers=("不得", "不能", "不可以", "禁止"))
            return f"不可以；{prohibited or compact}"
        if any(word in compact for word in ("允许", "可以")):
            return compact

    return compact


def _focus_question(question: str) -> str:
    marker = "Follow-up question:"
    if marker in question:
        return question.rsplit(marker, 1)[1].strip()
    return question


def _insufficient_grounding_answer() -> str:
    return "没有在当前知识库中找到可靠依据"


def _most_relevant_clause(lowered_question: str, text: str, *, markers: tuple[str, ...]) -> str | None:
    clauses = [part.strip(" ，,;；。") for part in re.split(r"[，,;；。]", text) if part.strip()]
    marked = [clause for clause in clauses if any(marker in clause for marker in markers)]
    if not marked:
        return None
    question_terms = set(tokenize(lowered_question))
    marked.sort(key=lambda clause: sum(1 for term in question_terms if term in clause), reverse=True)
    return marked[0]


def _asks_duration(lowered_question: str) -> bool:
    return any(term in lowered_question for term in ("多久", "多长时间", "within how long", "how long", "when"))


def _asks_quantity(lowered_question: str) -> bool:
    return any(term in lowered_question for term in ("几家", "几个", "几天", "多少", "how many"))


def _asks_yes_no(lowered_question: str) -> bool:
    return any(term in lowered_question for term in ("可以", "能否", "能不能", "是否", "can ", "allowed", "permit"))


def _format_supporting_hit(hit: RetrievalHit) -> str:
    return f"{hit.ref}: {hit.chunk.text}"
