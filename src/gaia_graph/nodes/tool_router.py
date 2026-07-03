"""Tool routing node."""

from __future__ import annotations

import re

from gaia_graph.state import AgentState
from gaia_graph.tool_selection import parse_tool_selection
from gaia_graph.tools import ToolCall


def tool_router(state: AgentState) -> dict[str, list[ToolCall] | list[str]]:
    """Select local tools with deterministic routing rules."""

    question = state["question"]
    calls: list[ToolCall] = []
    if state["iteration"] > 0:
        calls.extend(_route_with_model(state))
        calls = _dedupe_retry_calls(state, calls)
        return {
            "tool_calls": calls,
            "logs": state["logs"] + [f"tool_router: selected {len(calls)} tool call(s)"],
        }

    python_call = _route_python_eval(question)
    if python_call:
        calls.append(python_call)

    arithmetic = _extract_arithmetic_expression(question)
    if arithmetic and not python_call:
        calls.append(ToolCall(name="calculator", args={"expression": arithmetic}))

    phrase_math = _route_phrase_math(question)
    if phrase_math and not arithmetic and not python_call:
        calls.append(phrase_math)

    date_call = _route_date_question(question)
    if date_call:
        calls.append(date_call)

    text_call = _route_text_search(question)
    if text_call:
        calls.append(text_call)

    web_call = _route_web_search(state)
    if web_call:
        calls.append(web_call)

    calls.extend(_route_attachments(state))

    if not calls:
        calls.extend(_route_with_model(state))
    calls = _dedupe_retry_calls(state, calls)

    return {
        "tool_calls": calls,
        "logs": state["logs"] + [f"tool_router: selected {len(calls)} tool call(s)"],
    }


def _extract_arithmetic_expression(question: str) -> str | None:
    if re.search(r"\d{4}-\d{2}-\d{2}", question):
        return None
    matches = re.findall(r"(?<!\d{4}-)[\d\s+\-*/().%]+", question)
    for match in matches:
        expression = match.strip()
        if (
            re.search(r"\d", expression)
            and re.search(r"[+*/%]|\s-\s", expression)
            and not re.fullmatch(r"-?\d+(?:\.\d+)?", expression)
        ):
            return expression
    return None


def _route_date_question(question: str) -> ToolCall | None:
    lowered = question.lower()
    dates = re.findall(r"\d{4}-\d{2}-\d{2}", question)
    if "weekday" in lowered and dates:
        return ToolCall(name="date_tool", args={"action": "weekday", "value": dates[0]})
    if len(dates) >= 2:
        return ToolCall(
            name="date_tool",
            args={"action": "date_difference", "start": dates[0], "end": dates[1]},
        )

    years = re.findall(r"\b(1\d{3}|2\d{3})\b", question)
    if len(years) >= 2 and any(word in lowered for word in ("year", "between", "difference")):
        return ToolCall(
            name="date_tool",
            args={"action": "year_difference", "start": years[0], "end": years[1]},
        )
    return None


def _route_text_search(question: str) -> ToolCall | None:
    pattern = re.compile(
        r"(?:find|search)\s+[\"'](?P<keyword>[^\"']+)[\"']\s+in\s+[\"'](?P<text>[^\"']+)[\"']",
        flags=re.IGNORECASE,
    )
    match = pattern.search(question)
    if not match:
        return None
    return ToolCall(
        name="text_search",
        args={"keyword": match.group("keyword"), "text": match.group("text")},
    )


def _route_web_search(state: AgentState) -> ToolCall | None:
    question = state["question"]
    lowered = question.lower()
    if any(phrase in lowered for phrase in ("web search", "search web", "evidence", "source")):
        return ToolCall(name="web_search", args={"query": question, "real_search": state["use_real_search"]})
    return None


def _route_python_eval(question: str) -> ToolCall | None:
    pattern = re.compile(
        r"(?:run|evaluate|eval|execute)?\s*python\s*:\s*(?P<expression>.+)$",
        flags=re.IGNORECASE,
    )
    match = pattern.search(question.strip())
    if not match:
        return None
    expression = match.group("expression").strip().rstrip("?")
    if not expression:
        return None
    return ToolCall(name="python_eval", args={"expression": expression})


def _route_phrase_math(question: str) -> ToolCall | None:
    lowered = question.lower()
    sum_match = re.search(r"sum of\s+(\d+)\s+and\s+(\d+)", lowered)
    if sum_match:
        left, right = sum_match.groups()
        return ToolCall(name="calculator", args={"expression": f"{left} + {right}"})

    product_match = re.search(r"product of\s+(\d+)\s+and\s+(\d+)", lowered)
    if product_match:
        left, right = product_match.groups()
        return ToolCall(name="calculator", args={"expression": f"{left} * {right}"})

    square_root_match = re.search(r"square root of\s+(\d+)", lowered)
    if square_root_match:
        value = square_root_match.group(1)
        return ToolCall(name="python_eval", args={"expression": f"math.sqrt({value})"})

    return None


def _route_attachments(state: AgentState) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for attachment in state["attachments"]:
        path = attachment.path
        lowered = path.lower()
        args = {"path": path, "workspace": state["workspace"]}
        if lowered.endswith(".txt"):
            calls.append(ToolCall(name="read_text_file", args=args))
        elif lowered.endswith(".csv"):
            calls.append(ToolCall(name="read_csv_file", args=args))
        elif lowered.endswith(".pdf"):
            calls.append(ToolCall(name="pdf_extract_text", args=args))
    return calls


def _route_with_model(state: AgentState) -> list[ToolCall]:
    payload = state["model_client"].select_tools(
        state["question"],
        state["plan"],
        _observations_for_model(state),
    )
    return parse_tool_selection(payload, use_real_search=state["use_real_search"])


def _observations_for_model(state: AgentState) -> str:
    parts: list[str] = []
    if state["failure_reasons"]:
        parts.append("Failure reasons: " + "; ".join(state["failure_reasons"]))
    for entry in state["tool_history"][-3:]:
        parts.append(f"Attempt {entry.get('iteration')}: {entry}")
    return "\n".join(parts)


def _dedupe_retry_calls(state: AgentState, calls: list[ToolCall]) -> list[ToolCall]:
    if not calls or not state["tool_history"]:
        return calls

    current_calls = [{"name": call.name, "args": _normalized_args(call.args)} for call in calls]
    if state["failure_reasons"] and any(
        current_calls == entry.get("calls") and _history_entry_failed(entry)
        for entry in state["tool_history"]
    ):
        return [
            ToolCall(
                name="agent_observation",
                args={"message": "model repeated the same failing tool calls"},
            )
        ]
    return calls


def _normalized_args(args: dict[str, object]) -> dict[str, object]:
    return {key: args[key] for key in sorted(args)}


def _history_entry_failed(entry: dict[str, object]) -> bool:
    results = entry.get("results")
    if not isinstance(results, list):
        return False
    return any(isinstance(result, dict) and result.get("success") is False for result in results)
