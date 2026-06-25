"""Tool routing node."""

from __future__ import annotations

import re

from gaia_graph.state import AgentState
from gaia_graph.tools import ToolCall


def tool_router(state: AgentState) -> dict[str, list[ToolCall] | list[str]]:
    """Select local tools with deterministic routing rules."""

    question = state["question"]
    calls: list[ToolCall] = []

    python_call = _route_python_eval(question)
    if python_call:
        calls.append(python_call)

    arithmetic = _extract_arithmetic_expression(question)
    if arithmetic and not python_call:
        calls.append(ToolCall(name="calculator", args={"expression": arithmetic}))

    date_call = _route_date_question(question)
    if date_call:
        calls.append(date_call)

    text_call = _route_text_search(question)
    if text_call:
        calls.append(text_call)

    web_call = _route_web_search(question)
    if web_call:
        calls.append(web_call)

    calls.extend(_route_attachments(state))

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
        if re.search(r"\d", expression) and re.search(r"[+\-*/%]", expression):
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


def _route_web_search(question: str) -> ToolCall | None:
    lowered = question.lower()
    if any(phrase in lowered for phrase in ("web search", "search web", "evidence", "source")):
        return ToolCall(name="web_search", args={"query": question})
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
