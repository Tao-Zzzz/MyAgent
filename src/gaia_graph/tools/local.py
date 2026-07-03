"""Local deterministic tools used by the agent."""

from __future__ import annotations

import ast
import math
import operator
import re
from datetime import date, datetime
from typing import Any, Callable

from gaia_graph.tools.base import ToolCall, ToolResult
from gaia_graph.tools.files import parsed_file_to_data, pdf_extract_text, read_csv_file, read_text_file
from gaia_graph.tools.web import duckduckgo_html_search, mock_web_search, web_fetch


_BINARY_OPERATORS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_PYTHON_SAFE_GLOBALS: dict[str, Any] = {
    "__builtins__": {},
    "abs": abs,
    "len": len,
    "max": max,
    "min": min,
    "round": round,
    "sorted": sorted,
    "sum": sum,
    "math": math,
}

_ALLOWED_PYTHON_NODES = (
    ast.Expression,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.Name,
    ast.Load,
    ast.Call,
    ast.keyword,
    ast.Attribute,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Subscript,
    ast.Slice,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)


def calculator(expression: str) -> str:
    """Safely evaluate a simple arithmetic expression."""

    parsed = ast.parse(expression, mode="eval")
    value = _evaluate_math_node(parsed.body)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def _evaluate_math_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_math_node(node.left)
        right = _evaluate_math_node(node.right)
        return _BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        operand = _evaluate_math_node(node.operand)
        return _UNARY_OPERATORS[type(node.op)](operand)
    raise ValueError("only simple arithmetic expressions are supported")


def date_tool(action: str, start: str | None = None, end: str | None = None, value: str | None = None) -> str:
    """Handle simple date and year calculations."""

    if action == "year_difference":
        if not start or not end:
            raise ValueError("start and end years are required")
        return str(abs(int(end) - int(start)))

    if action == "date_difference":
        if not start or not end:
            raise ValueError("start and end dates are required")
        start_date = _parse_date(start)
        end_date = _parse_date(end)
        return str(abs((end_date - start_date).days))

    if action == "weekday":
        if not value:
            raise ValueError("value date is required")
        return _parse_date(value).strftime("%A")

    raise ValueError(f"unsupported date action: {action}")


def _parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def text_search(text: str, keyword: str) -> str:
    """Find case-insensitive keyword occurrences in text."""

    if not keyword:
        raise ValueError("keyword is required")
    matches = [match.start() for match in re.finditer(re.escape(keyword), text, flags=re.IGNORECASE)]
    if not matches:
        return "0 matches"
    return f"{len(matches)} matches at positions: {', '.join(str(position) for position in matches)}"


def python_eval(expression: str) -> str:
    """Evaluate a restricted Python expression for deterministic local analysis."""

    parsed = ast.parse(expression, mode="eval")
    for node in ast.walk(parsed):
        if not isinstance(node, _ALLOWED_PYTHON_NODES):
            raise ValueError(f"unsupported Python syntax: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in _PYTHON_SAFE_GLOBALS:
            raise ValueError(f"name is not allowed: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("private attributes are not allowed")
        if isinstance(node, ast.Call):
            _validate_python_call(node)

    value = eval(compile(parsed, "<gaia-python-eval>", "eval"), _PYTHON_SAFE_GLOBALS, {})
    return repr(value) if not isinstance(value, str) else value


def execute_tool(call: ToolCall) -> ToolResult:
    """Execute one tool call and convert exceptions into ToolResult errors."""

    try:
        if call.name == "calculator":
            output = calculator(str(call.args.get("expression", "")))
        elif call.name == "date_tool":
            output = date_tool(
                action=str(call.args.get("action", "")),
                start=_optional_string(call.args.get("start")),
                end=_optional_string(call.args.get("end")),
                value=_optional_string(call.args.get("value")),
            )
        elif call.name == "text_search":
            output = text_search(
                text=str(call.args.get("text", "")),
                keyword=str(call.args.get("keyword", "")),
            )
        elif call.name == "python_eval":
            output = python_eval(str(call.args.get("expression", "")))
        elif call.name == "web_search":
            if _as_bool(call.args.get("real_search")):
                results = duckduckgo_html_search(str(call.args.get("query", "")))
            else:
                results = mock_web_search(str(call.args.get("query", "")))
            data = [result.__dict__ for result in results]
            output = "; ".join(result.snippet for result in results)
            return ToolResult(name=call.name, success=True, output=output, data=data)
        elif call.name == "web_fetch":
            result = web_fetch(str(call.args.get("url", "")))
            return ToolResult(
                name=call.name,
                success=True,
                output=result.snippet,
                data=result.__dict__,
            )
        elif call.name == "read_text_file":
            result = read_text_file(
                path=str(call.args.get("path", "")),
                workspace=_optional_string(call.args.get("workspace")),
            )
            return ToolResult(
                name=call.name,
                success=True,
                output=f"{result.summary}: {result.content}",
                data=parsed_file_to_data(result),
            )
        elif call.name == "read_csv_file":
            result = read_csv_file(
                path=str(call.args.get("path", "")),
                workspace=_optional_string(call.args.get("workspace")),
            )
            return ToolResult(
                name=call.name,
                success=True,
                output=result.summary,
                data=parsed_file_to_data(result),
            )
        elif call.name == "summarize_table":
            rows = int(call.args.get("rows", 0))
            columns = int(call.args.get("columns", 0))
            output = f"Table with {rows} data row(s) and {columns} column(s)"
        elif call.name == "pdf_extract_text":
            result = pdf_extract_text(
                path=str(call.args.get("path", "")),
                workspace=_optional_string(call.args.get("workspace")),
            )
            success = bool(result.content)
            return ToolResult(
                name=call.name,
                success=success,
                output=result.summary if success else "",
                error=None if success else result.summary,
                data=parsed_file_to_data(result),
            )
        elif call.name == "agent_observation":
            raise ValueError(str(call.args.get("message", "agent observation failed")))
        else:
            raise ValueError(f"unknown tool: {call.name}")
    except Exception as exc:
        return ToolResult(name=call.name, success=False, output="", error=str(exc))

    return ToolResult(name=call.name, success=True, output=output)


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _validate_python_call(node: ast.Call) -> None:
    if isinstance(node.func, ast.Name):
        if node.func.id not in _PYTHON_SAFE_GLOBALS:
            raise ValueError(f"function is not allowed: {node.func.id}")
        return
    if isinstance(node.func, ast.Attribute):
        if not isinstance(node.func.value, ast.Name) or node.func.value.id != "math":
            raise ValueError("only math module attribute calls are allowed")
        if node.func.attr.startswith("_") or not hasattr(math, node.func.attr):
            raise ValueError(f"math function is not allowed: {node.func.attr}")
        return
    raise ValueError("unsupported function call")
