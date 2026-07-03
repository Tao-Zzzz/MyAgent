"""Tool execution node."""

from __future__ import annotations

from time import perf_counter
from typing import Any

from gaia_graph.state import AgentState
from gaia_graph.tools import ToolCall, ToolResult, execute_tool
from gaia_graph.tracing import make_trace_event


def tool_executor(state: AgentState) -> dict[str, list[ToolResult] | list[str] | list[Any] | list[dict[str, object]]]:
    """Execute selected tools and store structured results."""

    results: list[ToolResult] = []
    trace = list(state["trace"])
    for call in state["tool_calls"]:
        started = perf_counter()
        result = execute_tool(call)
        elapsed_ms = round((perf_counter() - started) * 1000, 3)
        results.append(result)
        if state["trace_enabled"]:
            trace.append(
                make_trace_event(
                    "tool_executor",
                    "tool_call",
                    f"tool {call.name} {'succeeded' if result.success else 'failed'}",
                    {
                        "tool": call.name,
                        "args": _summarize_args(call.args),
                        "success": result.success,
                        "elapsed_ms": elapsed_ms,
                        "error": result.error,
                    },
                )
            )
    error_count = sum(1 for result in results if not result.success)
    return {
        "tool_results": results,
        "tool_history": state["tool_history"] + [_history_entry(state["iteration"], state["tool_calls"], results)],
        "trace": trace,
        "logs": state["logs"]
        + [f"tool_executor: executed {len(results)} tool call(s), {error_count} error(s)"],
    }


def _summarize_args(args: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key, value in args.items():
        if isinstance(value, str) and len(value) > 120:
            summary[key] = f"{value[:117]}..."
        else:
            summary[key] = value
    return summary


def _history_entry(iteration: int, calls: list[ToolCall], results: list[ToolResult]) -> dict[str, object]:
    return {
        "iteration": iteration,
        "calls": [{"name": call.name, "args": _summarize_args(call.args)} for call in calls],
        "results": [
            {
                "name": result.name,
                "success": result.success,
                "output": result.output[:240],
                "error": result.error,
            }
            for result in results
        ],
    }
