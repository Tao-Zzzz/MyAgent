"""Tool execution node."""

from __future__ import annotations

from gaia_graph.state import AgentState
from gaia_graph.tools import ToolResult, execute_tool


def tool_executor(state: AgentState) -> dict[str, list[ToolResult] | list[str]]:
    """Execute selected tools and store structured results."""

    results = [execute_tool(call) for call in state["tool_calls"]]
    error_count = sum(1 for result in results if not result.success)
    return {
        "tool_results": results,
        "logs": state["logs"]
        + [f"tool_executor: executed {len(results)} tool call(s), {error_count} error(s)"],
    }
