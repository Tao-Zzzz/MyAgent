"""Local tool registry."""

from gaia_graph.tools.base import ToolCall, ToolResult
from gaia_graph.tools.local import execute_tool

__all__ = ["ToolCall", "ToolResult", "execute_tool"]
