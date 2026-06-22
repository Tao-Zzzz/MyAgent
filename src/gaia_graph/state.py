"""State schema for the Gaia Graph agent."""

from __future__ import annotations

from typing import TypedDict

from gaia_graph.attachments import Attachment, ParsedFile
from gaia_graph.evidence import Evidence
from gaia_graph.models import ModelClient
from gaia_graph.tools import ToolCall, ToolResult


class AgentState(TypedDict):
    """Shared state passed between LangGraph nodes."""

    question: str
    plan: str
    draft_answer: str
    final_answer: str
    logs: list[str]
    model_client: ModelClient
    tool_calls: list[ToolCall]
    tool_results: list[ToolResult]
    evidence: list[Evidence]
    verification: dict[str, object]
    attachments: list[Attachment]
    parsed_files: list[ParsedFile]
    workspace: str | None


def initial_state(
    question: str,
    model_client: ModelClient,
    attachments: list[Attachment] | None = None,
    workspace: str | None = None,
) -> AgentState:
    normalized_question = question.strip()
    if not normalized_question:
        raise ValueError("question must not be empty")

    return {
        "question": normalized_question,
        "plan": "",
        "draft_answer": "",
        "final_answer": "",
        "logs": [],
        "model_client": model_client,
        "tool_calls": [],
        "tool_results": [],
        "evidence": [],
        "verification": {},
        "attachments": attachments or [],
        "parsed_files": [],
        "workspace": workspace,
    }
