"""Public agent surface."""

from __future__ import annotations

from dataclasses import dataclass

from gaia_graph.attachments import Attachment, ParsedFile
from gaia_graph.evidence import Evidence
from gaia_graph.graph import run_graph
from gaia_graph.models import ModelClient


@dataclass(frozen=True)
class AgentResponse:
    """Response returned by the graph-backed agent."""

    question: str
    answer: str
    plan: str
    draft_answer: str
    logs: list[str]
    verification: dict[str, object]
    evidence: list[Evidence]
    attachments: list[Attachment]
    parsed_files: list[ParsedFile]


def answer_question(
    question: str,
    *,
    model_client: ModelClient | None = None,
    mock: bool = True,
    model: str | None = None,
    files: list[str] | None = None,
    workspace: str | None = None,
) -> AgentResponse:
    """Run the LangGraph workflow and return the final answer."""

    attachments = [Attachment(path=path) for path in files or []]
    state = run_graph(
        question,
        model_client=model_client,
        mock=mock,
        model=model,
        attachments=attachments,
        workspace=workspace,
    )
    return AgentResponse(
        question=state["question"],
        answer=state["final_answer"],
        plan=state["plan"],
        draft_answer=state["draft_answer"],
        logs=state["logs"],
        verification=state["verification"],
        evidence=state["evidence"],
        attachments=state["attachments"],
        parsed_files=state["parsed_files"],
    )
