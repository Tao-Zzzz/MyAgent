"""State schema for the Gaia Graph agent."""

from __future__ import annotations

from typing import TypedDict

from gaia_graph.answer import Answer, empty_answer
from gaia_graph.attachments import Attachment, ParsedFile
from gaia_graph.embeddings import EmbeddingBackend
from gaia_graph.evidence import Evidence
from gaia_graph.grounding import GroundingClaim
from gaia_graph.models import ModelClient
from gaia_graph.tools import ToolCall, ToolResult
from gaia_graph.tracing import TraceEvent


class AgentState(TypedDict):
    """Shared state passed between LangGraph nodes."""

    question: str
    plan: str
    draft_answer: str
    final_answer: str
    answer: Answer
    output_mode: str
    logs: list[str]
    model_client: ModelClient
    embedding_backend: EmbeddingBackend | None
    tool_calls: list[ToolCall]
    tool_results: list[ToolResult]
    tool_history: list[dict[str, object]]
    evidence: list[Evidence]
    grounding: list[GroundingClaim]
    verification: dict[str, object]
    attachments: list[Attachment]
    parsed_files: list[ParsedFile]
    workspace: str | None
    use_real_search: bool
    use_hybrid_retrieval: bool
    retrieval_warning: str
    iteration: int
    max_iterations: int
    verifier_passed: bool
    failure_reasons: list[str]
    verification_diagnostics: list[dict[str, str]]
    trace_enabled: bool
    trace: list[TraceEvent]


def initial_state(
    question: str,
    model_client: ModelClient,
    attachments: list[Attachment] | None = None,
    workspace: str | None = None,
    use_real_search: bool = False,
    use_hybrid_retrieval: bool = False,
    embedding_backend: EmbeddingBackend | None = None,
    max_iterations: int = 2,
    trace_enabled: bool = False,
    output_mode: str = "concise",
) -> AgentState:
    normalized_question = question.strip()
    if not normalized_question:
        raise ValueError("question must not be empty")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")

    return {
        "question": normalized_question,
        "plan": "",
        "draft_answer": "",
        "final_answer": "",
        "answer": empty_answer(),
        "output_mode": output_mode,
        "logs": [],
        "model_client": model_client,
        "embedding_backend": embedding_backend,
        "tool_calls": [],
        "tool_results": [],
        "tool_history": [],
        "evidence": [],
        "grounding": [],
        "verification": {},
        "attachments": attachments or [],
        "parsed_files": [],
        "workspace": workspace,
        "use_real_search": use_real_search,
        "use_hybrid_retrieval": use_hybrid_retrieval,
        "retrieval_warning": "",
        "iteration": 0,
        "max_iterations": max_iterations,
        "verifier_passed": False,
        "failure_reasons": [],
        "verification_diagnostics": [],
        "trace_enabled": trace_enabled,
        "trace": [],
    }
