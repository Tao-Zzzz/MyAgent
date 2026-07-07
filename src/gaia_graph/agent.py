"""Public agent surface."""

from __future__ import annotations

from dataclasses import dataclass

from gaia_graph.answer import Answer
from gaia_graph.attachments import Attachment, ParsedFile
from gaia_graph.evidence import Evidence
from gaia_graph.grounding import GroundingClaim
from gaia_graph.graph import run_graph
from gaia_graph.models import ModelClient
from gaia_graph.tracing import TraceEvent


@dataclass(frozen=True)
class AgentResponse:
    """Response returned by the graph-backed agent."""

    question: str
    answer: str
    answer_object: Answer
    plan: str
    draft_answer: str
    logs: list[str]
    verification: dict[str, object]
    evidence: list[Evidence]
    grounding: list[GroundingClaim]
    attachments: list[Attachment]
    parsed_files: list[ParsedFile]
    iteration: int
    max_iterations: int
    verifier_passed: bool
    failure_reasons: list[str]
    verification_diagnostics: list[dict[str, str]]
    trace: list[TraceEvent]


def answer_question(
    question: str,
    *,
    model_client: ModelClient | None = None,
    mock: bool = True,
    model: str | None = None,
    files: list[str] | None = None,
    workspace: str | None = None,
    real_search: bool = False,
    hybrid_retrieval: bool = False,
    max_iterations: int = 2,
    trace: bool = False,
    output: str = "concise",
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
        use_real_search=real_search,
        use_hybrid_retrieval=hybrid_retrieval,
        max_iterations=max_iterations,
        trace_enabled=trace,
        output_mode=output,
    )
    return AgentResponse(
        question=state["question"],
        answer=state["final_answer"],
        answer_object=state["answer"],
        plan=state["plan"],
        draft_answer=state["draft_answer"],
        logs=state["logs"],
        verification=state["verification"],
        evidence=state["evidence"],
        grounding=state["grounding"],
        attachments=state["attachments"],
        parsed_files=state["parsed_files"],
        iteration=state["iteration"],
        max_iterations=state["max_iterations"],
        verifier_passed=state["verifier_passed"],
        failure_reasons=state["failure_reasons"],
        verification_diagnostics=state["verification_diagnostics"],
        trace=state["trace"],
    )
