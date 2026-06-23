"""LangGraph workflow construction and execution."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from gaia_graph.attachments import Attachment
from gaia_graph.models import ModelClient, create_model_client
from gaia_graph.nodes import formatter, planner, researcher, solver, tool_executor, tool_router, verifier
from gaia_graph.state import AgentState, initial_state


def build_graph():
    """Build and compile the tool-aware agent graph."""

    builder = StateGraph(AgentState)
    builder.add_node("planner", planner)
    builder.add_node("tool_router", tool_router)
    builder.add_node("tool_executor", tool_executor)
    builder.add_node("researcher", researcher)
    builder.add_node("solver", solver)
    builder.add_node("verifier", verifier)
    builder.add_node("formatter", formatter)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "tool_router")
    builder.add_edge("tool_router", "tool_executor")
    builder.add_edge("tool_executor", "researcher")
    builder.add_edge("researcher", "solver")
    builder.add_edge("solver", "verifier")
    builder.add_conditional_edges(
        "verifier",
        _route_after_verifier,
        {
            "retry": "tool_router",
            "format": "formatter",
        },
    )
    builder.add_edge("formatter", END)

    return builder.compile()


def run_graph(
    question: str,
    *,
    model_client: ModelClient | None = None,
    mock: bool = True,
    model: str | None = None,
    attachments: list[Attachment] | None = None,
    workspace: str | None = None,
    max_iterations: int = 2,
) -> AgentState:
    """Run the compiled graph for one question."""

    active_model_client = model_client or create_model_client(mock=mock, model=model)
    graph = build_graph()
    result = graph.invoke(
        initial_state(
            question,
            active_model_client,
            attachments,
            workspace,
            max_iterations=max_iterations,
        )
    )
    return AgentState(**result)


def _route_after_verifier(state: AgentState) -> str:
    if state["verifier_passed"]:
        return "format"
    if state["iteration"] >= state["max_iterations"]:
        return "format"
    return "retry"
