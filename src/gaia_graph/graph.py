"""LangGraph workflow construction and execution."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from gaia_graph.attachments import Attachment
from gaia_graph.embeddings import create_embedding_backend
from gaia_graph.models import ModelClient, create_model_client
from gaia_graph.nodes import formatter, planner, researcher, solver, tool_executor, tool_router, verifier
from gaia_graph.state import AgentState, initial_state
from gaia_graph.tracing import make_trace_event


def build_graph():
    """Build and compile the tool-aware agent graph."""

    builder = StateGraph(AgentState)
    builder.add_node("planner", _traced_node("planner", planner))
    builder.add_node("tool_router", _traced_node("tool_router", tool_router))
    builder.add_node("tool_executor", _traced_node("tool_executor", tool_executor))
    builder.add_node("researcher", _traced_node("researcher", researcher))
    builder.add_node("solver", _traced_node("solver", solver))
    builder.add_node("verifier", _traced_node("verifier", verifier))
    builder.add_node("formatter", _traced_node("formatter", formatter))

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
    use_real_search: bool = False,
    use_hybrid_retrieval: bool = False,
    max_iterations: int = 2,
    trace_enabled: bool = False,
    output_mode: str = "concise",
) -> AgentState:
    """Run the compiled graph for one question."""

    active_model_client = model_client or create_model_client(mock=mock, model=model)
    embedding_backend = create_embedding_backend() if use_hybrid_retrieval else None
    graph = build_graph()
    result = graph.invoke(
        initial_state(
            question,
            active_model_client,
            attachments,
            workspace,
            use_real_search=use_real_search,
            use_hybrid_retrieval=use_hybrid_retrieval,
            embedding_backend=embedding_backend,
            max_iterations=max_iterations,
            trace_enabled=trace_enabled,
            output_mode=output_mode,
        )
    )
    return AgentState(**result)


def _route_after_verifier(state: AgentState) -> str:
    if state["verifier_passed"]:
        return "format"
    if state["iteration"] >= state["max_iterations"]:
        return "format"
    return "retry"


def _traced_node(
    node_name: str,
    node: Callable[[AgentState], dict[str, Any]],
) -> Callable[[AgentState], dict[str, Any]]:
    def wrapped(state: AgentState) -> dict[str, Any]:
        if not state["trace_enabled"]:
            return node(state)

        trace = list(state["trace"])
        trace.append(
            make_trace_event(
                node_name,
                "enter",
                f"enter {node_name}",
                {"iteration": state["iteration"]},
            )
        )
        updates = node({**state, "trace": trace})
        next_trace = list(updates.get("trace", trace))
        next_trace.append(
            make_trace_event(
                node_name,
                "exit",
                f"exit {node_name}",
                {"updated_fields": sorted(key for key in updates if key != "trace")},
            )
        )
        return {**updates, "trace": next_trace}

    return wrapped
