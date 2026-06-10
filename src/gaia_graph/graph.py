"""LangGraph workflow construction and execution."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from gaia_graph.models import ModelClient, create_model_client
from gaia_graph.nodes import formatter, planner, solver
from gaia_graph.state import AgentState, initial_state


def build_graph():
    """Build and compile the minimal planner -> solver -> formatter graph."""

    builder = StateGraph(AgentState)
    builder.add_node("planner", planner)
    builder.add_node("solver", solver)
    builder.add_node("formatter", formatter)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "solver")
    builder.add_edge("solver", "formatter")
    builder.add_edge("formatter", END)

    return builder.compile()


def run_graph(
    question: str,
    *,
    model_client: ModelClient | None = None,
    mock: bool = True,
    model: str | None = None,
) -> AgentState:
    """Run the compiled graph for one question."""

    active_model_client = model_client or create_model_client(mock=mock, model=model)
    graph = build_graph()
    result = graph.invoke(initial_state(question, active_model_client))
    return AgentState(**result)
