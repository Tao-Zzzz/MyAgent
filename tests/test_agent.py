from __future__ import annotations

import subprocess
import sys

import pytest

from gaia_graph.agent import answer_question
from gaia_graph.graph import build_graph
from gaia_graph.models import MockModelClient, OpenAIModelClient, create_model_client
from gaia_graph.nodes import formatter, planner, researcher, solver, tool_executor, tool_router, verifier
from gaia_graph.state import initial_state
from gaia_graph.tools import ToolCall
from gaia_graph.tools.web import extract_html_text


def test_answer_question_returns_placeholder_answer() -> None:
    response = answer_question("hello")

    assert response.question == "hello"
    assert response.answer == "Draft answer for: hello"
    assert response.plan.startswith("Understand the question")
    assert response.draft_answer == "Draft answer for: hello"
    assert response.logs == [
        "planner: created a model-backed plan",
        "tool_router: selected 0 tool call(s)",
        "tool_executor: executed 0 tool call(s), 0 error(s)",
        "researcher: collected 0 evidence item(s)",
        "solver: produced a model-backed draft answer",
        "verifier: passed",
        "formatter: wrote final_answer",
    ]
    assert response.verification == {"passed": True, "reasons": []}


def test_answer_question_rejects_empty_question() -> None:
    with pytest.raises(ValueError, match="question must not be empty"):
        answer_question("   ")


def test_module_cli_outputs_placeholder_answer() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "gaia_graph", "hello"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.strip() == "Draft answer for: hello"


def test_graph_compiles_and_runs() -> None:
    graph = build_graph()

    result = graph.invoke(initial_state("hello", MockModelClient()))

    assert result["final_answer"] == "Draft answer for: hello"
    assert result["verification"] == {"passed": True, "reasons": []}
    assert result["logs"][-1] == "formatter: wrote final_answer"


def test_nodes_update_expected_state_fields() -> None:
    state = initial_state("hello", MockModelClient())

    planned = {**state, **planner(state)}
    routed = {**planned, **tool_router(planned)}
    executed = {**routed, **tool_executor(routed)}
    researched = {**executed, **researcher(executed)}
    solved = {**researched, **solver(researched)}
    verified = {**solved, **verifier(solved)}
    formatted = {**verified, **formatter(verified)}

    assert planned["plan"].startswith("Understand the question")
    assert routed["tool_calls"] == []
    assert executed["tool_results"] == []
    assert researched["evidence"] == []
    assert solved["draft_answer"] == "Draft answer for: hello"
    assert verified["verification"] == {"passed": True, "reasons": []}
    assert formatted["final_answer"] == "Draft answer for: hello"


def test_mock_model_client_can_be_selected_with_model_name() -> None:
    model_client = create_model_client(mock=True, model="demo-model")

    assert isinstance(model_client, MockModelClient)
    assert model_client.model_name == "demo-model"


def test_real_model_client_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY is required"):
        OpenAIModelClient()


def test_math_question_routes_to_calculator_and_uses_result() -> None:
    response = answer_question("What is 2 + 3 * 4?")

    assert [call.name for call in initial_state("x", MockModelClient())["tool_calls"]] == []
    assert "calculator=14" in response.answer
    assert response.verification == {"passed": True, "reasons": []}


def test_date_question_routes_to_date_tool() -> None:
    state = initial_state("How many days between 2024-01-01 and 2024-01-11?", MockModelClient())
    routed = {**state, **tool_router(state)}

    assert routed["tool_calls"] == [
        ToolCall(
            name="date_tool",
            args={"action": "date_difference", "start": "2024-01-01", "end": "2024-01-11"},
        )
    ]


def test_tool_errors_do_not_crash_program() -> None:
    state = initial_state("bad tool", MockModelClient())
    state["tool_calls"] = [ToolCall(name="calculator", args={"expression": "__import__('os')"})]

    executed = {**state, **tool_executor(state)}
    researched = {**executed, **researcher(executed)}
    solved = {**researched, **solver(researched)}
    verified = {**solved, **verifier(solved)}
    formatted = {**verified, **formatter(verified)}

    assert executed["tool_results"][0].success is False
    assert "Verification failed" in formatted["final_answer"]


def test_web_search_creates_evidence_and_uses_it_in_answer() -> None:
    response = answer_question("Use web search evidence for LangGraph")

    assert response.evidence
    assert response.evidence[0].source_type == "web_search"
    assert response.evidence[0].reference.startswith("https://example.com/search")
    assert "Answer based on evidence" in response.answer
    assert response.verification == {"passed": True, "reasons": []}


def test_extract_html_text_returns_title_and_snippet() -> None:
    title, snippet = extract_html_text(
        "<html><head><title>Example Page</title><style>.x{}</style></head>"
        "<body><h1>Hello</h1><p>Useful body text.</p><script>ignore()</script></body></html>"
    )

    assert title == "Example Page"
    assert snippet == "Hello Useful body text."


def test_cli_can_show_evidence() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "gaia_graph",
            "Use web search evidence for LangGraph",
            "--show-evidence",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Answer based on evidence" in result.stdout
    assert "Evidence:" in result.stdout
    assert "https://example.com/search" in result.stdout
