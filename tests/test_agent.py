from __future__ import annotations

import subprocess
import sys

import pytest

from gaia_graph.agent import answer_question
from gaia_graph.graph import build_graph
from gaia_graph.models import MockModelClient, OpenAIModelClient, create_model_client
from gaia_graph.nodes import formatter, planner, solver
from gaia_graph.state import initial_state


def test_answer_question_returns_placeholder_answer() -> None:
    response = answer_question("hello")

    assert response.question == "hello"
    assert response.answer == "Draft answer for: hello"
    assert response.plan.startswith("Understand the question")
    assert response.draft_answer == "Draft answer for: hello"
    assert response.logs == [
        "planner: created a model-backed plan",
        "solver: produced a model-backed draft answer",
        "formatter: wrote final_answer",
    ]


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
    assert result["logs"][-1] == "formatter: wrote final_answer"


def test_nodes_update_expected_state_fields() -> None:
    state = initial_state("hello", MockModelClient())

    planned = {**state, **planner(state)}
    solved = {**planned, **solver(planned)}
    formatted = {**solved, **formatter(solved)}

    assert planned["plan"].startswith("Understand the question")
    assert solved["draft_answer"] == "Draft answer for: hello"
    assert formatted["final_answer"] == "Draft answer for: hello"


def test_mock_model_client_can_be_selected_with_model_name() -> None:
    model_client = create_model_client(mock=True, model="demo-model")

    assert isinstance(model_client, MockModelClient)
    assert model_client.model_name == "demo-model"


def test_real_model_client_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY is required"):
        OpenAIModelClient()
