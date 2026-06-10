from __future__ import annotations

import subprocess
import sys

import pytest

from gaia_graph.agent import answer_question


def test_answer_question_returns_placeholder_answer() -> None:
    response = answer_question("hello")

    assert response.question == "hello"
    assert response.answer == "Placeholder answer for: hello"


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

    assert result.stdout.strip() == "Placeholder answer for: hello"
