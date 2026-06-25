from __future__ import annotations

import subprocess
import sys
import json

import pytest

from gaia_graph.agent import answer_question
from gaia_graph.answer import normalize_answer_value
from gaia_graph.attachments import Attachment
from gaia_graph.eval import load_samples, normalize_answer, run_eval
from gaia_graph.graph import build_graph, run_graph
from gaia_graph.models import MockModelClient, OpenAIModelClient, create_model_client
from gaia_graph.nodes import formatter, planner, researcher, solver, tool_executor, tool_router, verifier
from gaia_graph.state import initial_state
from gaia_graph.tools import ToolCall, python_eval
from gaia_graph.tools.files import pdf_extract_text, read_csv_file, read_text_file
from gaia_graph.tools.web import extract_html_text
from gaia_graph.tracing import trace_to_json


def test_answer_question_returns_placeholder_answer() -> None:
    response = answer_question("hello")

    assert response.question == "hello"
    assert response.answer == "Draft answer for: hello"
    assert response.answer_object.value == "Draft answer for: hello"
    assert response.answer_object.confidence == 0.9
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
    assert response.iteration == 1
    assert response.verifier_passed is True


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
    assert verified["iteration"] == 1
    assert verified["verifier_passed"] is True
    assert formatted["final_answer"] == "Draft answer for: hello"
    assert formatted["answer"].value == "Draft answer for: hello"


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
    assert response.answer == "14"
    assert response.answer_object.explanation == "Answer based on tool results: calculator=14"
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
    assert formatted["answer"].failure_reasons
    assert "calculator:" in formatted["answer"].failure_reasons[0]


def test_web_search_creates_evidence_and_uses_it_in_answer() -> None:
    response = answer_question("Use web search evidence for LangGraph")

    assert response.evidence
    assert response.evidence[0].source_type == "web_search"
    assert response.evidence[0].reference.startswith("https://example.com/search")
    assert response.answer == "Mock evidence snippet about Use web search evidence for LangGraph."
    assert response.answer_object.evidence_ids[0].startswith("https://example.com/search")
    assert response.verification == {"passed": True, "reasons": []}


def test_extract_html_text_returns_title_and_snippet() -> None:
    title, snippet = extract_html_text(
        "<html><head><title>Example Page</title><style>.x{}</style></head>"
        "<body><h1>Hello</h1><p>Useful body text.</p><script>ignore()</script></body></html>"
    )

    assert title == "Example Page"
    assert snippet == "Hello Useful body text."


def test_extract_html_text_prefers_article_content() -> None:
    title, snippet = extract_html_text(
        "<html><head><title>Report</title><meta name='description' content='fallback'></head>"
        "<body><nav>Menu noise</nav><main><article><h1>Finding</h1>"
        "<p>Useful article text &amp; evidence.</p></article></main><footer>Footer</footer></body></html>"
    )

    assert title == "Report"
    assert snippet == "Finding Useful article text & evidence."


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

    assert "Mock evidence snippet about Use web search evidence for LangGraph." in result.stdout
    assert "Evidence:" in result.stdout
    assert "https://example.com/search" in result.stdout


def test_text_attachment_is_parsed_and_used() -> None:
    response = answer_question("Summarize the attached text file", files=["examples/hello.txt"])

    assert response.parsed_files
    assert response.parsed_files[0].file_type == "txt"
    assert response.answer == "Text file with 6 characters"
    assert response.verification == {"passed": True, "reasons": []}


def test_csv_attachment_is_parsed_with_shape() -> None:
    response = answer_question("Summarize the attached CSV", files=["examples/people.csv"])

    assert response.parsed_files[0].file_type == "csv"
    assert response.parsed_files[0].rows == 2
    assert response.parsed_files[0].columns == 2
    assert response.answer == "CSV file with 2 data row(s) and 2 column(s)"


def test_file_tools_reject_paths_outside_workspace(tmp_path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    state = initial_state(
        "read file",
        MockModelClient(),
        attachments=[Attachment(path=str(outside))],
        workspace=".",
    )
    routed = {**state, **tool_router(state)}
    executed = {**routed, **tool_executor(routed)}

    assert executed["tool_results"][0].success is False
    assert "outside the allowed workspace" in executed["tool_results"][0].error


def test_pdf_attachment_returns_clear_no_text_result(tmp_path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    state = initial_state(
        "read pdf",
        MockModelClient(),
        attachments=[Attachment(path=str(pdf_path))],
        workspace=str(tmp_path),
    )
    routed = {**state, **tool_router(state)}
    executed = {**routed, **tool_executor(routed)}

    assert executed["tool_results"][0].name == "pdf_extract_text"
    assert executed["tool_results"][0].success is False
    assert executed["tool_results"][0].error == "PDF text extraction found no readable text"


def test_pdf_attachment_is_parsed_and_used() -> None:
    response = answer_question("Summarize the attached PDF", files=["examples/sample.pdf"])

    assert response.parsed_files
    assert response.parsed_files[0].file_type == "pdf"
    assert response.parsed_files[0].content == "PDF sample answer is 42"
    assert response.answer == "PDF file with 23 extracted characters"
    assert response.verification == {"passed": True, "reasons": []}


def test_file_tool_helpers_read_txt_and_csv() -> None:
    text = read_text_file("examples/hello.txt")
    csv_file = read_csv_file("examples/people.csv")
    pdf_file = pdf_extract_text("examples/sample.pdf")

    assert text.file_type == "txt"
    assert text.content == "hello\n"
    assert csv_file.rows == 2
    assert csv_file.columns == 2
    assert pdf_file.content == "PDF sample answer is 42"


def test_python_eval_routes_and_uses_result() -> None:
    response = answer_question("Run Python: sum([2, 4, 6])")

    assert response.answer == "12"
    assert response.answer_object.explanation == "Answer based on tool results: python_eval=12"
    assert response.verification == {"passed": True, "reasons": []}


def test_python_eval_rejects_unsafe_expression() -> None:
    with pytest.raises(ValueError, match="allowed"):
        python_eval("__import__('os').system('echo bad')")


def test_verifier_failure_retries_until_max_iterations() -> None:
    result = run_graph("What is 1 / 0?", max_iterations=2)

    assert result["iteration"] == 2
    assert result["verifier_passed"] is False
    assert "maximum iterations reached" in result["failure_reasons"]
    assert result["logs"].count("verifier: failed") == 2
    assert "maximum iterations reached" in result["answer"].failure_reasons


def test_verifier_can_stop_after_one_failed_iteration() -> None:
    result = run_graph("What is 1 / 0?", max_iterations=1)

    assert result["iteration"] == 1
    assert result["verifier_passed"] is False
    assert result["failure_reasons"][-1] == "maximum iterations reached"
    assert result["logs"].count("tool_router: selected 1 tool call(s)") == 1


def test_cli_accepts_max_iterations() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "gaia_graph",
            "What is 1 / 0?",
            "--max-iterations",
            "1",
            "--output",
            "full",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "maximum iterations reached" in result.stdout


def test_eval_normalizes_answers() -> None:
    assert normalize_answer("  Answer   VALUE\n") == "answer value"
    assert normalize_answer_value("1,234.0") == "1234"
    assert normalize_answer_value("January 1, 2024") == "2024-01-01"


def test_full_and_json_output_include_structured_answer_fields() -> None:
    full = answer_question("Use web search evidence for LangGraph", output="full")
    json_response = answer_question("Use web search evidence for LangGraph", output="json")
    data = json.loads(json_response.answer)

    assert "Answer: Mock evidence snippet" in full.answer
    assert "Evidence IDs: https://example.com/search" in full.answer
    assert data["value"] == "Mock evidence snippet about Use web search evidence for LangGraph."
    assert data["evidence_ids"][0].startswith("https://example.com/search")


def test_eval_loads_jsonl_samples() -> None:
    samples = load_samples("evals/mini_gaia.jsonl")

    assert len(samples) == 10
    assert samples[0].id == "math-001"
    assert samples[5].attachments == ["examples/people.csv"]


def test_run_eval_reports_accuracy_and_results() -> None:
    results, accuracy = run_eval("evals/mini_gaia.jsonl")

    assert accuracy == 1.0
    assert len(results) == 10
    assert all(result.correct for result in results)
    assert any(result.sample.category == "csv" for result in results)


def test_eval_module_cli_runs_mini_gaia() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "gaia_graph.eval", "evals/mini_gaia.jsonl", "--mock"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "accuracy: 100.00% (10/10)" in result.stdout
    assert "average_iterations: 1.00" in result.stdout
    assert "average_tool_call_count: 1.00" in result.stdout
    assert "PASS math-001" in result.stdout


def test_trace_records_node_and_tool_events() -> None:
    response = answer_question("What is 2 + 3 * 4?", trace=True)

    event_types = [event.event_type for event in response.trace]
    assert "enter" in event_types
    assert "exit" in event_types
    assert "tool_call" in event_types
    assert any(event.node == "planner" and event.event_type == "enter" for event in response.trace)
    assert any(
        event.node == "tool_executor"
        and event.event_type == "tool_call"
        and event.data["tool"] == "calculator"
        and event.data["success"] is True
        for event in response.trace
    )


def test_trace_to_json_is_structured() -> None:
    response = answer_question("hello", trace=True)
    data = json.loads(trace_to_json(response.trace))

    assert isinstance(data, list)
    assert data[0]["node"] == "planner"
    assert data[0]["event_type"] == "enter"


def test_cli_trace_file_writes_json(tmp_path) -> None:
    trace_file = tmp_path / "trace.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "gaia_graph",
            "What is 2 + 3 * 4?",
            "--trace-file",
            str(trace_file),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    data = json.loads(trace_file.read_text(encoding="utf-8"))
    assert any(event["event_type"] == "tool_call" for event in data)


def test_cli_trace_prints_json() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "gaia_graph", "hello", "--trace"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Trace:" in result.stdout
    assert '"event_type": "enter"' in result.stdout
