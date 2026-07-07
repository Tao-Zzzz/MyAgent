from __future__ import annotations

import subprocess
import sys
import json
import base64

import pytest

from gaia_graph.agent import answer_question
from gaia_graph.app import answer_payload
from gaia_graph.answer import normalize_answer_value
from gaia_graph.attachments import Attachment, ParsedFile
from gaia_graph.eval import load_samples, normalize_answer, run_eval
from gaia_graph.graph import build_graph, run_graph
from gaia_graph.grounding import GroundingClaim
from gaia_graph.models import MockModelClient, OpenAIModelClient, create_model_client
from gaia_graph.nodes import formatter, planner, researcher, solver, tool_executor, tool_router, verifier
from gaia_graph.readiness import build_report
from gaia_graph.retrieval import build_document_chunks, retrieve_chunks, tokenize
from gaia_graph.state import initial_state
from gaia_graph.tool_selection import parse_tool_selection
from gaia_graph.tools import ToolCall, python_eval
from gaia_graph.tools.files import pdf_extract_text, read_csv_file, read_text_file
from gaia_graph.tools.web import extract_html_text, parse_duckduckgo_html
from gaia_graph.tracing import trace_to_json


def test_answer_question_returns_mock_fallback_answer() -> None:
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


def test_module_cli_outputs_mock_fallback_answer() -> None:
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


def test_phrase_math_routes_to_tools() -> None:
    sum_response = answer_question("What is the sum of 2 and 3?")
    sqrt_response = answer_question("What is the square root of 16?")

    assert sum_response.answer == "5"
    assert sum_response.answer_object.explanation == "Answer based on tool results: calculator=5"
    assert sqrt_response.answer == "4"
    assert sqrt_response.answer_object.explanation == "Answer based on tool results: python_eval=4.0"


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


def test_web_search_can_be_configured_for_real_search() -> None:
    state = initial_state("Use web search evidence for LangGraph", MockModelClient(), use_real_search=True)
    routed = {**state, **tool_router(state)}

    assert routed["tool_calls"] == [
        ToolCall(name="web_search", args={"query": "Use web search evidence for LangGraph", "real_search": True})
    ]


def test_model_driven_tool_selection_routes_latest_questions_to_web_search() -> None:
    response = answer_question("What is the latest LangGraph release today?")

    assert response.evidence
    assert response.evidence[0].source_type == "web_search"
    assert response.answer_object.evidence_ids[0].startswith("https://example.com/search")
    assert response.verification == {"passed": True, "reasons": []}


def test_tool_selection_filters_unknown_tools_and_invalid_args() -> None:
    parsed = parse_tool_selection(
        json.dumps(
            {
                "tool_calls": [
                    {"name": "unknown_tool", "args": {"x": 1}},
                    {"name": "web_fetch", "args": {"url": "file:///secret.txt"}},
                    {"name": "calculator", "args": {"expression": "7 * 8"}},
                ]
            }
        ),
        use_real_search=False,
    )

    assert parsed == [ToolCall(name="calculator", args={"expression": "7 * 8"})]


def test_model_tool_selection_receives_retry_observations_and_can_change_tool() -> None:
    class AdaptiveModelClient:
        def plan(self, question: str) -> str:
            return f"Plan for {question}"

        def solve(self, question: str, plan: str) -> str:
            return f"Draft answer for: {question}"

        def select_tools(self, question: str, plan: str, observations: str = "") -> str:
            if "calculator:" in observations:
                return json.dumps({"tool_calls": [{"name": "python_eval", "args": {"expression": "6 * 7"}}]})
            return json.dumps({"tool_calls": [{"name": "calculator", "args": {"expression": "1 / 0"}}]})

    result = run_graph("Use the right tool after a failed first attempt", model_client=AdaptiveModelClient(), max_iterations=3)

    assert result["verifier_passed"] is True
    assert result["answer"].value == "42"
    assert any(entry["results"][0]["name"] == "calculator" for entry in result["tool_history"])
    assert any(entry["results"][0]["name"] == "python_eval" for entry in result["tool_history"])


def test_retry_guard_blocks_repeating_same_failed_tool_calls() -> None:
    class RepeatingModelClient:
        def plan(self, question: str) -> str:
            return f"Plan for {question}"

        def solve(self, question: str, plan: str) -> str:
            return f"Draft answer for: {question}"

        def select_tools(self, question: str, plan: str, observations: str = "") -> str:
            return json.dumps({"tool_calls": [{"name": "calculator", "args": {"expression": "1 / 0"}}]})

    result = run_graph("Loop forever?", model_client=RepeatingModelClient(), max_iterations=3)

    assert result["verifier_passed"] is False
    assert any("model repeated the same failing tool calls" in reason for reason in result["failure_reasons"])
    assert result["tool_history"][-1]["results"][0]["name"] == "agent_observation"


def test_parse_duckduckgo_html_extracts_search_results() -> None:
    results = parse_duckduckgo_html(
        """
        <html><body>
          <a class="result__a" href="/l/?uddg=https%3A%2F%2Fexample.com%2Fpage">Example Result</a>
          <a class="result__snippet">A useful snippet about the result.</a>
        </body></html>
        """
    )

    assert results[0].title == "Example Result"
    assert results[0].snippet == "A useful snippet about the result."
    assert results[0].url == "https://example.com/page"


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


def test_csv_attachment_can_answer_highest_score_question() -> None:
    response = answer_question("Who has the highest score?", files=["examples/people.csv"])

    assert response.answer == "Grace"
    assert response.answer_object.explanation == (
        "Answer based on parsed files: Grace. Source: CSV file with 2 data row(s) and 2 column(s)"
    )
    assert response.verification == {"passed": True, "reasons": []}


def test_csv_attachment_can_answer_aggregate_questions() -> None:
    average = answer_question("What is the average score?", files=["examples/people.csv"])
    lowest = answer_question("Who has the lowest score?", files=["examples/people.csv"])
    count = answer_question("How many people are in the CSV?", files=["examples/people.csv"])

    assert average.answer == "11"
    assert lowest.answer == "Ada"
    assert count.answer == "2"


def test_vendor_scorecard_answers_business_scenario() -> None:
    top_vendor = answer_question(
        "Which vendor has the highest total score?",
        files=["examples/vendor_scores.csv"],
    )
    average = answer_question(
        "What is the average total score?",
        files=["examples/vendor_scores.csv"],
    )

    assert top_vendor.answer == "Contoso Insight"
    assert average.answer == "86"


def test_vendor_policy_recommendation_uses_policy_document() -> None:
    response = answer_question(
        "Using the policy, which vendor should we recommend?",
        files=["examples/vendor_scores.csv", "examples/vendor_policy.txt"],
    )

    assert response.answer == "Fabrikam Metrics (87)"
    assert "Policy requires security_score at least 85" in response.answer_object.explanation
    assert "Excluded: Contoso Insight security_score 79 below 85" in response.answer_object.explanation
    assert response.verification == {"passed": True, "reasons": []}


def test_text_knowledge_base_answers_chinese_policy_question() -> None:
    response = answer_question("差旅报销需要在多久内提交？", files=["examples/company_handbook.txt"])

    assert response.answer == "15 个自然日内提交"
    assert response.answer_object.value == "15 个自然日内提交"
    assert "Source: file-1#chunk-" in response.answer_object.explanation
    assert "Text file with" in response.answer_object.explanation
    assert response.parsed_files[0].file_type == "txt"
    assert response.verification == {"passed": True, "reasons": []}


def test_retrieval_tokenizes_and_ranks_mixed_language_chunks() -> None:
    parsed_files = [
        ParsedFile(
            path="hr.txt",
            file_type="txt",
            summary="hr",
            content=(
                "报销制度：员工提交差旅报销时，需要在行程结束后 15 个自然日内提交材料。\n\n"
                "远程办公制度：正式员工每周最多可以申请 2 天远程办公。"
            ),
        ),
        ParsedFile(
            path="security.txt",
            file_type="txt",
            summary="security",
            content="信息安全制度：敏感资料不得上传到未经批准的外部网盘。",
        ),
    ]

    tokens = tokenize("远程办公最多几天 remote work?")
    chunks = build_document_chunks(parsed_files, max_chars=80)
    hits = retrieve_chunks("远程办公每周最多几天？", parsed_files, limit=2)

    assert "远程办公" in tokens
    assert len(chunks) >= 2
    assert hits[0].chunk.source_name == "hr.txt"
    assert "2 天远程办公" in hits[0].chunk.text
    assert hits[0].ref.startswith("file-1#chunk-")


def test_hybrid_retrieval_can_rank_semantic_match_with_fake_embeddings() -> None:
    class FakeEmbeddingBackend:
        def __init__(self, mapping: dict[str, list[float]]) -> None:
            self.mapping = mapping

        def embed_query(self, text: str) -> list[float]:
            return self.mapping[text]

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [self.mapping[text] for text in texts]

    parsed_files = [
        ParsedFile(
            path="parking.txt",
            file_type="txt",
            summary="parking",
            content="Parking policy: office spaces are assigned by lottery.",
        ),
        ParsedFile(
            path="leave.txt",
            file_type="txt",
            summary="leave",
            content="Leave policy: employees receive 20 days of paid time off each year.",
        ),
    ]
    chunks = build_document_chunks(parsed_files)
    backend = FakeEmbeddingBackend(
        {
            "holiday allowance": [1.0, 0.0],
            chunks[0].text: [0.0, 1.0],
            chunks[1].text: [1.0, 0.0],
        }
    )

    lexical_hits = retrieve_chunks("holiday allowance", parsed_files, limit=1)
    hybrid_hits = retrieve_chunks("holiday allowance", parsed_files, limit=1, embedding_backend=backend)

    assert lexical_hits == []
    assert hybrid_hits[0].chunk.source_name == "leave.txt"
    assert hybrid_hits[0].embedding_score == 1.0


def test_text_knowledge_base_uses_chunk_references() -> None:
    response = answer_question("敏感资料可以上传到外部网盘吗？", files=["examples/company_handbook.txt"])

    assert response.answer.startswith("不可以；敏感资料不得上传到未经批准的外部网盘")
    assert "Source: file-1#chunk-" in response.answer_object.explanation
    assert response.grounding
    assert response.grounding[0].source_ref in response.draft_answer
    assert response.grounding[0].claim in response.draft_answer
    assert response.verification == {"passed": True, "reasons": []}


def test_text_knowledge_base_returns_insufficient_grounding_when_answer_is_missing() -> None:
    response = answer_question("停车位政策是什么？", files=["examples/company_handbook.txt"])

    assert response.answer == "没有在当前知识库中找到可靠依据"
    assert response.answer_object.value == "没有在当前知识库中找到可靠依据"
    assert response.verification == {
        "passed": True,
        "reasons": [],
        "warnings": ["insufficient_grounding"],
    }


def test_text_knowledge_base_extracts_short_followup_answer() -> None:
    response = answer_question("那超过 5000 呢？", files=["examples/company_handbook.txt"])

    assert "部门负责人和财务经理共同审批" in response.answer
    assert "Source: file-1#chunk-" in response.answer_object.explanation
    assert len(response.answer_object.value) < 40
    assert response.verification == {"passed": True, "reasons": []}


def test_verifier_rejects_ungrounded_chunk_claim() -> None:
    state = initial_state("policy question", MockModelClient())
    state["draft_answer"] = "Answer based on parsed files: unsupported claim. Source: Text file with 12 characters"
    state["parsed_files"] = [
        ParsedFile(
            path="policy.txt",
            file_type="txt",
            summary="Text file with 12 characters",
            content="actual policy",
        )
    ]
    state["grounding"] = [
        GroundingClaim(
            claim="unsupported claim",
            source_ref="file-1#chunk-1",
            source_path="policy.txt",
            source_text="actual policy",
            score=1.0,
        )
    ]

    verified = {**state, **verifier(state)}

    assert verified["verifier_passed"] is False
    assert "draft answer did not cite grounding source: file-1#chunk-1" in verified["failure_reasons"]
    assert "grounding claim is not supported by source text: file-1#chunk-1" in verified["failure_reasons"]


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


def test_pdf_attachment_can_answer_from_content() -> None:
    response = answer_question("What answer is in the attached PDF?", files=["examples/sample.pdf"])

    assert response.answer == "42"
    assert response.answer_object.explanation == (
        "Answer based on parsed files: 42. Source: PDF file with 23 extracted characters"
    )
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
    assert result["verification_diagnostics"]
    assert any(item["code"] == "unresolved_retry_failure" for item in result["verification_diagnostics"])
    assert any(item["code"] == "max_iterations_reached" for item in result["verification_diagnostics"])
    assert result["logs"].count("verifier: failed") == 2
    assert "maximum iterations reached" in result["answer"].failure_reasons


def test_verifier_can_stop_after_one_failed_iteration() -> None:
    result = run_graph("What is 1 / 0?", max_iterations=1)

    assert result["iteration"] == 1
    assert result["verifier_passed"] is False
    assert result["failure_reasons"][-1] == "maximum iterations reached"
    assert result["logs"].count("tool_router: selected 1 tool call(s)") == 1


def test_verifier_exposes_structured_diagnostics_in_failure_payload() -> None:
    result = run_graph("What is 1 / 0?", max_iterations=1)

    assert result["verification"]["passed"] is False
    diagnostics = result["verification"]["diagnostics"]
    assert any(item["code"] == "tool_error" for item in diagnostics)
    assert any(item["category"] == "tool_execution" for item in diagnostics)
    assert any("Suggested action" not in item["message"] for item in diagnostics)


def test_live_search_failure_does_not_retry_network_request(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_search(query: str):
        raise TimeoutError("search timed out")

    monkeypatch.setattr("gaia_graph.tools.local.duckduckgo_html_search", fail_search)

    result = run_graph("Use web search evidence for LangGraph", use_real_search=True, max_iterations=2)

    assert result["iteration"] == 2
    assert result["logs"].count("tool_executor: executed 1 tool call(s), 1 error(s)") == 1
    assert "live search failed; not retrying network request" in result["failure_reasons"]
    assert any(item["code"] == "live_search_unrecoverable" for item in result["verification_diagnostics"])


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


def test_failed_full_and_json_output_include_diagnostics() -> None:
    full = answer_question("What is 1 / 0?", max_iterations=1, output="full")
    json_response = answer_question("What is 1 / 0?", max_iterations=1, output="json")
    data = json.loads(json_response.answer)

    assert "Diagnostics:" in full.answer
    assert "tool_error" in full.answer
    assert data["diagnostics"]
    assert any(item["code"] == "tool_error" for item in data["diagnostics"])


def test_eval_loads_jsonl_samples() -> None:
    samples = load_samples("evals/mini_gaia.jsonl")

    assert len(samples) == 20
    assert samples[0].id == "math-001"
    assert samples[5].attachments == ["examples/people.csv"]


def test_run_eval_reports_accuracy_and_results() -> None:
    results, accuracy = run_eval("evals/mini_gaia.jsonl")

    assert accuracy == 1.0
    assert len(results) == 20
    assert all(result.correct for result in results)
    assert any(result.sample.category == "csv" for result in results)


def test_eval_module_cli_runs_mini_gaia() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "gaia_graph.eval", "evals/mini_gaia.jsonl", "--mock"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "accuracy: 100.00% (20/20)" in result.stdout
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


def test_workbench_answer_payload_runs_file_qa() -> None:
    status, payload = answer_payload(
        {
            "question": "Using the policy, which vendor should we recommend?",
            "files": ["vendor_scores.csv", "vendor_policy.txt"],
            "trace": True,
        }
    )

    assert status == 200
    assert payload["answer_object"]["value"] == "Fabrikam Metrics (87)"
    assert payload["parsed_files"][0]["file_type"] == "csv"
    assert payload["trace"]


def test_workbench_answer_payload_maps_chinese_demo_question() -> None:
    status, payload = answer_payload(
        {
            "question": "根据准入政策，推荐哪家供应商？",
            "files": ["vendor_scores.csv", "vendor_policy.txt"],
            "trace": True,
        }
    )

    assert status == 200
    assert payload["question"] == "根据准入政策，推荐哪家供应商？"
    assert payload["agent_question"] == "Using the policy, which vendor should we recommend?"
    assert payload["answer_object"]["value"] == "Fabrikam Metrics (87)"
    assert payload["verification"] == {"passed": True, "reasons": []}


def test_workbench_answer_payload_returns_grounding_for_text_qa() -> None:
    status, payload = answer_payload(
        {
            "question": "敏感资料可以上传到外部网盘吗？",
            "files": ["company_handbook.txt"],
            "trace": True,
        }
    )

    assert status == 200
    assert payload["grounding"]
    assert payload["grounding"][0]["source_ref"].startswith("file-1#chunk-")
    assert payload["grounding"][0]["claim"] in payload["answer_object"]["explanation"]
    assert payload["verification"] == {"passed": True, "reasons": []}


def test_workbench_answer_payload_accepts_uploaded_knowledge_file() -> None:
    content = "客服制度：高优先级工单需要在 4 小时内首次响应。普通工单需要在 1 个工作日内响应。"
    status, payload = answer_payload(
        {
            "question": "高优先级工单需要多久响应？",
            "uploaded_files": [
                {
                    "name": "support_policy.txt",
                    "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
                }
            ],
            "trace": True,
        }
    )

    assert status == 200
    assert "4 小时内首次响应" in payload["answer_object"]["value"]
    assert payload["parsed_files"][0]["file_type"] == "txt"
    assert payload["verification"] == {"passed": True, "reasons": []}


def test_workbench_answer_payload_persists_named_knowledge_base() -> None:
    content = "客服制度：高优先级工单需要在 4 小时内首次响应。普通工单需要在 1 个工作日内响应。"
    knowledge_base = "support-demo-test-unique"
    first_status, first_payload = answer_payload(
        {
            "question": "高优先级工单需要多久响应？",
            "knowledge_base": knowledge_base,
            "uploaded_files": [
                {
                    "name": "support_policy.txt",
                    "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
                }
            ],
            "trace": True,
        }
    )
    second_status, second_payload = answer_payload(
        {
            "question": "普通工单需要多久响应？",
            "knowledge_base": knowledge_base,
            "uploaded_files": [],
            "trace": True,
        }
    )

    assert first_status == 200
    assert first_payload["knowledge_base"] == knowledge_base
    assert second_status == 200
    assert "1 个工作日内响应" in second_payload["answer_object"]["value"]
    assert second_payload["source_refs"][0]["name"].startswith("support_policy")
    assert second_payload["source_refs"][0]["chunks"][0]["id"].startswith("file-1#chunk-")
    assert second_payload["source_refs"][0]["chunks"][0]["score"] > 0
    assert second_payload["verification"] == {"passed": True, "reasons": []}


def test_workbench_answer_payload_uses_session_context_for_followups() -> None:
    first_status, first_payload = answer_payload(
        {
            "question": "差旅报销需要在多久内提交？",
            "session_id": "followup-demo-test",
            "files": ["company_handbook.txt"],
            "trace": True,
        }
    )
    second_status, second_payload = answer_payload(
        {
            "question": "那超过 5000 呢？",
            "session_id": "followup-demo-test",
            "files": ["company_handbook.txt"],
            "trace": True,
        }
    )

    assert first_status == 200
    assert "15 个自然日内" in first_payload["answer_object"]["value"]
    assert second_status == 200
    assert "Previous conversation context" in second_payload["agent_question"]
    assert "超过 5000" in second_payload["agent_question"]
    assert "财务经理" in second_payload["answer_object"]["value"]
    assert len(second_payload["conversation"]) == 2
    assert second_payload["verification"] == {"passed": True, "reasons": []}


def test_workbench_answer_payload_rejects_empty_question() -> None:
    status, payload = answer_payload({"question": "  "})

    assert status == 400
    assert payload == {"error": "question is required"}


def test_workbench_answer_payload_returns_verification_diagnostics_on_failure() -> None:
    status, payload = answer_payload(
        {
            "question": "What is 1 / 0?",
            "trace": True,
            "output": "full",
        }
    )

    assert status == 200
    assert payload["verification"]["passed"] is False
    assert payload["verification_diagnostics"]
    assert any(item["code"] in {"tool_error", "unresolved_retry_failure"} for item in payload["verification_diagnostics"])


def test_readiness_report_lists_core_capabilities() -> None:
    report = build_report()

    assert "Gaia Graph Interview Readiness" in report
    assert "Verdict: strong enough for an engineering interview demo" in report
    assert "LangGraph state machine" in report
    assert "Structured tool routing" in report
    assert "Workbench product surface" in report
    assert "Known Risks And Next Steps" in report


def test_readiness_report_can_include_eval_metrics() -> None:
    report = build_report(run_local_eval=True)

    assert "Local eval: 100.00% (20/20)" in report
    assert "Average iterations:" in report
    assert "Average tool-call batches:" in report


def test_readiness_module_cli_prints_report() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "gaia_graph.readiness"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Gaia Graph Interview Readiness" in result.stdout
    assert "Capability Matrix" in result.stdout
