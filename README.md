# Evidence Workbench

`gaia_graph` is a local vendor-evaluation QA workbench built with LangGraph. It lets an analyst ask questions over a supplier scorecard and supporting documents, then inspect the answer, parsed files, evidence records, verification result, and execution trace.

The concrete product scenario is vendor shortlisting: upload a small scorecard CSV, ask which supplier leads on a metric, verify how the answer was produced, and keep the run deterministic enough to regression test.

## Quick Demo

Start the local workbench:

```powershell
python -m gaia_graph.app --port 8765
```

Open `http://127.0.0.1:8765` and run the built-in CSV/PDF examples with answer, evidence, parsed file records, and trace shown in one screen.

Ask for a policy-based recommendation using the scorecard and policy note:

```powershell
python -m gaia_graph "Using the policy, which vendor should we recommend?" --file examples/vendor_scores.csv --file examples/vendor_policy.txt
# Fabrikam Metrics (87)
```

Ask for the raw top score separately:

```powershell
python -m gaia_graph "Which vendor has the highest total score?" --file examples/vendor_scores.csv
# Contoso Insight
```

Ask for an aggregate:

```powershell
python -m gaia_graph "What is the average total score?" --file examples/vendor_scores.csv
# 86
```

Show the full structured answer:

```powershell
python -m gaia_graph "Using the policy, which vendor should we recommend?" --file examples/vendor_scores.csv --file examples/vendor_policy.txt --output full
```

Run the local regression benchmark:

```powershell
python -m gaia_graph.eval evals/mini_gaia.jsonl --mock
# accuracy: 100.00% (20/20)
```

Print the interview-readiness report:

```powershell
python -m gaia_graph.readiness --run-eval
```

This project currently includes an evidence-aware LangGraph flow:

- a `src/` based Python package
- a command line entry point
- a deterministic LangGraph workflow
- a mockable model client abstraction
- a structured local tool system
- hybrid tool routing with deterministic rules plus model-proposed JSON tool calls behind a whitelist
- mock web search and structured evidence records
- TXT/CSV attachment question answering with lightweight PDF text extraction
- grounded local-source claims that bind text answers to retrieved chunk ids
- a realistic vendor scorecard demo under `examples/vendor_scores.csv`
- optional live DuckDuckGo HTML search via `--real-search`
- a restricted Python expression tool for deterministic local computation
- a verifier retry loop built with LangGraph conditional edges
- structured verifier diagnostics with suggested next actions
- a small local GAIA-style eval runner
- structured execution tracing with optional JSON output
- structured exact-match answer formatting with concise, full, and JSON modes
- tests that do not require an API key or network access

For interview prep, start with [docs/INTERVIEW_READY.md](docs/INTERVIEW_READY.md) and [docs/INTERVIEW_DEMO.md](docs/INTERVIEW_DEMO.md). The readiness report from `python -m gaia_graph.readiness` summarizes strengths, proof points, demo commands, and honest limitations.

## Install

From this directory:

```powershell
python -m pip install -e ".[dev]"
```

## Run

Run the browser workbench:

```powershell
python -m gaia_graph.app --port 8765
```

The workbench exposes a small local JSON API at `/api/answer` and a single-page UI for trying the included example files.

```powershell
python -m gaia_graph "Using the policy, which vendor should we recommend?" --file examples/vendor_scores.csv --file examples/vendor_policy.txt
```

Or, after installation:

```powershell
gaia-graph "Using the policy, which vendor should we recommend?" --file examples/vendor_scores.csv --file examples/vendor_policy.txt
```

Mock mode is the default, so the local demos and tests are deterministic and work without an API key.

You can also be explicit:

```powershell
python -m gaia_graph "Using the policy, which vendor should we recommend?" --file examples/vendor_scores.csv --file examples/vendor_policy.txt --mock
```

Limit verifier retries:

```powershell
python -m gaia_graph "What is 1 / 0?" --max-iterations 1
```

Print or write a structured trace:

```powershell
python -m gaia_graph "What is 2 + 3 * 4?" --trace
python -m gaia_graph "What is 2 + 3 * 4?" --trace-file traces/math.json
```

Show evidence collected from web tools:

```powershell
python -m gaia_graph "Use web search evidence for LangGraph" --show-evidence
python -m gaia_graph "Use web search evidence for LangGraph" --show-evidence --real-search
```

`--real-search` is intentionally opt-in. It uses DuckDuckGo's HTML endpoint and can fail or vary with network conditions; the default mock path is what tests and evals use.

Choose the final answer rendering mode:

```powershell
python -m gaia_graph "What is 2 + 3 * 4?" --output concise
python -m gaia_graph "What is 2 + 3 * 4?" --output full
python -m gaia_graph "What is 2 + 3 * 4?" --output json
```

`concise` prints only the normalized answer value, which is the safest mode for exact-match evals. `full` prints the value plus explanation, confidence, evidence ids, and failure reasons. `json` prints the structured answer object.

Attach a local TXT, CSV, or PDF file:

```powershell
python -m gaia_graph "Summarize the attached CSV" --file examples/people.csv
python -m gaia_graph "Using the policy, which vendor should we recommend?" --file examples/vendor_scores.csv --file examples/vendor_policy.txt
python -m gaia_graph "Which vendor has the highest total score?" --file examples/vendor_scores.csv
python -m gaia_graph "What is the average total score?" --file examples/vendor_scores.csv
python -m gaia_graph "Who has the highest score?" --file examples/people.csv
python -m gaia_graph "What is the average score?" --file examples/people.csv
python -m gaia_graph "How many people are in the CSV?" --file examples/people.csv
python -m gaia_graph "Summarize the attached text file" --file examples/hello.txt
python -m gaia_graph "Summarize the attached PDF" --file examples/sample.pdf
python -m gaia_graph "What answer is in the attached PDF?" --file examples/sample.pdf
```

`--file` can be passed multiple times. File paths are limited to the configured workspace, so the agent does not read arbitrary files outside the project boundary.

Run a restricted Python expression:

```powershell
python -m gaia_graph "Run Python: sum([2, 4, 6])"
```

The Python tool supports expressions with literals, arithmetic, comparisons, simple containers, selected safe functions such as `sum` and `len`, and the `math` module. It does not execute statements, imports, file access, network calls, or private attributes.

To use a real OpenAI-compatible model, copy `.env.example` to `.env`, fill in `OPENAI_API_KEY`, and run:

```powershell
python -m gaia_graph "hello" --real --model gpt-4o-mini
```

Do not commit real API keys.

## Test

```powershell
python -m pytest
```

Run the local mini eval:

```powershell
python -m gaia_graph.eval evals/mini_gaia.jsonl --mock
```

Generate the interview summary with live local metrics:

```powershell
python -m gaia_graph.readiness --run-eval
```

The eval command prints accuracy, average iterations, average tool call count, per-sample pass/fail status, expected answer, actual answer, failure reasons, and tool call count.

## LangGraph Concepts In This Project

- State: `AgentState` in `src/gaia_graph/state.py`. It carries `question`, `plan`, `draft_answer`, `final_answer`, `logs`, `iteration`, `max_iterations`, `verifier_passed`, and `failure_reasons`.
- Attachments: `Attachment` and `ParsedFile` in `src/gaia_graph/attachments.py` represent user-provided files and parsed file summaries.
- Nodes: `planner`, `tool_router`, `tool_executor`, `researcher`, `solver`, `verifier`, and `formatter` in `src/gaia_graph/nodes/`. Each node reads state and returns updates.
- Edges: `src/gaia_graph/graph.py` wires `START -> planner -> tool_router -> tool_executor -> researcher -> solver -> verifier`, then a conditional edge sends passing runs to `formatter` and failing runs back to `tool_router` until `max_iterations` is reached.
- Model client: `src/gaia_graph/models.py` defines `ModelClient`, `MockModelClient`, and `OpenAIModelClient`. Nodes call the interface, not SDK details.
- Tools: `src/gaia_graph/tools/` defines `ToolCall`, `ToolResult`, and local tools for math, date handling, and text search.
- Evidence: `src/gaia_graph/evidence.py` defines source-backed snippets with `source_type`, `url` or `source_id`, `title`, `snippet`, and `retrieved_at`.
- Answer formatting: `src/gaia_graph/answer.py` defines `Answer` with `value`, `confidence`, `unit`, `explanation`, `evidence_ids`, and `failure_reasons`. The formatter writes this object and renders the requested output mode.
- Tracing: `src/gaia_graph/tracing.py` defines `TraceEvent` records with `node`, `event_type`, `message`, `timestamp`, and `data`.

Tests use `MockModelClient`, so they do not require network access or a real API key.

## Tool System

Current local tools:

- `calculator`: safely evaluates simple arithmetic expressions
- `date_tool`: supports weekday lookup, date difference, and year difference
- `text_search`: finds a keyword in a given text
- `web_search`: returns deterministic mock web results for tests and examples
- `web_fetch`: fetches a URL and extracts title plus readable text, preferring `main`/`article` content and skipping common page chrome
- `read_text_file`: reads UTF-8 TXT files inside the workspace
- `read_csv_file`: reads CSV files and reports row/column counts
- `summarize_table`: returns a small table shape summary
- `pdf_extract_text`: extracts readable text from simple uncompressed or zlib-compressed PDF streams without an extra dependency
- `python_eval`: evaluates a restricted Python expression for local computation

The tool router uses deterministic rules for stable known cases, then falls back to model-proposed JSON tool calls when no rule matches. Model-selected calls are parsed through a whitelist in `src/gaia_graph/tool_selection.py`, so the executor only receives known tool names and validated arguments. On verifier retry, the router gives the model previous tool results and failure reasons so it can revise the next action instead of blindly repeating the first call. Tool calls and tool results are stored as structured data in state rather than being embedded in prompt text.

## Attachment Handling

The CLI accepts one or more `--file` arguments. The router selects a parser by file extension:

- `.txt` -> `read_text_file`
- `.csv` -> `read_csv_file`
- `.pdf` -> `pdf_extract_text`

Parsed TXT/CSV/PDF files are stored separately in `state["parsed_files"]`. The solver can produce a file-backed draft answer from those summaries, and the verifier checks that parsed file summaries are reflected in the answer. PDF support is intentionally lightweight: it works for simple text-bearing PDFs but is not a replacement for a full parser such as a future optional PDF dependency.

## Verification Loop

The graph uses a LangGraph conditional edge after `verifier`:

```mermaid
flowchart TD
    START --> planner
    planner --> tool_router
    tool_router --> tool_executor
    tool_executor --> researcher
    researcher --> solver
    solver --> verifier
    verifier -- passed --> formatter
    verifier -- failed and below max_iterations --> tool_router
    verifier -- failed at max_iterations --> formatter
    formatter --> END
```

`verifier` increments `iteration`, writes `verifier_passed`, and records `failure_reasons`. If verification still fails at `max_iterations`, `formatter` returns the best available answer plus the failure reasons.

## Tracing

Enable tracing with `--trace` or `--trace-file`. The graph records structured JSON events for:

- node entry
- node exit
- tool calls, including tool name, argument summary, success flag, elapsed milliseconds, and error

Trace data is stored in `state["trace"]` and returned on `AgentResponse.trace`, so tests and future tooling can inspect the full execution path without scraping console logs.

## Local Evals

`evals/mini_gaia.jsonl` contains deterministic GAIA-style samples with:

- `id`
- `question`
- `expected_answer`
- `category`
- `attachments`
- `notes`

The current mini eval covers simple math, date reasoning, text search, CSV/TXT/PDF attachments, CSV aggregate QA, restricted Python evaluation, and mock web evidence. Scoring uses normalized exact match: trim, lowercase, and collapse repeated whitespace.

## Exact-Match Answer Formatting

GAIA-style tasks are often graded by exact match, so the project separates the answer value from explanatory text. The formatter produces an `Answer` object:

- `value`: normalized concise answer used by evals
- `confidence`: lightweight confidence score from verifier status
- `unit`: inferred unit for simple date-difference answers
- `explanation`: the draft answer with supporting context
- `evidence_ids`: URLs or source ids for evidence-backed answers
- `failure_reasons`: verifier failure reasons when the graph cannot pass
- `diagnostics`: structured verifier diagnostics with category, severity, message, and suggested action

Normalization currently removes extra whitespace, converts whole-date strings such as `January 1, 2024` to `2024-01-01`, removes numeric thousands separators, and converts integer-like decimals such as `2.0` to `2`.

The eval runner compares `Answer.value`, not the full explanation, so adding helpful debugging context does not break exact-match scoring.

## Evidence-First Design

Web search and fetch results are converted into `Evidence` objects by the `researcher` node. Answers and evidence stay separate:

- `draft_answer` / `final_answer` contain the answer text
- `evidence` contains source records
- `grounding` contains local document claims with `source_ref`, `source_path`, `source_text`, and retrieval score
- `verifier` checks that evidence-backed questions have evidence and that each evidence item has a URL or source id
- `verifier` also checks grounded local file answers cite the retrieved chunk and keep the claim text supported by the source text

The default `web_search` behavior is mock-backed, so tests are stable and do not call the internet.

## Project Layout

```text
gaia_graph/
  pyproject.toml
  .env.example
  README.md
  docs/
    ARCHITECTURE.md
    DEMO.md
    INTERVIEW_DEMO.md
    INTERVIEW_READY.md
  evals/
    mini_gaia.jsonl
  examples/
  src/
    gaia_graph/
      __init__.py
      __main__.py
      agent.py
      app.py
      cli.py
      config.py
      graph.py
      eval.py
      readiness.py
      answer.py
      models.py
      state.py
      tracing.py
      attachments.py
      nodes/
        __init__.py
        formatter.py
        planner.py
        researcher.py
        solver.py
        tool_executor.py
        tool_router.py
        verifier.py
      tools/
        __init__.py
        base.py
        files.py
        local.py
        web.py
  tests/
    test_agent.py
```

## Roadmap

The next useful improvements are not more mock demos. The highest-value next steps are:

- replace mock web search with a real search adapter while keeping deterministic tests
- harden live search with source ranking, retries, and better snippets
- add stronger CSV/table question answering beyond simple aggregates
- add a richer verifier that explains which evidence or file result is missing
- add a trace summary command for inspecting failed eval samples
