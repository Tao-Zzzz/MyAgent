# Gaia Graph

`gaia_graph` is a small Python project for growing a GAIA-style question answering agent with LangGraph.

This project currently includes an evidence-aware LangGraph flow:

- a `src/` based Python package
- a command line entry point
- a deterministic LangGraph workflow
- a mockable model client abstraction
- a structured local tool system
- mock web search and structured evidence records
- tests that do not require an API key or network access

Later stages can add tools, evidence tracking, verification loops, and local evals.

## Install

From this directory:

```powershell
python -m pip install -e ".[dev]"
```

## Run

```powershell
python -m gaia_graph "hello"
```

Or, after installation:

```powershell
gaia-graph "hello"
```

The current output comes from a mock solver node, so it is deterministic and works without an API key.

Mock mode is the default. You can also be explicit:

```powershell
python -m gaia_graph "hello" --mock
```

Show evidence collected from web tools:

```powershell
python -m gaia_graph "Use web search evidence for LangGraph" --show-evidence
```

To use a real OpenAI-compatible model, copy `.env.example` to `.env`, fill in `OPENAI_API_KEY`, and run:

```powershell
python -m gaia_graph "hello" --real --model gpt-4o-mini
```

Do not commit real API keys.

## Test

```powershell
python -m pytest
```

## LangGraph Concepts In This Project

- State: `AgentState` in `src/gaia_graph/state.py`. It carries `question`, `plan`, `draft_answer`, `final_answer`, and `logs`.
- Nodes: `planner`, `tool_router`, `tool_executor`, `researcher`, `solver`, `verifier`, and `formatter` in `src/gaia_graph/nodes/`. Each node reads state and returns updates.
- Edges: `src/gaia_graph/graph.py` wires the fixed flow `START -> planner -> tool_router -> tool_executor -> researcher -> solver -> verifier -> formatter -> END`.
- Model client: `src/gaia_graph/models.py` defines `ModelClient`, `MockModelClient`, and `OpenAIModelClient`. Nodes call the interface, not SDK details.
- Tools: `src/gaia_graph/tools/` defines `ToolCall`, `ToolResult`, and local tools for math, date handling, and text search.
- Evidence: `src/gaia_graph/evidence.py` defines source-backed snippets with `source_type`, `url` or `source_id`, `title`, `snippet`, and `retrieved_at`.

Tests use `MockModelClient`, so they do not require network access or a real API key.

## Tool System

Current local tools:

- `calculator`: safely evaluates simple arithmetic expressions
- `date_tool`: supports weekday lookup, date difference, and year difference
- `text_search`: finds a keyword in a given text
- `web_search`: returns deterministic mock web results for tests and examples
- `web_fetch`: fetches a URL and extracts title plus readable text

The tool router uses deterministic rules for now. Tool calls and tool results are stored as structured data in state rather than being embedded in prompt text.

## Evidence-First Design

Web search and fetch results are converted into `Evidence` objects by the `researcher` node. Answers and evidence stay separate:

- `draft_answer` / `final_answer` contain the answer text
- `evidence` contains source records
- `verifier` checks that evidence-backed questions have evidence and that each evidence item has a URL or source id

The default `web_search` behavior is mock-backed, so tests are stable and do not call the internet.

## Project Layout

```text
gaia_graph/
  pyproject.toml
  .env.example
  README.md
  examples/
  src/
    gaia_graph/
      __init__.py
      __main__.py
      agent.py
      cli.py
      config.py
      graph.py
      models.py
      state.py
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
        local.py
        web.py
  tests/
    test_agent.py
```

## Next Stage

The next step is to add attachment parsing:

TXT and CSV readers first, with a clear placeholder for PDF extraction.
