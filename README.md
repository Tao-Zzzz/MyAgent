# Gaia Graph

`gaia_graph` is a small Python project for growing a GAIA-style question answering agent with LangGraph.

This project currently includes a tool-aware LangGraph flow:

- a `src/` based Python package
- a command line entry point
- a deterministic LangGraph workflow
- a mockable model client abstraction
- a structured local tool system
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
- Nodes: `planner`, `tool_router`, `tool_executor`, `solver`, `verifier`, and `formatter` in `src/gaia_graph/nodes/`. Each node reads state and returns updates.
- Edges: `src/gaia_graph/graph.py` wires the fixed flow `START -> planner -> tool_router -> tool_executor -> solver -> verifier -> formatter -> END`.
- Model client: `src/gaia_graph/models.py` defines `ModelClient`, `MockModelClient`, and `OpenAIModelClient`. Nodes call the interface, not SDK details.
- Tools: `src/gaia_graph/tools/` defines `ToolCall`, `ToolResult`, and local tools for math, date handling, and text search.

Tests use `MockModelClient`, so they do not require network access or a real API key.

## Tool System

Current local tools:

- `calculator`: safely evaluates simple arithmetic expressions
- `date_tool`: supports weekday lookup, date difference, and year difference
- `text_search`: finds a keyword in a given text

The tool router uses deterministic rules for now. Tool calls and tool results are stored as structured data in state rather than being embedded in prompt text.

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
        solver.py
        tool_executor.py
        tool_router.py
        verifier.py
      tools/
        __init__.py
        base.py
        local.py
  tests/
    test_agent.py
```

## Next Stage

The next step is to add evidence-aware web tooling:

`web_search`, `web_fetch`, and structured evidence records.
