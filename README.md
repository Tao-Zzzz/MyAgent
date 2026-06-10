# Gaia Graph

`gaia_graph` is a small Python project for growing a GAIA-style question answering agent with LangGraph.

This project currently includes a model-backed LangGraph flow:

- a `src/` based Python package
- a command line entry point
- a deterministic LangGraph workflow
- a mockable model client abstraction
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
- Nodes: `planner`, `solver`, and `formatter` in `src/gaia_graph/nodes/`. Each node reads state and returns updates.
- Edges: `src/gaia_graph/graph.py` wires the fixed flow `START -> planner -> solver -> formatter -> END`.
- Model client: `src/gaia_graph/models.py` defines `ModelClient`, `MockModelClient`, and `OpenAIModelClient`. Nodes call the interface, not SDK details.

Tests use `MockModelClient`, so they do not require network access or a real API key.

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
  tests/
    test_agent.py
```

## Next Stage

The next step is to add structured local tools:

`calculator`, `date_tool`, and `text_search`, then route tool calls through the graph.
