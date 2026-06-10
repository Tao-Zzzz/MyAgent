# Gaia Graph

`gaia_graph` is a small Python project for growing a GAIA-style question answering agent with LangGraph.

This project currently includes the first real LangGraph flow:

- a `src/` based Python package
- a command line entry point
- a deterministic LangGraph workflow
- tests that do not require an API key or network access

Later stages can add model clients, tools, evidence tracking, verification loops, and local evals.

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

## Test

```powershell
python -m pytest
```

## LangGraph Concepts In This Project

- State: `AgentState` in `src/gaia_graph/state.py`. It carries `question`, `plan`, `draft_answer`, `final_answer`, and `logs`.
- Nodes: `planner`, `solver`, and `formatter` in `src/gaia_graph/nodes/`. Each node reads state and returns updates.
- Edges: `src/gaia_graph/graph.py` wires the fixed flow `START -> planner -> solver -> formatter -> END`.

The nodes are deliberately simple rules for now. This keeps tests stable before real LLM calls are introduced.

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
      graph.py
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

The next step is to add a mockable model client:

`MockModelClient` for tests and `OpenAIModelClient` for real model calls.
