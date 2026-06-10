# Gaia Graph

`gaia_graph` is a small Python project for growing a GAIA-style question answering agent with LangGraph.

This first stage creates the minimum runnable skeleton:

- a `src/` based Python package
- a command line entry point
- a simple placeholder agent function
- tests that do not require an API key or network access

Later stages can replace the placeholder function with a real LangGraph state graph, tools, evidence tracking, verification loops, and local evals.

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

The current output is a placeholder answer. It proves the project layout, package import path, and CLI are working before more complex agent logic is added.

## Test

```powershell
python -m pytest
```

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
  tests/
    test_agent.py
```

## Next Stage

The next step is to add the first real LangGraph flow:

`planner -> solver -> formatter`
