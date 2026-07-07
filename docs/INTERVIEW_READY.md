# Interview-Ready Brief

This project is ready for an engineering interview demo when it is presented honestly:

- as a testable GAIA-style agent workbench
- as a structured LangGraph system with verification and observability
- not as a claim of solved general intelligence or full GAIA benchmark coverage

## Elevator Pitch

`gaia_graph` is a local evidence workbench built on LangGraph. It answers questions over small business documents and web evidence, records how the answer was produced, verifies whether the answer used the required sources, and exposes the whole run through CLI, tests, evals, and a browser workbench.

## What Makes It Strong Enough

1. It is a real state machine, not a single prompt.
2. Tools are structured and validated before execution.
3. Answers are separated from evidence and from exact-match eval values.
4. The verifier can reject answers and trigger a retry loop.
5. Verifier failures are structured into categories, severity, and suggested next actions.
6. The repo has deterministic local tests and a local eval set.
7. There is a usable product surface, not only backend code.

## Best Demo Sequence

1. Run the browser workbench:

```powershell
python -m gaia_graph.app --port 8765
```

2. Show deterministic business QA:

```powershell
python -m gaia_graph "Using the policy, which vendor should we recommend?" --file examples/vendor_scores.csv --file examples/vendor_policy.txt --output full
```

3. Show grounded local-document QA:

```powershell
python -m gaia_graph "差旅报销需要在多久内提交？" --file examples/company_handbook.txt --output full
```

4. Show evidence-backed web mode:

```powershell
python -m gaia_graph "Use web search evidence for LangGraph" --show-evidence
```

5. Show the regression story:

```powershell
python -m gaia_graph.eval evals/mini_gaia.jsonl --mock
python -m gaia_graph.readiness --run-eval
```

## Questions You Should Expect

### Why use LangGraph here instead of a plain chain?

Because the project needs explicit state, conditional retry, and inspectable node boundaries. That matters more than raw prompt brevity once you add tools, evidence, and verification.

### Where is the agent logic actually controlled?

In three places:

- graph topology in `src/gaia_graph/graph.py`
- shared state in `src/gaia_graph/state.py`
- node-local policies in `src/gaia_graph/nodes/`

### What makes this safer than free-form tool calling?

The router emits `ToolCall` objects, model-selected tools pass through a whitelist and argument sanitizer, the executor captures failures structurally, and the verifier can reject unsupported outputs.

### What proof do you have that the behavior is stable?

The project defaults to mock mode, the test suite runs without network or API keys, and the local eval set gives exact-match regression evidence over supported capabilities.

### What happens when the agent is wrong or under-grounded?

It does not only return a flat error string. The verifier records structured diagnostics that classify the failure, explain what was missing, and suggest the next corrective action. That makes the system easier to debug and easier to extend safely.

### What are the main weaknesses?

- Live web retrieval is still lightweight.
- PDF support is not full OCR/document intelligence.
- The verifier checks consistency and grounding, not full factual truth.
- The reasoning loop is targeted and bounded rather than fully general.

## Honest Positioning

The strongest version of this project is: a small but complete agent system with product surface, tests, evals, traceability, and credible growth path. That is a solid interview story because it shows engineering judgment, not because it pretends to solve everything.
