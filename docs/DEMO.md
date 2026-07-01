# Evidence Workbench Demo Script

This script is the interview walkthrough for `gaia_graph`. The product scenario is a local vendor-evaluation workbench: an analyst asks questions over a supplier scorecard and can inspect the answer, parsed files, evidence, verification status, and trace.

## 1. Policy-Based Vendor Recommendation

Browser setup:

```powershell
python -m gaia_graph.app --port 8765
```

Open `http://127.0.0.1:8765`. The workbench starts on the vendor scorecard scenario and shows answer metadata, parsed file records, evidence, and trace without using the terminal.

Command:

```powershell
python -m gaia_graph "Using the policy, which vendor should we recommend?" --file examples/vendor_scores.csv --file examples/vendor_policy.txt --output full
```

Expected answer:

```text
Answer: Fabrikam Metrics (87)
Confidence: 0.90
Explanation: Answer based on parsed files: Fabrikam Metrics (87). Rationale: Policy requires security_score at least 85; Fabrikam Metrics qualifies with security_score 92, total_score 87, support_score 89; Excluded: Contoso Insight security_score 79 below 85. Source: CSV file with 3 data row(s) and 6 column(s); Text file with 269 characters
```

What to explain:

- `tool_router` sees the CSV and policy attachments and selects file readers.
- `tool_executor` parses the scorecard and policy into structured `ToolResult.data`.
- `researcher` converts those results into `ParsedFile` records.
- `solver` applies the policy threshold: only vendors with `security_score >= 85` are eligible.
- Contoso has the raw highest `total_score`, but is excluded by the policy; Fabrikam is recommended.
- `formatter` extracts the concise answer value for exact-match evals.

## 2. CSV Aggregate Question

Command:

```powershell
python -m gaia_graph "What is the average total score?" --file examples/vendor_scores.csv
```

Expected answer:

```text
86
```

What to explain:

- This is deterministic table QA, not an LLM guess.
- The numeric column is inferred from the CSV header and values.
- The same path is covered by `vendor-002` in `evals/mini_gaia.jsonl`.

## 3. PDF Content Question

Command:

```powershell
python -m gaia_graph "What answer is in the attached PDF?" --file examples/sample.pdf --output full
```

Expected answer:

```text
Answer: 42
Confidence: 0.90
Explanation: Answer based on parsed files: 42. Source: PDF file with 23 extracted characters
```

What to explain:

- The PDF support is intentionally lightweight.
- It extracts readable text from simple PDF streams without adding a PDF dependency.
- The README and architecture doc explicitly avoid claiming full PDF/OCR support.

## 4. Evidence Path With Mock Search

Command:

```powershell
python -m gaia_graph "Use web search evidence for LangGraph" --show-evidence
```

Expected behavior:

- The answer comes from a deterministic mock search result.
- The evidence section shows a source-like URL.
- This keeps tests stable and independent from network access.

## 5. Optional Live Search

Command:

```powershell
python -m gaia_graph "Use web search evidence for LangGraph" --show-evidence --real-search
```

What to explain:

- `--real-search` switches `web_search` from deterministic mock data to DuckDuckGo's HTML endpoint.
- It uses only the Python standard library.
- Live search is intentionally opt-in because network results are unstable and should not be required in tests.
- If the network blocks or times out, the verifier records the live-search failure and avoids repeatedly retrying the same request.

## 6. Trace

Command:

```powershell
python -m gaia_graph "Using the policy, which vendor should we recommend?" --file examples/vendor_scores.csv --file examples/vendor_policy.txt --trace
```

What to explain:

- Trace events show node entry, node exit, and tool calls.
- This is useful for debugging failed eval samples.
- The trace is structured JSON, so future tooling can summarize it.

## 7. Eval

Command:

```powershell
python -m gaia_graph.eval evals/mini_gaia.jsonl --mock
```

Expected result:

```text
accuracy: 100.00% (20/20)
```

What to explain:

- The eval is small, but it is a real regression suite.
- It covers math, dates, text search, CSV QA, vendor scorecard QA, PDF QA, mock web evidence, and restricted Python evaluation.
- The project is honest about what this does not prove: it is not full GAIA benchmark performance.

## Design Tradeoffs To Mention

- Mock search is default so CI and local tests are deterministic.
- Live search exists, but it is opt-in because web output changes.
- CSV/PDF QA is deterministic and narrow rather than pretending to solve every document question.
- The verifier is currently a consistency checker, not a factual judge.
- The project is designed for inspectability: small nodes, explicit state, structured tools, trace, and eval.
