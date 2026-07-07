"""Interview readiness report for Gaia Graph."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from collections.abc import Iterable
from pathlib import Path

from gaia_graph.eval import run_eval


@dataclass(frozen=True)
class Capability:
    """A concrete agent capability that can be demonstrated and defended."""

    name: str
    proof: str
    demo: str
    interview_point: str


@dataclass(frozen=True)
class Risk:
    """A known limitation with a credible follow-up plan."""

    area: str
    current_limit: str
    next_step: str


CAPABILITIES: tuple[Capability, ...] = (
    Capability(
        name="LangGraph state machine",
        proof="planner -> tool_router -> tool_executor -> researcher -> solver -> verifier -> formatter, with a conditional retry edge after verifier.",
        demo='python -m gaia_graph "What is 2 + 3 * 4?" --trace',
        interview_point="This is an inspectable workflow, not a single prompt hidden behind a chat endpoint.",
    ),
    Capability(
        name="Structured tool routing",
        proof="ToolCall and ToolResult objects carry selected tool names, validated arguments, success flags, data, and errors.",
        demo='python -m gaia_graph "What is the square root of 16?"',
        interview_point="Known cases use deterministic rules; model-proposed tools are accepted only through a whitelist.",
    ),
    Capability(
        name="Local document QA",
        proof="TXT, CSV, and lightweight PDF parsers feed ParsedFile records before the solver answers.",
        demo='python -m gaia_graph "Using the policy, which vendor should we recommend?" --file examples/vendor_scores.csv --file examples/vendor_policy.txt --output full',
        interview_point="The vendor demo shows business logic over a scorecard and policy document, not a generic summary.",
    ),
    Capability(
        name="Grounded local answers",
        proof="Text/PDF answers include GroundingClaim records with source_ref, source_path, source_text, and retrieval score.",
        demo='python -m gaia_graph "差旅报销需要在多久内提交？" --file examples/company_handbook.txt --output full',
        interview_point="The verifier checks that the answer cites a retrieved chunk and that the claim is present in source text.",
    ),
    Capability(
        name="Evidence-first web path",
        proof="web_search and web_fetch results become Evidence records separate from answer text.",
        demo='python -m gaia_graph "Use web search evidence for LangGraph" --show-evidence',
        interview_point="Mock search is the default for repeatable tests; live search is opt-in because the web changes.",
    ),
    Capability(
        name="Verifier retry loop",
        proof="Verifier writes verifier_passed, failure_reasons, and iteration; LangGraph routes failed runs back to tool_router until max_iterations.",
        demo='python -m gaia_graph "What is 1 / 0?" --max-iterations 1 --output full',
        interview_point="Failures are part of state and final output instead of crashing or silently pretending success.",
    ),
    Capability(
        name="Structured verifier diagnostics",
        proof="Failed verification produces diagnostics with code, category, severity, message, and suggested_action.",
        demo='python -m gaia_graph "What is 1 / 0?" --max-iterations 1 --output json',
        interview_point="This gives the interviewer a clear failure-analysis story instead of a flat error string.",
    ),
    Capability(
        name="Exact-match answer object",
        proof="Answer.value is separated from explanation, evidence_ids, confidence, unit, and failure_reasons.",
        demo='python -m gaia_graph "What is the average total score?" --file examples/vendor_scores.csv --output json',
        interview_point="This makes the agent suitable for GAIA-style regression scoring while preserving debugging context.",
    ),
    Capability(
        name="Local regression eval",
        proof="evals/mini_gaia.jsonl covers math, date, text search, CSV, vendor policy, PDF, mock web evidence, and Python evaluation.",
        demo="python -m gaia_graph.eval evals/mini_gaia.jsonl --mock",
        interview_point="The project can be judged by a repeatable benchmark instead of one happy-path demo.",
    ),
    Capability(
        name="Workbench product surface",
        proof="The local HTTP workbench supports example files, uploads, named knowledge bases, follow-up context, source refs, and trace display.",
        demo="python -m gaia_graph.app --port 8765",
        interview_point="This turns the agent into an inspectable product workflow an interviewer can operate in a browser.",
    ),
)


RISKS: tuple[Risk, ...] = (
    Risk(
        area="General reasoning",
        current_limit="The solver handles targeted GAIA-style cases rather than open-ended multi-hop reasoning.",
        next_step="Add a decision loop with explicit observe/decide/act/revise steps and eval samples for each failure class.",
    ),
    Risk(
        area="Web retrieval",
        current_limit="Live search uses a lightweight DuckDuckGo HTML adapter and can vary with network conditions.",
        next_step="Introduce a production search adapter, source ranking, retries, deduplication, and cached test fixtures.",
    ),
    Risk(
        area="Document parsing",
        current_limit="PDF extraction is lightweight and does not cover OCR, scans, or complex layouts.",
        next_step="Add optional PDF/OCR dependencies behind feature flags while keeping the no-key mock path testable.",
    ),
    Risk(
        area="Verifier depth",
        current_limit="The verifier checks consistency, grounding, and tool usage, but it is not a full factual judge.",
        next_step="Make verifier failures more diagnostic and add targeted re-query actions for missing or conflicting evidence.",
    ),
    Risk(
        area="Enterprise readiness",
        current_limit="The workbench is local and does not include authentication, authorization, tenancy, or audit storage.",
        next_step="Add per-knowledge-base access control, durable run logs, and a deployment boundary before real enterprise use.",
    ),
)


def build_report(*, run_local_eval: bool = False, eval_path: str | Path = "evals/mini_gaia.jsonl") -> str:
    """Build a concise interview readiness report."""

    lines = [
        "# Gaia Graph Interview Readiness",
        "",
        "Verdict: strong enough for an engineering interview demo if presented as a testable GAIA-style agent workbench, not as a complete GAIA benchmark solver.",
        "",
        "## Capability Matrix",
        "",
        "| Capability | Proof in this repo | Demo command | Interview point |",
        "| --- | --- | --- | --- |",
    ]
    for capability in CAPABILITIES:
        lines.append(
            f"| {capability.name} | {capability.proof} | `{capability.demo}` | {capability.interview_point} |"
        )

    lines.extend(
        [
            "",
            "## Eval Evidence",
            "",
        ]
    )
    if run_local_eval:
        results, accuracy = run_eval(eval_path, mock=True)
        passed = sum(1 for result in results if result.correct)
        lines.append(f"- Local eval: {accuracy:.2%} ({passed}/{len(results)})")
        lines.append(
            f"- Average iterations: {_average(result.iteration_count for result in results):.2f}"
        )
        lines.append(
            f"- Average tool-call batches: {_average(result.tool_call_count for result in results):.2f}"
        )
    else:
        lines.append("- Run `python -m gaia_graph.eval evals/mini_gaia.jsonl --mock` for deterministic local evidence.")
    lines.append("- Run `python -m pytest` for the full no-network regression suite.")

    lines.extend(
        [
            "",
            "## Recommended Interview Story",
            "",
            "1. Start with the product framing: an inspectable local evidence workbench for vendor or policy QA.",
            "2. Show the graph trace so the interviewer sees the agent loop and state transitions.",
            "3. Demonstrate one deterministic tool answer, one document-grounded answer, and one eval run.",
            "4. Explain the verifier and failure behavior before discussing limitations.",
            "5. Close with the roadmap below; it shows judgment instead of overclaiming.",
            "",
            "## Known Risks And Next Steps",
            "",
            "| Area | Current limit | Next step |",
            "| --- | --- | --- |",
        ]
    )
    for risk in RISKS:
        lines.append(f"| {risk.area} | {risk.current_limit} | {risk.next_step} |")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gaia_graph.readiness",
        description="Print an interview readiness report for Gaia Graph.",
    )
    parser.add_argument(
        "--run-eval",
        action="store_true",
        help="Run the local mock eval and include its metrics in the report.",
    )
    parser.add_argument(
        "--eval-path",
        default="evals/mini_gaia.jsonl",
        help="Eval JSONL path used with --run-eval.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(build_report(run_local_eval=args.run_eval, eval_path=args.eval_path))
    return 0


def _average(values: Iterable[float]) -> float:
    materialized = list(values)
    if not materialized:
        return 0.0
    return sum(materialized) / len(materialized)


if __name__ == "__main__":
    raise SystemExit(main())
