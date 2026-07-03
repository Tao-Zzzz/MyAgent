"""Local GAIA-style evaluation runner."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gaia_graph.agent import answer_question
from gaia_graph.answer import normalize_for_exact_match


@dataclass(frozen=True)
class EvalSample:
    id: str
    question: str
    expected_answer: str
    category: str
    attachments: list[str]
    notes: str


@dataclass(frozen=True)
class EvalResult:
    sample: EvalSample
    actual_answer: str
    correct: bool
    failure_reasons: list[str]
    tool_call_count: int
    iteration_count: int


def normalize_answer(value: str) -> str:
    """Normalize strings for simple exact-match scoring."""

    return normalize_for_exact_match(value)


def load_samples(path: str | Path) -> list[EvalSample]:
    """Load JSONL eval samples."""

    sample_path = _resolve_eval_path(path)
    samples: list[EvalSample] = []
    with sample_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            data = json.loads(stripped)
            samples.append(_sample_from_data(data, line_number))
    return samples


def run_eval(
    path: str | Path,
    *,
    mock: bool = True,
    model: str | None = None,
    max_iterations: int = 2,
    workspace: str | None = None,
    hybrid_retrieval: bool = False,
) -> tuple[list[EvalResult], float]:
    """Run all eval samples and return results plus accuracy."""

    sample_path = Path(path)
    resolved_sample_path = _resolve_eval_path(sample_path)
    active_workspace = workspace or str(resolved_sample_path.parent.parent)
    results: list[EvalResult] = []
    for sample in load_samples(resolved_sample_path):
        response = answer_question(
            sample.question,
            mock=mock,
            model=model,
            files=sample.attachments,
            workspace=active_workspace,
            max_iterations=max_iterations,
            hybrid_retrieval=hybrid_retrieval,
            output="concise",
        )
        actual_value = response.answer_object.value
        correct = normalize_answer(actual_value) == normalize_answer(sample.expected_answer)
        tool_call_count = sum(1 for log in response.logs if log.startswith("tool_executor:"))
        failure_reasons = [] if correct else response.failure_reasons or ["exact match failed"]
        results.append(
            EvalResult(
                sample=sample,
                actual_answer=actual_value,
                correct=correct,
                failure_reasons=failure_reasons,
                tool_call_count=tool_call_count,
                iteration_count=response.iteration,
            )
        )
    accuracy = _accuracy(results)
    return results, accuracy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gaia_graph.eval", description="Run local GAIA-style evals.")
    parser.add_argument("path", help="Path to a JSONL eval file.")
    parser.add_argument("--mock", action="store_true", default=True, help="Use mock model mode. This is the default.")
    parser.add_argument("--real", action="store_false", dest="mock", help="Use the configured real model client.")
    parser.add_argument("--model", help="Model name to use.")
    parser.add_argument("--max-iterations", type=int, default=2, help="Maximum verifier iterations per sample.")
    parser.add_argument(
        "--hybrid-retrieval",
        action="store_true",
        help="Enable optional embedding-assisted retrieval for local text/PDF questions when API settings are available.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results, accuracy = run_eval(
        args.path,
        mock=args.mock,
        model=args.model,
        max_iterations=args.max_iterations,
        hybrid_retrieval=args.hybrid_retrieval,
    )
    print(f"accuracy: {accuracy:.2%} ({sum(result.correct for result in results)}/{len(results)})")
    print(f"average_iterations: {_average_iterations(results):.2f}")
    print(f"average_tool_call_count: {_average_tool_call_count(results):.2f}")
    for result in results:
        status = "PASS" if result.correct else "FAIL"
        print(f"{status} {result.sample.id} [{result.sample.category}]")
        print(f"  expected: {result.sample.expected_answer}")
        print(f"  actual:   {result.actual_answer}")
        print(f"  iteration_count: {result.iteration_count}")
        print(f"  tool_call_count: {result.tool_call_count}")
        if result.failure_reasons:
            print(f"  failure_reasons: {'; '.join(result.failure_reasons)}")
    return 0 if all(result.correct for result in results) else 1


def _sample_from_data(data: dict[str, Any], line_number: int) -> EvalSample:
    required = ("id", "question", "expected_answer", "category", "attachments", "notes")
    missing = [field for field in required if field not in data]
    if missing:
        raise ValueError(f"line {line_number} missing required field(s): {', '.join(missing)}")
    attachments = data["attachments"]
    if not isinstance(attachments, list):
        raise ValueError(f"line {line_number} attachments must be a list")
    return EvalSample(
        id=str(data["id"]),
        question=str(data["question"]),
        expected_answer=str(data["expected_answer"]),
        category=str(data["category"]),
        attachments=[str(item) for item in attachments],
        notes=str(data["notes"]),
    )


def _accuracy(results: list[EvalResult]) -> float:
    if not results:
        return 0.0
    return sum(1 for result in results if result.correct) / len(results)


def _average_iterations(results: list[EvalResult]) -> float:
    if not results:
        return 0.0
    return sum(result.iteration_count for result in results) / len(results)


def _average_tool_call_count(results: list[EvalResult]) -> float:
    if not results:
        return 0.0
    return sum(result.tool_call_count for result in results) / len(results)


def _resolve_eval_path(path: str | Path) -> Path:
    sample_path = Path(path)
    if sample_path.is_file():
        return sample_path
    if not sample_path.is_absolute():
        project_path = _project_root() / sample_path
        if project_path.is_file():
            return project_path
    return sample_path


def _project_root() -> Path:
    return Path(__file__).absolute().parents[2]


if __name__ == "__main__":
    raise SystemExit(main())
