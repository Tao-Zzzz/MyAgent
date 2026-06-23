"""Command line interface for Gaia Graph."""

from __future__ import annotations

import argparse

from gaia_graph.agent import answer_question


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gaia_graph",
        description="Run the Gaia Graph agent.",
    )
    parser.add_argument("question", help="Question text to answer.")
    parser.add_argument(
        "--mock",
        action="store_true",
        default=True,
        help="Use the deterministic mock model client. This is the default.",
    )
    parser.add_argument(
        "--real",
        action="store_false",
        dest="mock",
        help="Use the OpenAI-compatible model client configured by .env.",
    )
    parser.add_argument("--model", help="Model name to use.")
    parser.add_argument(
        "--file",
        action="append",
        default=[],
        dest="files",
        help="Attach a TXT, CSV, or PDF file. Can be used multiple times.",
    )
    parser.add_argument(
        "--show-evidence",
        action="store_true",
        help="Print collected evidence summaries after the answer.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=2,
        help="Maximum verifier retry iterations before formatting a failed answer.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    response = answer_question(
        args.question,
        mock=args.mock,
        model=args.model,
        files=args.files,
        workspace=".",
        max_iterations=args.max_iterations,
    )
    print(response.answer)
    if args.show_evidence and response.evidence:
        print()
        print("Evidence:")
        for index, item in enumerate(response.evidence, start=1):
            reference = item.reference or "unknown source"
            print(f"{index}. {item.title} ({reference})")
            print(f"   {item.snippet}")
    return 0
