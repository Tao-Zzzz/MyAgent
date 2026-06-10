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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    response = answer_question(args.question, mock=args.mock, model=args.model)
    print(response.answer)
    return 0
