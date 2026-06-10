"""Command line interface for Gaia Graph."""

from __future__ import annotations

import argparse

from gaia_graph.agent import answer_question


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gaia_graph",
        description="Run the Gaia Graph placeholder agent.",
    )
    parser.add_argument("question", help="Question text to answer.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    response = answer_question(args.question)
    print(response.answer)
    return 0
