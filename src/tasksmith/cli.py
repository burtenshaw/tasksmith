"""Command-line entry point for ``tasksmith``."""

import argparse
from collections.abc import Sequence

from tasksmith import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tasksmith",
        description="Generate verifiable Harbor coding tasks from pull requests.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0
