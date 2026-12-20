"""Command-Line Interface (CLI) entrypoint for ``prompt-prism`` / ``prism``.

All subcommand modules use lazy imports inside handlers so ``prompt-prism --version``
and ``prompt-prism verify-cert`` never load ``pandas``, ``numpy``, ``scipy``,
``statsmodels``, or ``matplotlib``.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from .._version import __version__
from .cmd_agent import register_subcommands as _register_agent
from .cmd_certify import register_subcommands as _register_certify
from .cmd_design import register_subcommands as _register_design
from .cmd_diagnose import register_subcommands as _register_diagnose
from .cmd_metrics import register_subcommands as _register_metrics
from .cmd_tests import register_subcommands as _register_tests
from .common import (
    _auto_detect_binary_factors,
    _exit_error,
    _load_tabular,
    _parse_token_costs,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``prompt-prism`` argument parser and register subcommands."""
    parser = argparse.ArgumentParser(
        prog="prompt-prism",
        description=(
            "PromptPrism: Out-of-band Agent Context-Rot auditing (SKILL.md, "
            "CLAUDE.md/AGENTS.md, MCP tools.json) and Single-Turn Prompt Diagnostics, "
            "clause attribution, coverage-aware TOST token pruning, and fail-closed "
            "stability certification using Fractional Factorial DoE."
        ),
    )
    parser.add_argument(
        "--version",
        "-V",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    _register_design(subparsers)
    _register_metrics(subparsers)
    _register_diagnose(subparsers)
    _register_certify(subparsers)
    _register_tests(subparsers)
    _register_agent(subparsers)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Parse CLI arguments and lazily dispatch the selected subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)

    handler = getattr(args, "_handler", None)
    if handler is None:
        parser.print_help(sys.stderr)
        sys.exit(2)

    handler(args)


__all__ = [
    "build_parser",
    "main",
    "_auto_detect_binary_factors",
    "_exit_error",
    "_load_tabular",
    "_parse_token_costs",
]


if __name__ == "__main__":
    main()
