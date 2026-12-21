"""Command-Line Interface (CLI) entrypoint for ``prompt-prism`` / ``prism``.

All subcommand modules use lazy imports inside handlers so ``prompt-prism --version``
and ``prompt-prism verify-cert`` never load ``pandas``, ``numpy``, ``scipy``,
or ``matplotlib``.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from .._version import __version__
from ..core.exit_codes import ExitCode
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

EXIT_CODE_EPILOG: str = (
    "Unified Exit Codes (prompt_prism.core.exit_codes.ExitCode):\n"
    "  0  OK                          Command or gate passed\n"
    "  2  GATE_FAIL / INVALID_SCHEMA  Statistical, safety, threshold, or schema/argument failure\n"
    "  3  SPLIT_OR_DATA_ERROR         Data/file loading, pairing, split, or holdout error\n"
    "  4  INTEGRITY_OR_DRIFT          Envelope, hash, locklist, git base-ref, or drift mismatch\n"
    "  5  BUDGET_OR_POWER             Spend cap exceeded or insufficient statistical power\n"
    "  6  PROVIDER_OR_RUNTIME_ERROR   LLM provider, cache, OS I/O, or runtime error"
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
        epilog=EXIT_CODE_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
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
        sys.exit(int(ExitCode.INVALID_SCHEMA))

    handler(args)


__all__ = [
    "EXIT_CODE_EPILOG",
    "build_parser",
    "main",
    "_auto_detect_binary_factors",
    "_exit_error",
    "_load_tabular",
    "_parse_token_costs",
]


if __name__ == "__main__":
    main()
