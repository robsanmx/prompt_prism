"""CLI subcommands for scored TestSet generation, CSV review, freezing, and stats."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, NoReturn

from ..core.exit_codes import ExitCode
from .common import emit_json, ensure_parent_dir, exit_error


def _missing_subcommand(parser: argparse.ArgumentParser) -> NoReturn:
    parser.print_help(sys.stderr)
    sys.exit(int(ExitCode.INVALID_SCHEMA))


def _exit_testset_error(exc: Exception) -> NoReturn:
    """Map TestSet CLI exceptions onto unified ``ExitCode`` semantics."""
    if isinstance(exc, FileNotFoundError):
        exit_error(str(exc), code=ExitCode.SPLIT_OR_DATA_ERROR)
    if isinstance(exc, (ImportError, OSError)):
        exit_error(str(exc), code=ExitCode.PROVIDER_OR_RUNTIME_ERROR)
    msg_lower = str(exc).lower()
    if (
        "integrity" in msg_lower
        or "already frozen" in msg_lower
        or "sha256" in msg_lower
    ):
        exit_error(str(exc), code=ExitCode.INTEGRITY_OR_DRIFT)
    exit_error(str(exc), code=ExitCode.INVALID_SCHEMA)


def register_subcommands(subparsers: Any) -> None:
    """Register ``tests {generate, review {export, import}, freeze, stats}``."""
    tests_parser = subparsers.add_parser(
        "tests",
        help="Generate, review, freeze, and inspect scored TestSets for coverage-gated diagnostics",
    )
    tests_parser.set_defaults(_handler=lambda _args: _missing_subcommand(tests_parser))
    tests_sub = tests_parser.add_subparsers(
        dest="tests_command", help="TestSet commands"
    )

    # tests generate
    tgen_parser = tests_sub.add_parser(
        "generate",
        help="Generate (or refresh confirmation split of) a scored, coverage-tagged TestSet",
    )
    tgen_parser.add_argument(
        "--factors",
        "-f",
        type=str,
        required=True,
        help="Path to factors YAML or JSON file",
    )
    tgen_parser.add_argument(
        "--template",
        "-t",
        type=str,
        required=True,
        help="Path to prompt template YAML or JSON file",
    )
    tgen_parser.add_argument(
        "--task",
        type=str,
        default="",
        help="Natural-language task description for test generation",
    )
    tgen_parser.add_argument(
        "--seed-examples",
        type=str,
        default=None,
        help="Optional seed examples file (.jsonl, .json, .yaml, or .csv)",
    )
    tgen_parser.add_argument(
        "--n-baseline-discovery",
        type=int,
        default=100,
        help="Target post-filter baseline items in discovery split (default: 100)",
    )
    tgen_parser.add_argument(
        "--n-baseline-confirmation",
        type=int,
        default=40,
        help="Target post-filter baseline items in confirmation split (default: 40)",
    )
    tgen_parser.add_argument(
        "--n-per-factor-discovery",
        type=int,
        default=35,
        help="Target post-filter targeted items per factor in discovery split (default: 35)",
    )
    tgen_parser.add_argument(
        "--n-per-factor-confirmation",
        type=int,
        default=20,
        help="Target post-filter targeted items per factor in confirmation split (default: 20)",
    )
    tgen_parser.add_argument(
        "--max-oversample-factor",
        type=float,
        default=2.0,
        help="Bounded oversampling multiplier for post-filter target counts (default: 2.0)",
    )
    tgen_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for generation prompts and stratified splitting (default: 0)",
    )
    tgen_parser.add_argument(
        "--seed-offset",
        type=int,
        default=1,
        help="Seed offset used with --refresh-confirmation (default: 1)",
    )
    tgen_parser.add_argument(
        "--no-judge-fallback",
        action="store_true",
        help="Forbid llm_judge fallback checks (deterministic checks only)",
    )
    tgen_parser.add_argument(
        "--client",
        type=str,
        default=None,
        help="Generator client reference 'module.path:callable' (or LLMClient instance)",
    )
    tgen_parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Generator model name via LiteLLM (requires 'prompt-prism[cloud]')",
    )
    tgen_parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for generator --model via LiteLLM (default: 0.7; --tagger-model always uses 0.0)",
    )
    tgen_parser.add_argument(
        "--tagger-client",
        type=str,
        default=None,
        help="Optional separate blind tagger client 'module.path:callable'",
    )
    tgen_parser.add_argument(
        "--tagger-model",
        type=str,
        default=None,
        help="Optional separate blind tagger model via LiteLLM (requires 'prompt-prism[cloud]'; always temperature=0.0)",
    )
    tgen_parser.add_argument(
        "--no-freeze",
        action="store_true",
        help="Leave the generated TestSet unfrozen (draft) for human review before freezing",
    )
    tgen_parser.add_argument(
        "--refresh-confirmation",
        type=str,
        default=None,
        metavar="DIR",
        help="Regenerate only the confirmation split of existing TestSet DIR while preserving discovery",
    )
    tgen_parser.add_argument(
        "--out",
        "-o",
        type=str,
        default=None,
        help="Output TestSet directory (defaults to --refresh-confirmation DIR when refreshing)",
    )
    tgen_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit generation summary and TestSet stats as machine-readable JSON on stdout",
    )
    tgen_parser.set_defaults(_handler=handle_tests_generate)

    # tests review {export, import}
    review_parser = tests_sub.add_parser(
        "review",
        help="Export or import human/agent review decisions (CSV)",
    )
    review_parser.set_defaults(
        _handler=lambda _args: _missing_subcommand(review_parser)
    )
    review_sub = review_parser.add_subparsers(
        dest="review_command", help="Review commands"
    )

    rev_exp = review_sub.add_parser(
        "export",
        help="Export TestSet cases for CSV review (tagger-disagreed items sorted first)",
    )
    rev_exp.add_argument("test_dir", type=str, help="Path to TestSet directory")
    rev_exp.add_argument(
        "--format",
        type=str,
        choices=("csv",),
        default="csv",
        help="Export format (only 'csv' is supported)",
    )
    rev_exp.add_argument(
        "--out",
        "-o",
        type=str,
        required=True,
        help="Output review CSV file path (e.g. review.csv)",
    )
    rev_exp.add_argument(
        "--split",
        type=str,
        choices=("all", "discovery", "confirmation"),
        default="all",
        help="Which split to export (default: all)",
    )
    rev_exp.add_argument(
        "--only-disagreed",
        action="store_true",
        help="Export only tagger-disagreed and untagged targeted items",
    )
    rev_exp.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit review export summary as machine-readable JSON on stdout",
    )
    rev_exp.set_defaults(_handler=handle_tests_review_export)

    rev_imp = review_sub.add_parser(
        "import",
        help="Import accepted/rejected review decisions from CSV and re-freeze",
    )
    rev_imp.add_argument("test_dir", type=str, help="Path to TestSet directory")
    rev_imp.add_argument("review_file", type=str, help="Edited CSV review file (.csv)")
    rev_imp.add_argument(
        "--format",
        type=str,
        choices=("csv",),
        default="csv",
        help="Review file format (only 'csv' is supported)",
    )
    rev_imp.add_argument(
        "--no-freeze",
        action="store_true",
        help="Save review decisions as draft without re-freezing",
    )
    rev_imp.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit review import summary as machine-readable JSON on stdout",
    )
    rev_imp.set_defaults(_handler=handle_tests_review_import)

    # tests freeze
    freeze_parser = tests_sub.add_parser(
        "freeze",
        help="Freeze a draft TestSet with canonical-JSON SHA-256 hashes",
    )
    freeze_parser.add_argument("test_dir", type=str, help="Path to TestSet directory")
    freeze_parser.add_argument(
        "--force",
        action="store_true",
        help="Explicitly re-freeze an already-frozen TestSet",
    )
    freeze_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit freeze manifest hashes as machine-readable JSON on stdout",
    )
    freeze_parser.set_defaults(_handler=handle_tests_freeze)

    # tests stats
    stats_parser = tests_sub.add_parser(
        "stats",
        help="Show per-split, per-factor, clause-role, and judge-share TestSet stats",
    )
    stats_parser.add_argument("test_dir", type=str, help="Path to TestSet directory")
    stats_parser.add_argument(
        "--min-targeted-items",
        type=int,
        default=20,
        help="Coverage gate threshold used for thin-factor warnings (default: 20)",
    )
    stats_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print TestSet statistics as machine-readable JSON",
    )
    stats_parser.set_defaults(_handler=handle_tests_stats)


def handle_tests_generate(args: argparse.Namespace) -> None:
    """Handle ``prompt-prism tests generate``."""
    out_dir_str = args.out or args.refresh_confirmation
    if not out_dir_str:
        exit_error(
            "--out is required unless --refresh-confirmation <dir> is provided.",
            code=ExitCode.INVALID_SCHEMA,
        )

    from pydantic import ValidationError

    from ..testgen.generator import TestSetGenerator
    from ..testgen.loaders import (
        load_factors_file,
        load_seed_examples_file,
        load_template_file,
    )
    from ..testgen.models import TestSet
    from ..testgen.review import compute_testset_stats, format_testset_stats
    from .client_loader import resolve_cli_client

    try:
        factors = load_factors_file(args.factors)
        template = load_template_file(args.template, factors=factors)
        seeds = (
            load_seed_examples_file(args.seed_examples) if args.seed_examples else None
        )
        gen_client = resolve_cli_client(
            client_spec=args.client,
            model=args.model,
            role="generator",
            temperature=args.temperature,
        )
        tagger_client = None
        if args.tagger_client or args.tagger_model:
            tagger_client = resolve_cli_client(
                client_spec=args.tagger_client,
                model=args.tagger_model,
                role="tagger",
                temperature=0.0,
            )

        generator = TestSetGenerator(
            client=gen_client,
            tagger_client=tagger_client,
            n_baseline_discovery=args.n_baseline_discovery,
            n_baseline_confirmation=args.n_baseline_confirmation,
            n_per_factor_discovery=args.n_per_factor_discovery,
            n_per_factor_confirmation=args.n_per_factor_confirmation,
            max_oversample_factor=args.max_oversample_factor,
            seed=args.seed,
            judge_fallback=not args.no_judge_fallback,
        )

        if args.refresh_confirmation:
            existing = TestSet.load(Path(args.refresh_confirmation))
            ts = generator.refresh_confirmation(
                existing,
                factors,
                template,
                task_description=args.task,
                seed_examples=seeds,
                seed_offset=args.seed_offset,
                freeze=not args.no_freeze,
            )
        else:
            ts = generator.generate(
                factors,
                template,
                task_description=args.task,
                seed_examples=seeds,
                freeze=not args.no_freeze,
            )

        out_dir = Path(out_dir_str)
        out_dir.mkdir(parents=True, exist_ok=True)
        saved_dir = ts.save(out_dir)
    except (
        FileNotFoundError,
        ValueError,
        TypeError,
        ImportError,
        AttributeError,
        ValidationError,
        OSError,
    ) as exc:
        _exit_testset_error(exc)

    if getattr(args, "as_json", False):
        emit_json(
            {
                "ok": True,
                "command": "tests generate",
                "out_dir": str(saved_dir),
                "refreshed_confirmation": bool(args.refresh_confirmation),
                "stats": compute_testset_stats(ts),
            }
        )
        return

    action_label = (
        "Refreshed confirmation split in"
        if args.refresh_confirmation
        else "Generated TestSet in"
    )
    print(f"\n{action_label} {saved_dir}\n")
    print(format_testset_stats(ts))
    print()


def handle_tests_review_export(args: argparse.Namespace) -> None:
    """Handle ``prompt-prism tests review export`` (CSV-only)."""
    from pydantic import ValidationError

    from ..testgen.models import TestSet
    from ..testgen.review import export_review

    out_p = ensure_parent_dir(args.out)
    try:
        ts = TestSet.load(Path(args.test_dir))
        summary = export_review(
            ts,
            out_p,
            fmt=args.format,
            split=args.split,
            only_disagreed=args.only_disagreed,
        )
    except (FileNotFoundError, ValueError, ValidationError, OSError) as exc:
        _exit_testset_error(exc)

    if getattr(args, "as_json", False):
        emit_json({"ok": True, "command": "tests review export", **summary})
        return

    disagreed = int(summary["disagreed"])
    disagreed_suffix = f" ({disagreed} tagger-disagreed first)" if disagreed > 0 else ""
    print(
        f"Exported {summary['exported']} case(s){disagreed_suffix} "
        f"to {summary['path']} [{summary['format']}]."
    )


def handle_tests_review_import(args: argparse.Namespace) -> None:
    """Handle ``prompt-prism tests review import``."""
    from pydantic import ValidationError

    from ..testgen.models import TestSet
    from ..testgen.review import import_review

    try:
        ts = TestSet.load(Path(args.test_dir))
        summary = import_review(
            ts,
            Path(args.review_file),
            fmt=args.format,
            freeze=not args.no_freeze,
        )
        ts.save(Path(args.test_dir))
    except (FileNotFoundError, ValueError, ValidationError, OSError) as exc:
        _exit_testset_error(exc)

    if getattr(args, "as_json", False):
        emit_json(
            {
                "ok": True,
                "command": "tests review import",
                "test_dir": str(args.test_dir),
                **summary,
            }
        )
        return

    state = "re-frozen" if summary["frozen"] else "saved as draft"
    print(
        f"Imported {summary['rows_read']} review row(s) [{summary['format']}] "
        f"({summary['updated']} updated: {summary['accepted']} accepted, "
        f"{summary['rejected']} rejected, {summary['pending']} pending); "
        f"TestSet {state} at {args.test_dir}."
    )
    print(f"cases_sha256:        {summary['cases_sha256']}")
    print(f"active_cases_sha256: {summary['active_cases_sha256']}")


def handle_tests_freeze(args: argparse.Namespace) -> None:
    """Handle ``prompt-prism tests freeze``."""
    from pydantic import ValidationError

    from ..testgen.models import TestSet

    try:
        ts = TestSet.load(Path(args.test_dir))
        ts.freeze(force=args.force)
        ts.save(Path(args.test_dir))
    except (FileNotFoundError, ValueError, ValidationError, OSError) as exc:
        _exit_testset_error(exc)

    if getattr(args, "as_json", False):
        emit_json(
            {
                "ok": True,
                "command": "tests freeze",
                "test_dir": str(args.test_dir),
                "frozen_at": ts.manifest.frozen_at,
                "cases_sha256": ts.manifest.cases_sha256,
                "active_cases_sha256": ts.manifest.active_cases_sha256,
            }
        )
        return

    print(f"Frozen TestSet at {args.test_dir}")
    print(f"frozen_at:           {ts.manifest.frozen_at}")
    print(f"cases_sha256:        {ts.manifest.cases_sha256}")
    print(f"active_cases_sha256: {ts.manifest.active_cases_sha256}")


def handle_tests_stats(args: argparse.Namespace) -> None:
    """Handle ``prompt-prism tests stats``."""
    from pydantic import ValidationError

    from ..testgen.models import TestSet
    from ..testgen.review import compute_testset_stats, format_testset_stats

    try:
        ts = TestSet.load(Path(args.test_dir))
    except (FileNotFoundError, ValueError, ValidationError, OSError) as exc:
        _exit_testset_error(exc)

    if args.as_json:
        stats = compute_testset_stats(ts, min_targeted_items=args.min_targeted_items)
        print(json.dumps(stats, indent=2))
    else:
        print(
            "\n"
            + format_testset_stats(ts, min_targeted_items=args.min_targeted_items)
            + "\n"
        )


__all__ = [
    "handle_tests_freeze",
    "handle_tests_generate",
    "handle_tests_review_export",
    "handle_tests_review_import",
    "handle_tests_stats",
    "register_subcommands",
]
