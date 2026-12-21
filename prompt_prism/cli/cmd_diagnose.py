"""CLI subcommand for calibrated prompt diagnostics (`diagnose`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from ..core.exit_codes import ExitCode
from .common import (
    auto_detect_binary_factors,
    exit_error,
    load_tabular,
    parse_token_costs,
    write_text_utf8,
)

if TYPE_CHECKING:
    import pandas as pd

    from ..core.schema import CoverageSpec
    from ..testgen.models import TestSet


def register_subcommands(subparsers: Any) -> None:
    """Register the ``diagnose`` subcommand."""
    # Command: diagnose (calibrated item-clustered attribution, noise floor & TOST token pruning)
    diag_parser = subparsers.add_parser(
        "diagnose",
        help="Calibrated item-clustered contrast t-tests, noise floor, and TOST token-bloat pruning audit",
    )
    diag_parser.add_argument(
        "--data",
        "-d",
        type=str,
        required=True,
        help="Path to experiment results CSV or JSONL",
    )
    diag_parser.add_argument(
        "--target", "-t", type=str, required=True, help="Target metric column name"
    )
    diag_parser.add_argument(
        "--factors",
        "-f",
        nargs="+",
        help="Binary factor column names (auto-detected if omitted)",
    )
    diag_parser.add_argument(
        "--sample-col",
        type=str,
        default="sample_id",
        help="Paired item identifier column (default: sample_id)",
    )
    diag_parser.add_argument(
        "--alpha",
        "-a",
        type=float,
        default=0.05,
        help="BH FDR and TOST significance threshold (default: 0.05)",
    )
    diag_parser.add_argument(
        "--prune-margin",
        type=float,
        default=0.01,
        help="Practical equivalence margin |delta| < margin for SAFE_TO_PRUNE TOST gate (default: 0.01)",
    )
    diag_parser.add_argument(
        "--min-targeted-items",
        type=int,
        default=20,
        help="Minimum paired targeted items required before SAFE_TO_PRUNE or REMOVE_HARMFUL when coverage is present (default: 20)",
    )
    diag_parser.add_argument(
        "--targeted-margin",
        type=float,
        default=None,
        help="One-sided non-inferiority margin on targeted items (default: max(2 * prune_margin, 0.08))",
    )
    diag_parser.add_argument(
        "--token-costs",
        type=str,
        help="Optional comma-separated token cost per factor (e.g. 'A=120,B=450,C=80')",
    )
    diag_parser.add_argument(
        "--sign-flip",
        "--n-sign-flip",
        dest="sign_flip",
        type=int,
        default=2000,
        help="Rademacher sign-flip randomization draws (0 to disable; default: 2000)",
    )
    diag_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sign-flip randomization (default: 42)",
    )
    diag_parser.add_argument(
        "--minimize",
        action="store_true",
        help="Minimize target metric instead of maximizing",
    )
    diag_parser.add_argument(
        "--tests",
        type=str,
        default=None,
        help="Path to a frozen TestSet directory (cases.jsonl + manifest.json) for coverage-gated attribution",
    )
    diag_parser.add_argument(
        "--split",
        type=str,
        choices=("discovery", "confirmation", "all"),
        default="discovery",
        help="TestSet split to evaluate when --tests is provided (default: discovery)",
    )
    diag_parser.add_argument(
        "--allow-unfrozen",
        action="store_true",
        help="Allow diagnosing with an unfrozen draft TestSet when --tests is provided",
    )
    diag_parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Optional evaluated model ID (surfaces generator-equals-model warning with --tests)",
    )
    diag_parser.add_argument(
        "--no-require-tag-agreement",
        action="store_true",
        help="Include tagger-disagreed targeted items in coverage even before human acceptance",
    )
    diag_parser.add_argument(
        "--env-col",
        type=str,
        default=None,
        help="Optional perturbation environment column for stability-aware drop attribution",
    )
    diag_parser.add_argument(
        "--ref-env",
        type=str,
        default="ref",
        help="Clean reference environment label when --env-col is set (default: ref)",
    )
    diag_parser.add_argument(
        "--overlap-policy",
        type=str,
        choices=("error", "exclude_targeted", "warn"),
        default="error",
        help="Policy for F/T sample overlap when coverage tags are present: error, exclude_targeted, or warn (default: error)",
    )
    diag_parser.add_argument(
        "--bounded-unit-interval",
        action="store_true",
        help="Declare target scores are bounded in [0, 1] for exact deterministic Gaffke TOST/NI bounds (default: False, fail-closed)",
    )
    diag_parser.add_argument(
        "--output-report",
        "-o",
        type=str,
        help="Save Markdown audit report to filepath (.md)",
    )
    diag_parser.add_argument(
        "--json-out",
        type=str,
        help="Save machine-readable JSON audit to filepath (.json)",
    )
    diag_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit calibrated audit as machine-readable JSON on stdout (routing status logs to stderr)",
    )
    diag_parser.set_defaults(_handler=handle_diagnose)


def _prepare_diagnose_testset(
    tests_dir: Path,
    df: pd.DataFrame,
    f_cols: List[str],
    sample_col: str,
    *,
    split: str,
    allow_unfrozen: bool,
    require_tag_agreement: bool,
    tok_costs: Optional[Dict[str, int]],
) -> Tuple[TestSet, CoverageSpec, Optional[Dict[str, int]]]:
    """Load and validate a TestSet for ``prompt-prism diagnose --tests`` via ``CoverageSpec``."""
    from pydantic import ValidationError

    from ..testgen.models import TestSet

    try:
        ts = TestSet.load(tests_dir)
    except FileNotFoundError as exc:
        exit_error(str(exc), code=ExitCode.SPLIT_OR_DATA_ERROR)
    except OSError as exc:
        exit_error(str(exc), code=ExitCode.PROVIDER_OR_RUNTIME_ERROR)
    except ValidationError as exc:
        exit_error(str(exc), code=ExitCode.INVALID_SCHEMA)
    except ValueError as exc:
        msg_lower = str(exc).lower()
        code = (
            ExitCode.INTEGRITY_OR_DRIFT
            if ("integrity" in msg_lower or "sha256" in msg_lower)
            else ExitCode.INVALID_SCHEMA
        )
        exit_error(str(exc), code=code)

    if not ts.is_frozen and not allow_unfrozen:
        exit_error(
            f"TestSet at '{tests_dir}' is not frozen. "
            f"Run 'prompt-prism tests freeze {tests_dir}' first or pass --allow-unfrozen.",
            code=ExitCode.INTEGRITY_OR_DRIFT,
        )

    try:
        cov_spec = ts.to_coverage_spec(
            split=split,  # type: ignore[arg-type]
            require_tag_agreement=require_tag_agreement,
        )
        expected_split_ids = {
            c.id
            for c in ts.cases_for_split(split=split, include_rejected=False)  # type: ignore[arg-type]
        }
    except ValueError as exc:
        exit_error(str(exc), code=ExitCode.INVALID_SCHEMA)

    # Helpful error if data only belongs to another split (e.g., confirmation data with default --split discovery)
    if sample_col in df.columns:
        baseline_ids = (
            set(cov_spec.baseline_sample_ids)
            if cov_spec.baseline_sample_ids is not None
            else None
        )
        present_ids = set(df[sample_col].astype(str).unique())
        has_expected_overlap = bool(present_ids & expected_split_ids) and (
            baseline_ids is None or bool(present_ids & baseline_ids)
        )
        if expected_split_ids and not has_expected_overlap:
            splits_seen = sorted(
                {
                    c.split
                    for c in ts.cases
                    if c.id in present_ids and c.split is not None
                }
            )
            if splits_seen and split not in splits_seen:
                exit_error(
                    f"No '{split}' items from '{tests_dir}' matched '{sample_col}' in data; "
                    f"data matches split(s) {splits_seen}. Pass --split {splits_seen[0]}.",
                    code=ExitCode.SPLIT_OR_DATA_ERROR,
                )

    resolved_tok_costs: Optional[Dict[str, int]] = None
    if tok_costs is not None:
        f_col_set = set(f_cols)
        alias_to_col: Dict[str, str] = {col: col for col in f_cols}
        for fid, fname in cov_spec.factor_id_to_name.items():
            if fid in f_col_set and fname not in f_col_set:
                alias_to_col[fname] = fid
            elif fname in f_col_set and fid not in f_col_set:
                alias_to_col[fid] = fname
        resolved_tok_costs = {
            alias_to_col.get(str(k), str(k)): int(v) for k, v in tok_costs.items()
        }

    return ts, cov_spec, resolved_tok_costs


def handle_diagnose(args: argparse.Namespace) -> None:
    """Handle ``prompt-prism diagnose``."""
    df = load_tabular(Path(args.data))
    if args.target not in df.columns:
        exit_error(
            f"target column '{args.target}' not found in dataset. Columns: {list(df.columns)}",
            code=ExitCode.INVALID_SCHEMA,
        )

    extra_excl = [args.sample_col]
    if args.env_col:
        extra_excl.append(args.env_col)
    f_cols = args.factors or auto_detect_binary_factors(
        df, args.target, extra_exclude=extra_excl
    )
    if not f_cols:
        exit_error(
            "no binary factor columns detected. Pass --factors explicitly.",
            code=ExitCode.INVALID_SCHEMA,
        )

    tok_costs = parse_token_costs(args.token_costs)
    loaded_ts: Optional[TestSet] = None
    cov_spec: Optional[CoverageSpec] = None
    if args.tests:
        loaded_ts, cov_spec, tok_costs = _prepare_diagnose_testset(
            Path(args.tests),
            df,
            f_cols,
            args.sample_col,
            split=args.split,
            allow_unfrozen=args.allow_unfrozen,
            require_tag_agreement=not args.no_require_tag_agreement,
            tok_costs=tok_costs,
        )

    from ..analysis.diagnostics import run_calibrated_attribution_audit

    try:
        audit = run_calibrated_attribution_audit(
            data=df,
            factor_cols=f_cols,
            target_col=args.target,
            sample_col=args.sample_col,
            alpha=args.alpha,
            maximize=not args.minimize,
            equivalence_margin=args.prune_margin,
            token_costs=tok_costs,
            n_sign_flip=args.sign_flip,
            seed=args.seed,
            coverage_spec=cov_spec,
            min_targeted_items=args.min_targeted_items,
            targeted_margin=args.targeted_margin,
            model_id=args.model_id,
            env_col=args.env_col,
            ref_env=args.ref_env,
            overlap_policy=getattr(args, "overlap_policy", "error"),
            bounded_unit_interval=bool(getattr(args, "bounded_unit_interval", False)),
        )
    except (ValueError, TypeError) as exc:
        exit_error(str(exc), code=ExitCode.INVALID_SCHEMA)

    if (
        loaded_ts is not None
        and args.sample_col in df.columns
        and loaded_ts.detect_split_leakage(df[args.sample_col].astype(str).unique())
    ):
        audit.warnings.append(
            "Split leakage detected: evaluated results mix both 'discovery' and "
            "'confirmation' items from the TestSet."
        )

    as_json = bool(getattr(args, "as_json", False))
    md = audit.to_markdown() if (not as_json or args.output_report) else ""
    audit_json = audit.model_dump_json(indent=2) if (as_json or args.json_out) else ""

    if as_json:
        print(audit_json)
    else:
        print("\n" + md + "\n")

    if args.output_report:
        write_text_utf8(args.output_report, md + "\n")
        if as_json:
            print(
                f"Saved calibrated audit report to {args.output_report}",
                file=sys.stderr,
            )
        else:
            print(f"Saved calibrated audit report to {args.output_report}")
    if args.json_out:
        write_text_utf8(args.json_out, audit_json + "\n")
        if as_json:
            print(
                f"Saved calibrated audit JSON to {args.json_out}",
                file=sys.stderr,
            )
        else:
            print(f"Saved calibrated audit JSON to {args.json_out}")


__all__ = [
    "handle_diagnose",
    "register_subcommands",
]
