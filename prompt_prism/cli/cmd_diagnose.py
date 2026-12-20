"""CLI subcommands for calibrated diagnostics (`diagnose`) and legacy ANOVA (`analyze`)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from .common import (
    auto_detect_binary_factors,
    ensure_parent_dir,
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
    """Register ``analyze`` and ``diagnose`` subcommands."""
    # Command: analyze (legacy pooled-RCBD ANOVA)
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Run legacy ANOVA and optimal prompt analysis on experiment results CSV/JSONL (evidence tier: predicted)",
    )
    analyze_parser.add_argument(
        "--data",
        "-d",
        type=str,
        required=True,
        help="Path to experiment results CSV or JSONL",
    )
    analyze_parser.add_argument(
        "--target", "-t", type=str, required=True, help="Target metric column name"
    )
    analyze_parser.add_argument(
        "--factors",
        "-f",
        nargs="+",
        help="Factor column names (auto-detected if omitted)",
    )
    analyze_parser.add_argument(
        "--block-by",
        "-b",
        type=str,
        default="sample_id",
        help="Blocking column (default: sample_id)",
    )
    analyze_parser.add_argument(
        "--alpha",
        "-a",
        type=float,
        default=0.05,
        help="Significance alpha threshold (default: 0.05)",
    )
    analyze_parser.add_argument(
        "--strategy",
        "-s",
        type=str,
        choices=("additive", "screen_best", "interaction_2fi", "auto"),
        default="additive",
        help="Selection strategy (default: additive)",
    )
    analyze_parser.add_argument(
        "--include-interactions",
        action="store_true",
        help="Fit 2-factor interaction terms (recommended on Resolution V+ designs)",
    )
    analyze_parser.add_argument(
        "--minimize",
        action="store_true",
        help="Minimize target metric instead of maximizing (e.g. for latency or error rate)",
    )
    analyze_parser.add_argument(
        "--output-report",
        "-o",
        type=str,
        help="Save report to Markdown (.md) or HTML (.html)",
    )
    analyze_parser.set_defaults(_handler=handle_analyze)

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
    except (FileNotFoundError, ValueError, ValidationError, OSError) as exc:
        exit_error(str(exc))

    if not ts.is_frozen and not allow_unfrozen:
        exit_error(
            f"TestSet at '{tests_dir}' is not frozen. "
            f"Run 'prompt-prism tests freeze {tests_dir}' first or pass --allow-unfrozen."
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
        exit_error(str(exc))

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
                    f"data matches split(s) {splits_seen}. Pass --split {splits_seen[0]}."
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


def handle_analyze(args: argparse.Namespace) -> None:
    """Handle ``prompt-prism analyze``."""
    df = load_tabular(Path(args.data))
    if args.target not in df.columns:
        exit_error(
            f"target column '{args.target}' not found in dataset. Columns: {list(df.columns)}"
        )

    f_cols = args.factors or auto_detect_binary_factors(
        df, args.target, extra_exclude=[args.block_by]
    )
    if not f_cols:
        exit_error("no binary factor columns detected. Pass --factors explicitly.")

    block_col = (
        args.block_by if (args.block_by and args.block_by in df.columns) else None
    )
    maximize = not args.minimize

    from ..analysis.anova import ANOVAEngine
    from ..analysis.optimizer import OptimalPromptFinder
    from ..reporting.reporter import AnalysisReport
    from ..visualization.plots import generate_ascii_pareto

    try:
        anova_res = ANOVAEngine.run_anova(
            data=df,
            factor_cols=f_cols,
            target_col=args.target,
            block_col=block_col,
            include_interactions=args.include_interactions,
            alpha=args.alpha,
            maximize=maximize,
        )
        opt_rec = OptimalPromptFinder.find_optimal_prompt(
            anova_res, maximize=maximize, strategy=args.strategy
        )
    except (ImportError, ValueError, KeyError) as exc:
        exit_error(str(exc))

    print("\n" + generate_ascii_pareto(anova_res) + "\n")
    print(opt_rec.summary_markdown)
    print(
        "\n[Evidence Tier: predicted] Single-stage screen output only (not confirmation-validated "
        "or stability-certified). Run `prompt-prism diagnose` for calibrated item-clustered t-tests "
        "& TOST token-bloat pruning, and `prompt-prism certify` on untouched perturbation data."
    )

    if args.output_report:
        out_p = ensure_parent_dir(args.output_report)
        rep = AnalysisReport(anova_result=anova_res, optimal_recommendation=opt_rec)
        if args.output_report.lower().endswith(".html"):
            write_text_utf8(out_p, rep.to_html())
        else:
            write_text_utf8(out_p, rep.to_markdown())
        print(f"\nSaved report to {args.output_report}\n")


def handle_diagnose(args: argparse.Namespace) -> None:
    """Handle ``prompt-prism diagnose``."""
    df = load_tabular(Path(args.data))
    if args.target not in df.columns:
        exit_error(
            f"target column '{args.target}' not found in dataset. Columns: {list(df.columns)}"
        )

    extra_excl = [args.sample_col]
    if args.env_col:
        extra_excl.append(args.env_col)
    f_cols = args.factors or auto_detect_binary_factors(
        df, args.target, extra_exclude=extra_excl
    )
    if not f_cols:
        exit_error("no binary factor columns detected. Pass --factors explicitly.")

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
        )
    except (ValueError, TypeError) as exc:
        exit_error(str(exc))

    if (
        loaded_ts is not None
        and args.sample_col in df.columns
        and loaded_ts.detect_split_leakage(df[args.sample_col].astype(str).unique())
    ):
        audit.warnings.append(
            "Split leakage detected: evaluated results mix both 'discovery' and "
            "'confirmation' items from the TestSet."
        )

    md = audit.to_markdown()
    print("\n" + md + "\n")

    if args.output_report:
        write_text_utf8(args.output_report, md + "\n")
        print(f"Saved calibrated audit report to {args.output_report}")
    if args.json_out:
        write_text_utf8(args.json_out, audit.model_dump_json(indent=2) + "\n")
        print(f"Saved calibrated audit JSON to {args.json_out}")


__all__ = [
    "handle_analyze",
    "handle_diagnose",
    "register_subcommands",
]
