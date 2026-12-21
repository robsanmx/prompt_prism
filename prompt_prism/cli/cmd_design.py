"""CLI subcommands for orthogonal design discovery, aliasing, and generation."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from ..core.exit_codes import ExitCode
from .common import emit_json, ensure_parent_dir, exit_error, write_text_utf8


def register_subcommands(subparsers: Any) -> None:
    """Register ``list-designs``, ``alias``, and ``design`` subcommands."""
    # Command: list-designs
    list_parser = subparsers.add_parser(
        "list-designs",
        help="List available standard fractional factorial designs (2^(k-p))",
    )
    list_parser.add_argument(
        "--factors", "-k", type=int, help="Filter by number of factors"
    )
    list_parser.add_argument(
        "--min-resolution",
        "-r",
        type=int,
        default=3,
        help="Minimum resolution (3, 4, 5, etc.; default: 3)",
    )
    list_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit matching orthogonal plans as machine-readable JSON on stdout",
    )
    list_parser.set_defaults(_handler=handle_list_designs)

    # Command: alias
    alias_parser = subparsers.add_parser(
        "alias", help="Display the alias structure and defining relation for a plan"
    )
    alias_parser.add_argument(
        "--plan",
        "-p",
        type=str,
        required=True,
        help="Plan ID (e.g. '2(7-3)IV' or '2(5-1)V')",
    )
    alias_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit alias structure and defining relation as machine-readable JSON on stdout",
    )
    alias_parser.set_defaults(_handler=handle_alias)

    # Command: design
    gen_parser = subparsers.add_parser(
        "design", help="Generate an orthogonal design matrix (CSV/JSON)"
    )
    gen_parser.add_argument(
        "--factors",
        "-k",
        type=int,
        default=None,
        help="Number of factors (required unless --plan is provided)",
    )
    gen_parser.add_argument(
        "--runs", "-r", type=int, help="Maximum number of runs / prompt variants"
    )
    gen_parser.add_argument(
        "--plan", "-p", type=str, help="Specific catalog plan ID (e.g. 2(5-1)V)"
    )
    gen_parser.add_argument(
        "--output", "-o", type=str, help="Output CSV or JSON filepath"
    )
    gen_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the generated design as machine-readable JSON on stdout",
    )
    gen_parser.set_defaults(_handler=handle_design)


def handle_list_designs(args: argparse.Namespace) -> None:
    """Handle ``prompt-prism list-designs``."""
    if args.factors is not None and args.factors < 1:
        exit_error(
            f"--factors must be >= 1, got {args.factors}.",
            code=ExitCode.INVALID_SCHEMA,
        )

    from ..design.catalog import list_available_plans

    plans = list_available_plans(num_factors=args.factors)
    plans = [p for p in plans if p["resolution"] >= args.min_resolution]
    if getattr(args, "as_json", False):
        emit_json(
            {
                "count": len(plans),
                "min_resolution": args.min_resolution,
                "num_factors": args.factors,
                "plans": plans,
            }
        )
        return

    print(
        f"\n{'Plan ID':<15} {'Factors':<8} {'Runs':<6} {'Resolution':<12} {'Generators'}"
    )
    print("-" * 75)
    for plan in plans:
        gens = ", ".join(plan["generators"])
        print(
            f"{plan['plan_id']:<15} {plan['num_factors']:<8} {plan['runs']:<6} "
            f"Res {plan['resolution']:<8} {gens}"
        )
    print(
        f"\nShowing {len(plans)} orthogonal plans. "
        "Use 'prompt-prism alias --plan <PLAN_ID>' for alias details.\n"
    )


def handle_alias(args: argparse.Namespace) -> None:
    """Handle ``prompt-prism alias``."""
    from ..design.aliasing import AliasStructure
    from ..design.catalog import get_catalog_entry

    plan_id = args.plan.strip()
    entry = get_catalog_entry(plan_id)
    if not entry:
        exit_error(
            f"Plan ID '{plan_id}' not found in catalog. "
            "Use 'prompt-prism list-designs' to see supported plans.",
            code=ExitCode.INVALID_SCHEMA,
        )

    alias_struct = AliasStructure(generators=entry["generators"])
    factors = list(entry["factors"])
    all_aliases = alias_struct.get_all_aliases(factors=factors, max_order=2)

    if getattr(args, "as_json", False):
        emit_json(
            {
                "plan_id": plan_id,
                "num_factors": int(entry["num_factors"]),
                "runs": int(entry["runs"]),
                "resolution": int(entry["resolution"]),
                "factors": factors,
                "generators": list(entry["generators"]),
                "defining_relation": list(alias_struct.defining_relation),
                "aliases": {
                    eff: list(aliases) for eff, aliases in sorted(all_aliases.items())
                },
                "summary": alias_struct.summary(),
            }
        )
        return

    print("\n==================================================================")
    print(
        f" Plan: {plan_id} (Factors: {entry['num_factors']}, "
        f"Runs: {entry['runs']}, Resolution: Res {entry['resolution']})"
    )
    print("==================================================================")
    print(f"Defining Relation: I = {' = '.join(alias_struct.defining_relation)}")
    print(f"Generators:        {', '.join(entry['generators'])}\n")
    print("Aliasing Structure (Confounded Effects up to order 2):")
    print("-" * 65)
    if all_aliases:
        for eff, aliases in sorted(all_aliases.items()):
            alias_str = " + ".join(aliases)
            print(f"  [{eff:<6}] confounded with: {alias_str}")
    else:
        print("  (No main effects or 2-factor interactions confounded with each other)")
    print(f"\nSummary:\n{alias_struct.summary()}\n")


def handle_design(args: argparse.Namespace) -> None:
    """Handle ``prompt-prism design``."""
    from ..design.catalog import get_catalog_entry
    from ..design.generators import FractionalFactorialGenerator
    from ..design.recommender import recommend_design

    if not args.plan and args.factors is None:
        exit_error(
            "Specify --factors (or --plan <PLAN_ID>) to generate a design.",
            code=ExitCode.INVALID_SCHEMA,
        )
    if args.factors is not None and args.factors < 1:
        exit_error(
            f"--factors must be >= 1, got {args.factors}.",
            code=ExitCode.INVALID_SCHEMA,
        )
    if args.runs is not None and args.runs < 1:
        exit_error(
            f"--runs must be >= 1, got {args.runs}.",
            code=ExitCode.INVALID_SCHEMA,
        )

    if args.plan:
        plan_id = args.plan.strip()
        entry = get_catalog_entry(plan_id)
        if entry is None:
            exit_error(
                f"Plan ID '{plan_id}' not found in catalog. "
                "Use 'prompt-prism list-designs' to see supported plans.",
                code=ExitCode.INVALID_SCHEMA,
            )
        if args.factors is not None and args.factors != int(entry["num_factors"]):
            exit_error(
                f"Conflicting arguments: --plan '{plan_id}' defines "
                f"{entry['num_factors']} factor(s), but --factors={args.factors} was passed.",
                code=ExitCode.INVALID_SCHEMA,
            )
        try:
            design = FractionalFactorialGenerator.from_plan_id(plan_id)
        except ValueError as exc:
            exit_error(str(exc), code=ExitCode.INVALID_SCHEMA)
    else:
        try:
            design = recommend_design(factors=args.factors, max_runs=args.runs)
        except (ValueError, TypeError) as exc:
            exit_error(str(exc), code=ExitCode.INVALID_SCHEMA)

    df = design.to_dataframe()
    as_json = bool(getattr(args, "as_json", False))
    if as_json:
        emit_json(design.model_dump(mode="json"))
    else:
        print(
            f"\nGenerated Design: {design.plan_id} ({len(design.runs)} runs, "
            f"{len(design.factor_ids)} factors, Resolution: {design.resolution})\n"
        )
        print(df.to_string(index=False))

    if args.output:
        out_p = ensure_parent_dir(args.output)
        if out_p.suffix.lower() == ".json":
            write_text_utf8(out_p, json.dumps(design.model_dump(), indent=2) + "\n")
        else:
            try:
                df.to_csv(out_p, index=False, encoding="utf-8")
            except OSError as exc:
                exit_error(
                    f"Failed to write design CSV '{out_p}': {exc}",
                    code=ExitCode.PROVIDER_OR_RUNTIME_ERROR,
                )
        if as_json:
            print(f"Saved design to {args.output}", file=sys.stderr)
        else:
            print(f"\nSaved design to {args.output}\n")


__all__ = [
    "handle_alias",
    "handle_design",
    "handle_list_designs",
    "register_subcommands",
]
