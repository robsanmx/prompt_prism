"""CLI handler and parser registration for ``agent business-impact``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Tuple

from ...core.exit_codes import ExitCode
from .common import _log, _run_handler


def _handle_business_impact(args: argparse.Namespace) -> Tuple[Any, int]:
    from ...agent.business_impact import (
        BusinessImpactReport,
        PortfolioBusinessImpact,
        analyze_business_impact,
        analyze_business_portfolio,
        render_business_markdown,
        render_business_text,
    )
    from ...agent.errors import AgentHarnessError, ErrorCode
    from ...core.fs import atomic_write_text

    if args.results_dir and (args.summary or args.campaign):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            "--summary and --campaign apply only to --verdict mode; "
            "--results-dir auto-loads sibling round_summary.json and campaign.yaml.",
        )

    effective_format = "json" if bool(args.as_json) else str(args.format)
    report: BusinessImpactReport | PortfolioBusinessImpact
    if args.verdict:
        mode = "single"
        report = analyze_business_impact(
            Path(args.verdict),
            summary=Path(args.summary) if args.summary else None,
            campaign=Path(args.campaign) if args.campaign else None,
            monthly_requests=int(args.monthly_requests),
            input_price_per_1m_usd=args.input_price_per_1m,
            cache_hit_rate=float(args.cache_hit_rate),
            cache_read_discount=float(args.cache_read_discount),
        )
    else:
        mode = "portfolio"
        report = analyze_business_portfolio(
            Path(args.results_dir),
            monthly_requests=int(args.monthly_requests),
            input_price_per_1m_usd=args.input_price_per_1m,
            cache_hit_rate=float(args.cache_hit_rate),
            cache_read_discount=float(args.cache_read_discount),
        )

    if effective_format == "json":
        payload = report.model_dump(mode="json")
        rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    elif effective_format == "markdown":
        rendered = render_business_markdown(report)
    else:
        rendered = render_business_text(report)

    if args.out:
        out_path = Path(args.out)
        if out_path.exists() and out_path.is_dir():
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Output path '{out_path}' is a directory; expected a file path.",
                {"out_path": str(out_path)},
            )
        atomic_write_text(
            out_path,
            rendered if rendered.endswith("\n") else rendered + "\n",
        )
        _log(f"Wrote {effective_format} business impact report to {out_path}.")
        if effective_format == "json":
            return (
                {
                    "ok": True,
                    "command": "business-impact",
                    "mode": mode,
                    "format": effective_format,
                    "out_path": str(out_path),
                    "headline": report.headline,
                },
                int(ExitCode.OK),
            )
        return (report.headline, int(ExitCode.OK))

    if effective_format == "json":
        return (report.model_dump(mode="json"), int(ExitCode.OK))
    return (rendered.rstrip("\n"), int(ExitCode.OK))


def register_business_subcommands(agent_sub: Any) -> None:
    """Register ``business-impact`` on ``agent_sub``."""
    p_biz = agent_sub.add_parser(
        "business-impact",
        help="Translate audit verdicts into plain-English ROI, cost savings, and risk-protection reports",
    )
    input_group = p_biz.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--verdict",
        type=str,
        default=None,
        help="Path to a single verdict.json file",
    )
    input_group.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Directory containing one or more verdict.json files for portfolio aggregation",
    )
    p_biz.add_argument(
        "--summary",
        type=str,
        default=None,
        help="Optional round_summary.json path for per-clause accuracy/token attribution (single-verdict mode)",
    )
    p_biz.add_argument(
        "--campaign",
        type=str,
        default=None,
        help="Optional campaign.yaml path for section titles and locked guardrail counts (single-verdict mode)",
    )
    p_biz.add_argument(
        "--monthly-requests",
        type=int,
        default=100_000,
        help="Estimated monthly requests served by this agent/prompt (default: 100000)",
    )
    p_biz.add_argument(
        "--input-price-per-1m",
        type=float,
        default=None,
        help="Override input token price in USD per 1M tokens (defaults to built-in model pricing)",
    )
    p_biz.add_argument(
        "--cache-hit-rate",
        type=float,
        default=0.0,
        help="Prompt cache hit rate in [0.0, 1.0] (default: 0.0)",
    )
    p_biz.add_argument(
        "--cache-read-discount",
        type=float,
        default=0.75,
        help="Discount fraction applied to cached input tokens in [0.0, 1.0] (default: 0.75)",
    )
    p_biz.add_argument(
        "--format",
        type=str,
        choices=("markdown", "text", "json"),
        default="markdown",
        help="Output report format: markdown, text, or json (default: markdown)",
    )
    p_biz.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit machine-readable JSON output (shortcut for --format json)",
    )
    p_biz.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output file path to write the rendered report atomically",
    )
    p_biz.set_defaults(_handler=lambda a: _run_handler(_handle_business_impact, a))


__all__ = [
    "_handle_business_impact",
    "register_business_subcommands",
]
