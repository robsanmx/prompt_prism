"""CLI handlers and parser registration for ``agent {screen, confirm}``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple, cast

from ...core.exit_codes import ExitCode
from .common import (
    _load_campaign_yaml,
    _log,
    _resolve_client,
    _resolve_split_path,
    _run_handler,
)


def _handle_screen(args: argparse.Namespace) -> Tuple[str, int]:
    from ...agent.audit import AgentAudit
    from ...agent.runner import prompt_cache_scope
    from ...runner.client import PromptCacheMode

    camp_path = Path(args.campaign).resolve()
    repo_root = Path(args.repo).resolve()
    out_dir = Path(args.out_dir).resolve()

    campaign = _load_campaign_yaml(camp_path)
    screen_path = _resolve_split_path(
        args.screen,
        campaign.screen_path,
        campaign_path=camp_path,
        repo_root=repo_root,
        label="screen",
    )
    client = _resolve_client(args.client, use_mock=bool(getattr(args, "mock", False)))
    prompt_cache = cast(
        PromptCacheMode, str(getattr(args, "prompt_cache", "off") or "off")
    )

    audit = AgentAudit(repo_root=repo_root, campaign=campaign)
    with prompt_cache_scope(prompt_cache):
        result = audit.screen(
            screen_path,
            client=client,
            out_dir=out_dir,
            cache_db=args.cache_db,
            n_sign_flip=int(args.n_sign_flip),
            max_workers=args.max_workers,
            round_id=args.round_id,
            skip_triage=bool(args.skip_triage),
            seed=int(args.seed),
            max_spend_usd=args.max_spend_usd,
            on_progress=_log,
        )

    compact_json = result.summary.to_bounded_json()
    _log(
        f"Screen complete: vertex={result.vertex.status}, patch={result.patch_path}, "
        f"summary={result.summary_path} ({len(compact_json.encode('utf-8'))} bytes)."
    )
    return compact_json, int(ExitCode.OK)


def _handle_confirm(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    from ...agent.audit import AgentAudit
    from ...agent.errors import AgentHarnessError, ErrorCode, exit_code_for
    from ...agent.models import RoundSummaryV1
    from ...agent.runner import prompt_cache_scope
    from ...runner.client import PromptCacheMode

    camp_path = Path(args.campaign).resolve()
    repo_root = Path(args.repo).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    campaign = _load_campaign_yaml(camp_path)
    holdout_path = _resolve_split_path(
        args.holdout,
        campaign.holdout_path,
        campaign_path=camp_path,
        repo_root=repo_root,
        label="holdout",
    )
    screen_path: Path | None = None
    if args.screen or campaign.screen_path:
        screen_path = _resolve_split_path(
            args.screen,
            campaign.screen_path,
            campaign_path=camp_path,
            repo_root=repo_root,
            label="screen",
        )

    summary_path = (
        Path(args.summary) if args.summary else (out_dir / "round_summary.json")
    )
    summary: RoundSummaryV1 | None = None
    if summary_path.is_file():
        summary = RoundSummaryV1.model_validate_json(
            summary_path.read_text(encoding="utf-8")
        )

    patch_arg: Path | None = (
        Path(args.patch).resolve() if getattr(args, "patch", None) else None
    )
    if patch_arg is not None and not patch_arg.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Candidate patch file not found: '{patch_arg}'.",
            {"patch": str(patch_arg)},
        )

    selected_levels: Dict[str, int] | None = None
    if args.levels_json:
        raw_lvls = json.loads(args.levels_json)
        if not isinstance(raw_lvls, dict):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                "--levels-json must decode to a JSON object mapping factor_id -> 0|1.",
            )
        selected_levels = {str(k): int(v) for k, v in raw_lvls.items()}
    elif patch_arg is None and summary is None:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"No round_summary.json found at '{summary_path}' and neither --patch nor --levels-json was provided.",
        )

    stability_cert: Any = None
    cert_path_raw = getattr(args, "stability_certificate", None)
    if cert_path_raw:
        cert_path = Path(cert_path_raw).resolve()
        if not cert_path.is_file():
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Stability certificate JSON file not found: '{cert_path}'.",
                {"stability_certificate": str(cert_path)},
            )
        try:
            stability_cert = json.loads(cert_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Invalid JSON in --stability-certificate '{cert_path}': {exc}",
            ) from exc

    client = _resolve_client(args.client, use_mock=bool(getattr(args, "mock", False)))
    prompt_cache = cast(
        PromptCacheMode, str(getattr(args, "prompt_cache", "off") or "off")
    )

    audit = AgentAudit(repo_root=repo_root, campaign=campaign)
    with prompt_cache_scope(prompt_cache):
        verdict = audit.confirm(
            holdout_path,
            patch=patch_arg,
            selected_levels=selected_levels,
            summary=summary,
            base_ref=args.base_ref,
            client=client,
            screen=screen_path,
            out_dir=out_dir,
            cache_db=args.cache_db,
            max_workers=args.max_workers,
            ledger_path=args.ledger,
            max_spend_usd=args.max_spend_usd,
            stability_certificate=stability_cert,
            on_progress=_log,
        )

    patch_path = out_dir / "candidate.patch"
    verdict_path = out_dir / "verdict.json"
    delta_str = (
        f"{verdict.quality_delta:+.4f}" if verdict.quality_delta is not None else "n/a"
    )
    _log(
        f"Confirm complete: tier={verdict.evidence_tier.value}, "
        f"promotable={verdict.promotable}, delta={delta_str}, "
        f"verdict={verdict_path}."
    )
    exit_code = int(ExitCode.OK)
    if not verdict.promotable:
        exit_code = (
            int(exit_code_for(verdict.failure_codes[0]))
            if verdict.failure_codes
            else int(exit_code_for(ErrorCode.INSUFFICIENT_EVIDENCE))
        )
    return (
        {
            "ok": verdict.promotable,
            "command": "confirm",
            "verdict_path": str(verdict_path),
            "candidate_patch_path": str(patch_path),
            "verdict": verdict.model_dump(mode="json"),
        },
        exit_code,
    )


def _add_common_replay_args(parser: argparse.ArgumentParser, *, phase: str) -> None:
    """Register shared replay, cache, client/mock, and budget options."""
    parser.add_argument(
        "--campaign",
        "--spec",
        dest="campaign",
        type=str,
        required=True,
        help="Path to campaign.yaml specification",
    )
    parser.add_argument(
        "--cache-db",
        type=str,
        default=None,
        help="Optional SQLite replay cache path (default: <out-dir>/replay_cache.sqlite)",
    )
    client_group = parser.add_mutually_exclusive_group()
    client_group.add_argument(
        "--client",
        type=str,
        default=None,
        help="Optional client spec 'module.path:callable_or_client' (defaults to LiteLLMClient)",
    )
    client_group.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic zero-network ClauseAwareMockClient (mutually exclusive with --client)",
    )
    parser.add_argument(
        "--max-spend-usd",
        type=float,
        default=None,
        help=f"Optional USD spend cap override for {phase} (defaults to campaign.max_spend_usd)",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Optional concurrent replay worker count (defaults to campaign.max_workers)",
    )
    parser.add_argument(
        "--prompt-cache",
        type=str,
        choices=("off", "auto", "anthropic"),
        default="off",
        help="Prompt caching mode for LiteLLMClient and pre-flight USD budgeting: off, auto, or anthropic (default: off)",
    )


def register_screen_confirm_subcommands(agent_sub: Any) -> None:
    """Register ``screen`` and ``confirm`` on ``agent_sub``."""
    # agent screen
    p_screen = agent_sub.add_parser(
        "screen",
        help="Run calibrated screening DoE and emit <= 4 KB RoundSummaryV1 + candidate.patch",
    )
    _add_common_replay_args(p_screen, phase="screening")
    p_screen.add_argument(
        "--repo",
        type=str,
        default=".",
        help="Target repository root containing campaign artifacts (default: .)",
    )
    p_screen.add_argument(
        "--screen",
        type=str,
        default=None,
        help="Path to screen.jsonl checkpoints (defaults to campaign.screen_path)",
    )
    p_screen.add_argument(
        "--out-dir",
        type=str,
        default=".",
        help="Output directory for round_summary.json, candidate.patch, and cache DB (default: .)",
    )
    p_screen.add_argument(
        "--round-id",
        type=str,
        default="round_01",
        help="Screening round identifier for cache env_id isolation (default: round_01)",
    )
    p_screen.add_argument(
        "--skip-triage",
        action="store_true",
        help="Skip 2x incumbent flakiness triage pass",
    )
    p_screen.add_argument(
        "--n-sign-flip",
        "--sign-flip",
        dest="n_sign_flip",
        type=int,
        default=2000,
        help="Rademacher sign-flip randomization draws (default: 2000)",
    )
    p_screen.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sign-flip randomization (default: 42)",
    )
    p_screen.set_defaults(_handler=lambda a: _run_handler(_handle_screen, a))

    # agent confirm
    p_confirm = agent_sub.add_parser(
        "confirm",
        help="Confirm candidate on withheld holdout split with idempotent holdout leases",
    )
    _add_common_replay_args(p_confirm, phase="confirmation")
    p_confirm.add_argument(
        "--repo",
        type=str,
        default=".",
        help="Target Git repository root containing committed campaign artifacts (default: .)",
    )
    p_confirm.add_argument(
        "--holdout",
        type=str,
        default=None,
        help="Path to holdout.jsonl checkpoints (defaults to campaign.holdout_path)",
    )
    p_confirm.add_argument(
        "--screen",
        type=str,
        default=None,
        help="Path to screen.jsonl for fail-closed session-disjointness verification (defaults to campaign.screen_path)",
    )
    p_confirm.add_argument(
        "--out-dir",
        type=str,
        default=".",
        help="Output directory for verdict.json, candidate.patch, and holdout ledger (default: .)",
    )
    p_confirm.add_argument(
        "--summary",
        type=str,
        default=None,
        help="Path to round_summary.json from screen (default: <out-dir>/round_summary.json)",
    )
    cand_group = p_confirm.add_mutually_exclusive_group()
    cand_group.add_argument(
        "--patch",
        type=str,
        default=None,
        help="Optional explicit unified diff candidate.patch path (mutually exclusive with --levels-json)",
    )
    cand_group.add_argument(
        "--levels-json",
        type=str,
        default=None,
        help="Optional explicit JSON object mapping factor_id -> 0|1 instead of reading round_summary.json",
    )
    p_confirm.add_argument(
        "--stability-certificate",
        type=str,
        default=None,
        help="Optional path to PromptStabilityCertificate JSON for Tier-2 stability-certified confirmation",
    )
    p_confirm.add_argument(
        "--ledger",
        type=str,
        default=None,
        help="Path to idempotent holdout lease ledger JSON (default: <out-dir>/holdout_ledger.json)",
    )
    p_confirm.add_argument(
        "--base-ref",
        type=str,
        default="HEAD",
        help="Committed Git ref matching the clean working tree artifacts (default: HEAD)",
    )
    p_confirm.set_defaults(_handler=lambda a: _run_handler(_handle_confirm, a))


__all__ = [
    "_handle_confirm",
    "_handle_screen",
    "register_screen_confirm_subcommands",
]
