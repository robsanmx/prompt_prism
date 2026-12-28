"""CLI handler and parser registration for ``agent verify-promotion``."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

from ...agent._audit_verify import _apply_patch_in_temp_dir
from ...core.exit_codes import ExitCode
from .common import _log, _run_handler


def _handle_verify_promotion(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    from ...agent.audit import AgentAudit
    from ...agent.errors import AgentHarnessError, ErrorCode

    repo_root = Path(args.repo).resolve()

    verdict_path = Path(args.verdict) if args.verdict else (repo_root / "verdict.json")
    if not verdict_path.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Verdict file not found: {verdict_path}",
            {"verdict_path": str(verdict_path)},
        )

    patch_path = (
        Path(args.patch) if args.patch else (verdict_path.parent / "candidate.patch")
    )
    if not patch_path.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Candidate patch file not found: {patch_path}",
            {"patch_path": str(patch_path)},
        )

    if args.campaign:
        campaign_path = Path(args.campaign)
    else:
        campaign_path = verdict_path.parent / "campaign.yaml"
        if not campaign_path.is_file():
            raise AgentHarnessError.from_code(
                ErrorCode.SPAN_NOT_FOUND,
                f"Mandatory campaign.yaml not found at '{campaign_path}'; "
                "pass --campaign <path/to/campaign.yaml> so spec_sha256, locklist, "
                "and bundle boundaries can be verified fail-closed.",
                {
                    "expected_sibling_campaign": str(campaign_path),
                    "verdict_path": str(verdict_path),
                },
            )

    epoch_ledger = getattr(args, "epoch_ledger", None)
    holdout_ledger = getattr(args, "holdout_ledger", None)
    if epoch_ledger is not None or holdout_ledger is not None:
        from ...agent._audit_verify import (
            load_campaign_yaml,
            verify_promotion_artifacts,
        )

        result = verify_promotion_artifacts(
            repo_root,
            load_campaign_yaml(campaign_path),
            verdict_path,
            patch_path,
            base_ref=args.base_ref,
            min_tier=args.min_tier,
            epoch_ledger_path=epoch_ledger,
            holdout_ledger_path=holdout_ledger,
        )
    else:
        audit = AgentAudit.from_campaign(repo_root, campaign_path)
        result = audit.verify_promotion(
            verdict_path,
            patch_path,
            base_ref=args.base_ref,
            min_tier=args.min_tier,
        )

    _log(
        f"VERIFIED promotion for '{result.campaign_id}' at {result.base_ref} "
        f"({result.base_commit_sha[:10]}, tier={result.evidence_tier.value}, "
        f"{result.llm_calls} LLM calls)."
    )
    return (
        {
            "ok": True,
            "command": "verify-promotion",
            "verified": result.verified,
            "campaign_id": result.campaign_id,
            "base_ref": result.base_ref,
            "base_commit_sha": result.base_commit_sha,
            "evidence_tier": result.evidence_tier.value,
            "min_tier": result.min_tier.value,
            "verdict_sha256": result.verdict_id,
            "candidate_patch_sha256": result.candidate_patch_sha256,
            "llm_calls": result.llm_calls,
        },
        int(ExitCode.OK),
    )


def register_verify_subcommands(
    agent_sub: Any,
    *,
    tier_choices: Sequence[str],
    default_tier: str,
) -> None:
    """Register ``verify-promotion`` on ``agent_sub``."""
    p_verify = agent_sub.add_parser(
        "verify-promotion",
        help="Offline zero-LLM CI gate verifying verdict.json, candidate.patch, and git base closure",
    )
    p_verify.add_argument(
        "--repo", type=str, default=".", help="Target git repository root (default: .)"
    )
    p_verify.add_argument(
        "--base-ref",
        type=str,
        default="HEAD",
        help="Git ref used to verify base artifact closure via git show (default: HEAD)",
    )
    p_verify.add_argument(
        "--verdict",
        type=str,
        default=None,
        help="Path to verdict.json (default: <repo>/verdict.json)",
    )
    p_verify.add_argument(
        "--patch",
        type=str,
        default=None,
        help="Path to candidate.patch (default: sibling of verdict.json)",
    )
    p_verify.add_argument(
        "--campaign",
        "--spec",
        dest="campaign",
        type=str,
        default=None,
        help="Path to campaign.yaml for mandatory spec_sha256, locklist, and envelope checks (default: sibling campaign.yaml)",
    )
    p_verify.add_argument(
        "--min-tier",
        type=str,
        choices=list(tier_choices),
        default=default_tier,
        help="Minimum required evidence tier (default: confirmation-validated)",
    )
    p_verify.add_argument(
        "--epoch-ledger",
        type=str,
        default=None,
        help="Optional epoch_ledger.json path for offline verdict/partition lineage verification (default: none)",
    )
    p_verify.add_argument(
        "--holdout-ledger",
        type=str,
        default=None,
        help="Optional holdout_ledger.json path for offline holdout lease verification (default: none)",
    )
    p_verify.set_defaults(_handler=lambda a: _run_handler(_handle_verify_promotion, a))


__all__ = [
    "_apply_patch_in_temp_dir",
    "_handle_verify_promotion",
    "register_verify_subcommands",
]
