"""CLI handlers and parser registration for ``agent {distill, consolidate}``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

from ...core.exit_codes import ExitCode
from .common import (
    _load_campaign_yaml,
    _log,
    _resolve_client,
    _resolve_optional_client,
    _resolve_split_path,
    _run_handler,
)

_MAX_CLI_JSON_BYTES = 4096


def _compact_bounded_json(
    payload: Dict[str, Any], *, max_bytes: int = _MAX_CLI_JSON_BYTES
) -> str:
    """Serialize ``payload`` compactly to UTF-8 JSON guaranteed ``<= max_bytes``."""
    from ...agent.errors import AgentHarnessError, ErrorCode

    out = dict(payload)

    def _encode(obj: Dict[str, Any]) -> str:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    encoded = _encode(out)
    if len(encoded.encode("utf-8")) <= max_bytes:
        return encoded

    for trim_key in (
        "warnings",
        "accepted_factor_ids",
        "selected_levels",
        "artifact_paths",
        "failure_codes",
    ):
        if trim_key in out and out[trim_key]:
            out[trim_key] = {} if isinstance(out[trim_key], dict) else []
            out["truncated"] = True
            encoded = _encode(out)
            if len(encoded.encode("utf-8")) <= max_bytes:
                return encoded

    if len(encoded.encode("utf-8")) > max_bytes:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"CLI JSON payload ({len(encoded.encode('utf-8'))} bytes) exceeds hard bound of {max_bytes} bytes even after compaction.",
            {"size_bytes": len(encoded.encode("utf-8")), "max_bytes": max_bytes},
        )
    return encoded


def _parse_operations_arg(raw_ops: Any) -> Tuple[Any, ...]:
    """Parse ``--operations`` CLI values (comma-separated or repeated) into ``FactorOperation`` tuple."""
    from ...agent.errors import AgentHarnessError, ErrorCode
    from ...agent.models import FactorOperation

    if not raw_ops:
        return (FactorOperation.ADD, FactorOperation.REPLACE)
    tokens: list[str] = []
    items = [raw_ops] if isinstance(raw_ops, str) else list(raw_ops)
    for item in items:
        for part in str(item).split(","):
            s = part.strip().lower()
            if s:
                tokens.append(s)
    if not tokens:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            "--operations must specify at least one of: add, replace, prune.",
        )
    parsed: list[FactorOperation] = []
    for tok in tokens:
        try:
            parsed.append(FactorOperation(tok))
        except ValueError as exc:
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                f"Invalid --operations entry {tok!r}; expected one of: add, replace, prune.",
            ) from exc
    return tuple(dict.fromkeys(parsed))


def _load_optional_stability_cert(cert_path_raw: str | None) -> Any:
    if not cert_path_raw:
        return None
    from ...agent.errors import AgentHarnessError, ErrorCode

    cert_path = Path(cert_path_raw).resolve()
    if not cert_path.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Stability certificate JSON file not found: '{cert_path}'.",
            {"stability_certificate": str(cert_path)},
        )
    try:
        return json.loads(cert_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Invalid JSON in --stability-certificate '{cert_path}': {exc}",
        ) from exc


def _build_distill_config(args: argparse.Namespace) -> Any:
    from pydantic import ValidationError

    from ...agent.distill import DistillConfig
    from ...agent.errors import AgentHarnessError, ErrorCode

    raw_patterns = getattr(args, "tool_error_patterns", None)
    raw_ignored = getattr(args, "ignored_tool_names", None)
    try:
        return DistillConfig(
            max_proposals=int(args.max_proposals),
            max_proposal_tokens=int(args.max_proposal_tokens),
            max_total_added_tokens=int(args.max_total_added_tokens),
            max_total_factors=int(args.max_total_factors),
            min_cluster_failures=int(args.min_cluster_failures),
            operations=_parse_operations_arg(getattr(args, "operations", None)),
            allow_mock_fallback=bool(getattr(args, "allow_mock_fallback", False)),
            include_tool_output_errors=bool(
                getattr(args, "include_tool_output_errors", False)
            ),
            tool_error_patterns=tuple(raw_patterns) if raw_patterns is not None else (),
            ignored_tool_names=tuple(raw_ignored) if raw_ignored is not None else (),
        )
    except ValidationError as exc:
        first_msg = exc.errors()[0]["msg"] if exc.errors() else str(exc)
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Invalid distillation configuration: {first_msg}",
        ) from exc


def _handle_distill(args: argparse.Namespace) -> Tuple[str, int]:
    from ...agent.audit import AgentAudit

    camp_path = Path(args.campaign).resolve()
    repo_root = Path(args.repo).resolve()
    campaign = _load_campaign_yaml(camp_path)
    screen_path = _resolve_split_path(
        args.screen,
        campaign.screen_path,
        campaign_path=camp_path,
        repo_root=repo_root,
        label="screen",
    )
    use_mock = bool(getattr(args, "mock", False))
    client = None if use_mock else _resolve_client(args.client, use_mock=False)
    config = _build_distill_config(args)

    audit = AgentAudit(repo_root=repo_root, campaign=campaign)
    res = audit.distill(
        screen_path,
        client=client,
        mock=use_mock,
        config=config,
        out_campaign_path=args.out,
    )
    rca_report = res.distill_result.rca_report
    root_failure_count = (
        rca_report.total_root_failures if rca_report is not None else 0
    )
    cascaded_symptom_count = (
        rca_report.total_cascaded_symptoms if rca_report is not None else 0
    )
    _log(
        f"Distill complete: accepted={res.accepted_count}, rejected={res.rejected_count}, "
        f"added_tokens={res.estimated_added_tokens}, root_failures={root_failure_count}, "
        f"cascaded_symptoms={cascaded_symptom_count}, campaign={res.campaign_path}."
    )
    payload: Dict[str, Any] = {
        "ok": True,
        "command": "distill",
        "campaign_id": res.campaign.campaign_id,
        "spec_sha256": res.campaign.spec_sha256(),
        "campaign_path": str(res.campaign_path) if res.campaign_path else None,
        "accepted_count": res.accepted_count,
        "rejected_count": res.rejected_count,
        "estimated_added_tokens": res.estimated_added_tokens,
        "total_factors": len(res.campaign.factors),
        "root_failure_count": root_failure_count,
        "cascaded_symptom_count": cascaded_symptom_count,
        "accepted_factor_ids": [
            f.factor_id for f in res.distill_result.accepted_factors
        ],
        "warnings": list(res.warnings),
    }
    return _compact_bounded_json(payload), int(ExitCode.OK)


def _handle_consolidate(args: argparse.Namespace) -> Tuple[str, int]:
    from ...agent.audit import AgentAudit
    from ...agent.errors import ErrorCode, exit_code_for

    camp_path = Path(args.campaign).resolve()
    repo_root = Path(args.repo).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    campaign = _load_campaign_yaml(camp_path)

    ledger_path = (
        Path(args.epoch_ledger).resolve()
        if args.epoch_ledger
        else (out_dir / "epoch_ledger.json")
    )
    incoming_path: Path | None = None
    if args.incoming:
        incoming_path = _resolve_split_path(
            args.incoming,
            None,
            campaign_path=camp_path,
            repo_root=repo_root,
            label="incoming",
        )

    active_holdout_path: Path | None = None
    if getattr(args, "active_holdout", None):
        active_holdout_path = _resolve_split_path(
            args.active_holdout,
            None,
            campaign_path=camp_path,
            repo_root=repo_root,
            label="active-holdout",
        )
    previous_holdout_path: Path | None = None
    if getattr(args, "previous_holdout", None):
        previous_holdout_path = _resolve_split_path(
            args.previous_holdout,
            None,
            campaign_path=camp_path,
            repo_root=repo_root,
            label="previous-holdout",
        )
    stability_cert = _load_optional_stability_cert(
        getattr(args, "stability_certificate", None)
    )

    use_mock = bool(getattr(args, "mock", False))
    client = None if use_mock else _resolve_client(args.client, use_mock=False)
    distill_client = _resolve_optional_client(getattr(args, "distill_client", None))
    distill_cfg = _build_distill_config(args)

    audit = AgentAudit(repo_root=repo_root, campaign=campaign)
    res = audit.consolidate(
        incoming_path,
        epoch_ledger_path=ledger_path,
        out_dir=out_dir,
        base_ref=args.base_ref,
        distill=not bool(args.no_distill),
        distill_config=distill_cfg,
        base_alpha=getattr(args, "base_alpha", None),
        holdout_fraction=float(args.holdout_fraction),
        min_holdout_sessions=int(args.min_holdout_sessions),
        max_replay_sessions=args.max_replay_sessions,
        alpha_policy=args.alpha_policy,
        max_reuse_budget=int(args.max_reuse_budget),
        seed=int(args.seed),
        client=client,
        distill_client=distill_client,
        mock=use_mock,
        cache_db=args.cache_db,
        n_sign_flip=int(args.n_sign_flip),
        max_spend_usd=args.max_spend_usd,
        max_workers=args.max_workers,
        skip_triage=bool(args.skip_triage),
        verify=not bool(args.no_verify),
        min_verify_tier=getattr(args, "min_verify_tier", None),
        active_holdout_checkpoints=active_holdout_path,
        previous_holdout_checkpoints=previous_holdout_path,
        stability_certificate=stability_cert,
        on_progress=_log,
    )

    verdict = res.verdict
    rec = res.epoch_record
    _log(
        f"Consolidate {rec.epoch_id} complete: tier={verdict.evidence_tier.value}, "
        f"promotable={res.promotable}, verified={res.verified}, "
        f"effective_alpha={rec.effective_alpha:.4g}."
    )

    is_noop = (
        not verdict.promotable
        and verdict.failure_codes == [ErrorCode.NO_OP_PATCH]
    )
    exit_code = int(ExitCode.OK)
    if not verdict.promotable and not is_noop:
        exit_code = (
            int(exit_code_for(verdict.failure_codes[0]))
            if verdict.failure_codes
            else int(exit_code_for(ErrorCode.INSUFFICIENT_EVIDENCE))
        )

    payload: Dict[str, Any] = {
        "ok": True if is_noop else res.promotable,
        "command": "consolidate",
        "noop": is_noop,
        "epoch_id": rec.epoch_id,
        "epoch_index": rec.epoch_index,
        "campaign_id": res.campaign.campaign_id,
        "spec_sha256": res.campaign.spec_sha256(),
        "promotable": res.promotable,
        "verified": res.verified,
        "evidence_tier": verdict.evidence_tier.value,
        "effective_alpha": rec.effective_alpha,
        "alpha_policy": rec.alpha_policy.value,
        "holdout_reused": rec.holdout_reused,
        "quality_delta": verdict.quality_delta,
        "token_delta": verdict.token_delta,
        "safety_passed": verdict.safety_passed,
        "failure_codes": [c.value for c in verdict.failure_codes],
        "accepted_proposals": res.distill.accepted_count if res.distill else 0,
        "rejected_proposals": res.distill.rejected_count if res.distill else 0,
        "vertex_status": res.screen.vertex.status,
        "n_screen_sessions": len(rec.screen_session_ids),
        "n_holdout_sessions": len(rec.holdout_session_ids),
        "selected_levels": dict(verdict.selected_levels),
        "artifact_paths": {
            "campaign": str(res.campaign_path) if res.campaign_path else "",
            "candidate_patch": str(res.patch_path) if res.patch_path else "",
            "round_summary": str(res.summary_path) if res.summary_path else "",
            "verdict": str(res.verdict_path) if res.verdict_path else "",
            "epoch_ledger": str(res.epoch_ledger_path),
        },
    }
    return _compact_bounded_json(payload), exit_code


def _add_distill_limit_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-proposals",
        type=int,
        default=4,
        help="Maximum number of candidate proposals accepted per distillation round (default: 4)",
    )
    parser.add_argument(
        "--max-proposal-tokens",
        type=int,
        default=120,
        help="Maximum token cap per distilled candidate proposal (default: 120)",
    )
    parser.add_argument(
        "--max-total-added-tokens",
        type=int,
        default=400,
        help="Maximum cumulative added tokens across all distilled proposals (default: 400)",
    )
    parser.add_argument(
        "--max-total-factors",
        type=int,
        default=16,
        help="Maximum total factors in the merged campaign (default: 16)",
    )
    parser.add_argument(
        "--min-cluster-failures",
        type=int,
        default=1,
        help="Minimum failures required to emit a failure cluster (default: 1)",
    )
    parser.add_argument(
        "--operations",
        nargs="+",
        default=None,
        help="Allowed distillation operations: add, replace, prune (space- or comma-separated; default: add replace)",
    )
    parser.add_argument(
        "--allow-mock-fallback",
        action="store_true",
        help="Permit fallback to deterministic offline mock distiller when live distillation client is omitted",
    )
    parser.add_argument(
        "--include-tool-output-errors",
        action="store_true",
        default=False,
        help="Opt-in scan of role='tool' outputs for conservative built-in crash signals during trajectory RCA",
    )
    parser.add_argument(
        "--tool-error-pattern",
        dest="tool_error_patterns",
        action="append",
        default=None,
        metavar="REGEX",
        help="Repeatable ReDoS-safe regex matching custom harness tool-output errors (case-insensitive)",
    )
    parser.add_argument(
        "--ignored-tool",
        dest="ignored_tool_names",
        action="append",
        default=None,
        metavar="TOOL_NAME",
        help="Repeatable read-only/lookup tool name excluded from tool-output crash scanning",
    )


def register_consolidate_subcommands(
    agent_sub: Any, *, tier_choices: Any = None
) -> None:
    """Register ``distill`` and ``consolidate`` on ``agent_sub``."""
    # agent distill
    p_distill = agent_sub.add_parser(
        "distill",
        help="Screen-only holdout-firewalled distillation of candidate ADD/REPLACE rules into campaign.yaml",
    )
    p_distill.add_argument(
        "--campaign",
        "--spec",
        dest="campaign",
        type=str,
        required=True,
        help="Path to base campaign.yaml specification",
    )
    p_distill.add_argument(
        "--repo",
        type=str,
        default=".",
        help="Target repository root containing campaign artifacts (default: .)",
    )
    p_distill.add_argument(
        "--screen",
        type=str,
        default=None,
        help="Path to screen.jsonl checkpoints (defaults to campaign.screen_path; never holdout)",
    )
    p_distill.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output path to write the enriched campaign.yaml (default: none)",
    )
    d_client_group = p_distill.add_mutually_exclusive_group()
    d_client_group.add_argument(
        "--client",
        type=str,
        default=None,
        help="Optional client spec 'module.path:callable_or_client' for LLM proposal generation",
    )
    d_client_group.add_argument(
        "--mock",
        action="store_true",
        help="Generate deterministic zero-network candidate proposals offline (mutually exclusive with --client)",
    )
    _add_distill_limit_args(p_distill)
    p_distill.set_defaults(_handler=lambda a: _run_handler(_handle_distill, a))

    # agent consolidate
    p_cons = agent_sub.add_parser(
        "consolidate",
        help="Run one complete sleep-time consolidation epoch (rolling holdout -> distill -> screen -> confirm -> verify)",
    )
    p_cons.add_argument(
        "--campaign",
        "--spec",
        dest="campaign",
        type=str,
        required=True,
        help="Path to base campaign.yaml specification",
    )
    p_cons.add_argument(
        "--repo",
        type=str,
        default=".",
        help="Target Git repository root containing committed campaign artifacts (default: .)",
    )
    p_cons.add_argument(
        "--incoming",
        type=str,
        default=None,
        help="Path to incoming checkpoints JSONL for this epoch (omit only on low-traffic holdout reuse)",
    )
    p_cons.add_argument(
        "--epoch-ledger",
        type=str,
        default=None,
        help="Path to rolling epoch holdout ledger JSON (default: <out-dir>/epoch_ledger.json)",
    )
    p_cons.add_argument(
        "--out-dir",
        type=str,
        default=".",
        help="Output directory for epoch splits, campaign.yaml, round_summary.json, candidate.patch, and verdict.json (default: .)",
    )
    p_cons.add_argument(
        "--base-ref",
        type=str,
        default="HEAD",
        help="Committed Git ref matching the clean working tree artifacts (default: HEAD)",
    )
    p_cons.add_argument(
        "--no-distill",
        action="store_true",
        help="Skip upstream distillation and screen only the existing campaign factors",
    )
    _add_distill_limit_args(p_cons)
    p_cons.add_argument(
        "--alpha-policy",
        type=str,
        choices=("fresh_only", "bonferroni", "geometric"),
        default="fresh_only",
        help="Holdout reuse alpha-spending policy (default: fresh_only)",
    )
    p_cons.add_argument(
        "--max-reuse-budget",
        type=int,
        default=1,
        help="Maximum total uses of an active holdout partition under bonferroni/geometric (default: 1)",
    )
    p_cons.add_argument(
        "--holdout-fraction",
        type=float,
        default=0.5,
        help="Fraction of brand-new sessions routed to fresh holdout in (0, 1) (default: 0.5)",
    )
    p_cons.add_argument(
        "--min-holdout-sessions",
        type=int,
        default=1,
        help="Minimum fresh holdout sessions required before triggering alpha-spending fallback (default: 1)",
    )
    p_cons.add_argument(
        "--max-replay-sessions",
        type=int,
        default=None,
        help="Optional cap on retired holdout sessions demoted into screen_t (default: unlimited)",
    )
    p_cons.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for epoch splitting and sign-flip randomization (default: 42)",
    )
    p_cons.add_argument(
        "--n-sign-flip",
        "--sign-flip",
        dest="n_sign_flip",
        type=int,
        default=2000,
        help="Rademacher sign-flip randomization draws (default: 2000)",
    )
    p_cons.add_argument(
        "--skip-triage",
        action="store_true",
        help="Skip 2x incumbent flakiness triage pass during screening",
    )
    p_cons.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip post-confirmation offline zero-LLM verify-promotion check",
    )
    c_client_group = p_cons.add_mutually_exclusive_group()
    c_client_group.add_argument(
        "--client",
        type=str,
        default=None,
        help="Optional client spec 'module.path:callable_or_client' for replay (defaults to LiteLLMClient)",
    )
    c_client_group.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic zero-network mock distillation and replay (mutually exclusive with --client)",
    )
    p_cons.add_argument(
        "--distill-client",
        type=str,
        default=None,
        help="Optional dedicated client spec 'module.path:callable_or_client' for upstream distillation",
    )
    p_cons.add_argument(
        "--cache-db",
        type=str,
        default=None,
        help="Optional SQLite replay cache path (default: <out-dir>/replay_cache.sqlite)",
    )
    p_cons.add_argument(
        "--max-spend-usd",
        type=float,
        default=None,
        help="Optional USD spend cap override (defaults to campaign.max_spend_usd)",
    )
    p_cons.add_argument(
        "--base-alpha",
        type=float,
        default=None,
        help="Optional base alpha override for epoch alpha-spending schedule (defaults to campaign.alpha)",
    )
    p_cons.add_argument(
        "--min-verify-tier",
        type=str,
        choices=list(tier_choices) if tier_choices else None,
        default=None,
        help="Optional minimum EvidenceTier required by post-confirmation offline verify-promotion",
    )
    p_cons.add_argument(
        "--active-holdout",
        type=str,
        default=None,
        help="Optional explicit active holdout checkpoints JSONL path for low-traffic holdout reuse",
    )
    p_cons.add_argument(
        "--previous-holdout",
        type=str,
        default=None,
        help="Optional explicit previous holdout checkpoints JSONL path to demote into screen_t",
    )
    p_cons.add_argument(
        "--stability-certificate",
        type=str,
        default=None,
        help="Optional path to PromptStabilityCertificate JSON for Tier-2 stability-certified consolidation",
    )
    p_cons.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Optional concurrent replay worker count (defaults to campaign.max_workers)",
    )
    p_cons.set_defaults(_handler=lambda a: _run_handler(_handle_consolidate, a))


__all__ = [
    "_handle_consolidate",
    "_handle_distill",
    "register_consolidate_subcommands",
]
