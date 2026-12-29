"""CLI handlers and parser registration for ``agent {demo, init, plan, schema}``."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple, cast

from ...core.exit_codes import ExitCode
from .common import _load_campaign_yaml, _log, _resolve_split_path, _run_handler


def _handle_demo(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    from ...agent.mock import scaffold_demo_workspace

    out_dir = scaffold_demo_workspace(Path(args.out_dir)).resolve()
    skill_path = out_dir / "SKILL.md"
    screen_path = out_dir / "screen.jsonl"
    holdout_path = out_dir / "holdout.jsonl"
    audit_dir = out_dir / "audit"
    camp_path = audit_dir / "campaign.yaml"
    next_steps = [
        (
            f"prompt-prism agent init --repo {out_dir} --artifacts SKILL.md "
            f"--screen {screen_path} --holdout {holdout_path} "
            f"--equivalence-margin 0.10 --allow-uncovered-pruning --out {camp_path}"
        ),
        (
            f"prompt-prism agent screen --campaign {camp_path} "
            f"--repo {out_dir} --out-dir {audit_dir} --mock"
        ),
        (
            f"prompt-prism agent confirm --campaign {camp_path} "
            f"--repo {out_dir} --out-dir {audit_dir} --mock"
        ),
        (
            f"prompt-prism agent verify-promotion --repo {out_dir} --base-ref HEAD "
            f"--verdict {audit_dir / 'verdict.json'} --campaign {camp_path}"
        ),
    ]
    _log(f"Materialized 30/30 warehouse-query demo workspace in {out_dir}.")
    return (
        {
            "ok": True,
            "command": "demo",
            "out_dir": str(out_dir),
            "skill_path": str(skill_path),
            "screen_path": str(screen_path),
            "holdout_path": str(holdout_path),
            "next_steps": next_steps,
        },
        int(ExitCode.OK),
    )


def _handle_init(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    import yaml

    from ...agent.errors import AgentHarnessError, ErrorCode
    from ...agent.models import CampaignSpecV1, EvidenceTier, SurfaceType
    from ...agent.workspace import auto_slice_campaign

    repo_root = Path(args.repo).resolve()
    surface = SurfaceType(args.surface) if args.surface else None
    _log(f"Auto-slicing {len(args.artifacts)} artifact(s) in {repo_root}...")

    campaign = auto_slice_campaign(
        repo_root=repo_root,
        artifact_paths=list(args.artifacts),
        campaign_id=args.campaign_id,
        surface_type=surface,
        model_id=args.model,
        extra_lock_patterns=args.lock_pattern,
        mcp_granularity=args.mcp_granularity,
        max_heading_level=int(getattr(args, "max_heading_level", 3)),
    )

    updates: Dict[str, Any] = {
        "target_evidence_tier": EvidenceTier(args.target_tier),
        "max_spend_usd": float(args.max_spend_usd),
        "allow_uncovered_pruning": bool(
            getattr(args, "allow_uncovered_pruning", False)
        ),
        "min_confirm_sessions": None,
    }
    if args.equivalence_margin is not None:
        updates["equivalence_margin"] = float(args.equivalence_margin)
    if args.screen:
        updates["screen_path"] = str(args.screen)
    if args.holdout:
        updates["holdout_path"] = str(args.holdout)

    merged = campaign.model_dump(mode="json")
    merged.update(updates)
    campaign = CampaignSpecV1.model_validate(merged)

    from ...core.fs import atomic_write_text

    out_path = Path(args.out)
    if out_path.exists() and out_path.is_dir():
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Output path '{out_path}' is a directory; expected a file path.",
        )
    yaml_text = yaml.safe_dump(
        campaign.model_dump(mode="json"), sort_keys=False, allow_unicode=True
    )
    atomic_write_text(out_path, yaml_text, encoding="utf-8")

    _log(
        f"Wrote {out_path} ({len(campaign.factors)} mutable factor(s), "
        f"{len(campaign.immutable_spans)} locked immutable span(s))."
    )
    return (
        {
            "ok": True,
            "command": "init",
            "campaign_path": str(out_path),
            "campaign_id": campaign.campaign_id,
            "spec_sha256": campaign.spec_sha256(),
            "surface_type": campaign.surface_type.value,
            "artifact_paths": list(campaign.artifact_paths),
            "num_factors": len(campaign.factors),
            "num_immutable_spans": len(campaign.immutable_spans),
            "factor_ids": [f.factor_id for f in campaign.factors],
            "immutable_reasons": [s.reason for s in campaign.immutable_spans],
            "target_evidence_tier": campaign.target_evidence_tier.value,
            "min_confirm_sessions": campaign.min_confirm_sessions,
        },
        int(ExitCode.OK),
    )


def _handle_plan(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    from ...agent.audit import AgentAudit
    from ...agent.runner import prompt_cache_scope
    from ...runner.client import PromptCacheMode

    camp_path = Path(args.campaign).resolve()
    repo_root = Path(args.repo).resolve()
    campaign = _load_campaign_yaml(camp_path)
    prompt_cache = cast(
        PromptCacheMode, str(getattr(args, "prompt_cache", "off") or "off")
    )

    screen_path = _resolve_split_path(
        args.screen,
        campaign.screen_path,
        campaign_path=camp_path,
        repo_root=repo_root,
        label="screen",
    )
    holdout_path: Path | None = None
    if args.holdout or campaign.holdout_path:
        holdout_path = _resolve_split_path(
            args.holdout,
            campaign.holdout_path,
            campaign_path=camp_path,
            repo_root=repo_root,
            label="holdout",
        )

    audit = AgentAudit(repo_root=repo_root, campaign=campaign)
    with prompt_cache_scope(prompt_cache):
        plan = audit.plan(
            screen_path,
            holdout=holdout_path,
            cache_db=args.cache_db,
            round_id=args.round_id,
            max_spend_usd=args.max_spend_usd,
        )

    _log(
        f"Planned '{plan.campaign_id}': design={plan.design_plan_id} ({plan.num_arms} arms) x "
        f"{plan.n_screen_checkpoints} screen checkpoints, est_usd=${plan.screen_cost_estimate.est_usd:.4f} "
        f"(within_budget={plan.within_budget})."
    )
    return (
        {
            "ok": True,
            "command": "plan",
            "campaign_id": plan.campaign_id,
            "spec_sha256": plan.spec_sha256,
            "design_plan_id": plan.design_plan_id,
            "design_resolution": plan.design_resolution,
            "num_factors": plan.num_factors,
            "num_arms": plan.num_arms,
            "n_screen_checkpoints": plan.n_screen_checkpoints,
            "n_screen_sessions": plan.n_screen_sessions,
            "deduplicated_screen_ids": plan.deduplicated_screen_ids,
            "dropped_checkpoint_ids": plan.dropped_checkpoint_ids,
            "screen_cost_estimate": plan.screen_cost_estimate.model_dump(mode="json"),
            "holdout_cost_estimate": (
                plan.holdout_cost_estimate.model_dump(mode="json")
                if plan.holdout_cost_estimate is not None
                else None
            ),
            "n_holdout_sessions": plan.n_holdout_sessions,
            "target_evidence_tier": plan.target_evidence_tier.value,
            "attainable_tier": (
                plan.attainable_tier.value if plan.attainable_tier is not None else None
            ),
            "meets_target_tier": plan.meets_target_tier,
            "within_budget": plan.within_budget,
        },
        int(ExitCode.OK),
    )


def _handle_schema(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    from ...agent.business_impact import BusinessImpactReport, PortfolioBusinessImpact
    from ...agent.distill import DistillConfig, DistillResult
    from ...agent.epochs import EpochPlan, EpochRecordV1
    from ...agent.models import (
        CampaignSpecV1,
        CheckpointRecordV1,
        RoundSummaryV1,
        VerdictV1,
    )
    from ...agent.rca import RootCauseReport

    model_map: Dict[str, Any] = {
        "campaign": CampaignSpecV1,
        "checkpoint": CheckpointRecordV1,
        "round_summary": RoundSummaryV1,
        "verdict": VerdictV1,
        "business_impact": BusinessImpactReport,
        "business_portfolio": PortfolioBusinessImpact,
        "epoch_record": EpochRecordV1,
        "epoch_plan": EpochPlan,
        "distill_config": DistillConfig,
        "distill_result": DistillResult,
        "root_cause_report": RootCauseReport,
    }
    model_cls = model_map[args.model]
    raw_schema: Dict[str, Any] = model_cls.model_json_schema()
    schema: Dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        **raw_schema,
    }
    return (schema, int(ExitCode.OK))


def register_init_plan_subcommands(
    agent_sub: Any,
    *,
    tier_choices: Sequence[str],
    default_tier: str,
) -> None:
    """Register ``demo``, ``init``, ``plan``, and ``schema`` on ``agent_sub``."""
    # agent demo
    p_demo = agent_sub.add_parser(
        "demo",
        help="Materialize the packaged 30/30 warehouse-query fixture into an initialized Git repo for offline testing",
    )
    p_demo.add_argument(
        "--out-dir",
        type=str,
        default="./prism_demo",
        help="Target directory for the initialized demo Git workspace (default: ./prism_demo)",
    )
    p_demo.set_defaults(_handler=lambda a: _run_handler(_handle_demo, a))

    # agent init
    p_init = agent_sub.add_parser(
        "init",
        help="Auto-slice SKILL.md, CLAUDE.md/AGENTS.md, tools.json, or framework memory/XML surfaces into campaign.yaml",
    )
    p_init.add_argument(
        "--repo", type=str, default=".", help="Target repository root (default: .)"
    )
    p_init.add_argument(
        "--artifacts",
        nargs="+",
        required=True,
        help="Relative paths to target artifact files inside --repo",
    )
    p_init.add_argument(
        "--out",
        type=str,
        default="campaign.yaml",
        help="Output path for campaign.yaml (default: campaign.yaml)",
    )
    p_init.add_argument(
        "--campaign-id", type=str, default=None, help="Optional campaign ID"
    )
    p_init.add_argument(
        "--surface",
        type=str,
        choices=(
            "skill_md",
            "instructions_md",
            "mcp_tools",
            "adk_memory_json",
            "langmem_store_json",
            "agentforce_xml",
        ),
        default=None,
        help="Optional explicit surface type (auto-detected if omitted)",
    )
    p_init.add_argument(
        "--model",
        type=str,
        default="gemini/gemini-2.5-flash",
        help="Default LiteLLM model ID (default: gemini/gemini-2.5-flash)",
    )
    p_init.add_argument(
        "--screen", type=str, default=None, help="Optional screen.jsonl path"
    )
    p_init.add_argument(
        "--holdout", type=str, default=None, help="Optional holdout.jsonl path"
    )
    p_init.add_argument(
        "--target-tier",
        type=str,
        choices=list(tier_choices),
        default=default_tier,
        help="Target evidence tier (default: confirmation-validated)",
    )
    p_init.add_argument(
        "--max-spend-usd",
        type=float,
        default=50.0,
        help="Pre-flight USD spend cap (default: 50.0)",
    )
    p_init.add_argument(
        "--lock-pattern",
        action="append",
        default=None,
        metavar="REGEX",
        help="Repeatable regex pattern locking matching clauses into immutable_spans (default: none)",
    )
    p_init.add_argument(
        "--mcp-granularity",
        type=str,
        choices=("tool", "tail", "sentence"),
        default="tail",
        help="MCP tool description slicing granularity: tool, tail, or sentence (default: tail)",
    )
    p_init.add_argument(
        "--max-heading-level",
        type=int,
        choices=(1, 2, 3, 4, 5, 6),
        default=3,
        help="Maximum Markdown heading level to split into independent factors (1..6, default: 3)",
    )
    p_init.add_argument(
        "--equivalence-margin",
        type=float,
        default=None,
        help="Optional equivalence margin in (0, 1) for SAFE_TO_PRUNE TOST gating (default: 0.05)",
    )
    p_init.add_argument(
        "--allow-uncovered-pruning",
        action="store_true",
        help="Allow SAFE_TO_PRUNE verdicts when checkpoints lack per-factor target_tags/surface_tags coverage mapping (default: False, fail-closed)",
    )
    p_init.set_defaults(_handler=lambda a: _run_handler(_handle_init, a))

    # agent plan
    p_plan = agent_sub.add_parser(
        "plan",
        help="Preview screening DoE matrix, attainable evidence tier, and cache-aware USD bounds",
    )
    p_plan.add_argument(
        "--campaign",
        "--spec",
        dest="campaign",
        type=str,
        required=True,
        help="Path to campaign.yaml specification",
    )
    p_plan.add_argument(
        "--repo",
        type=str,
        default=".",
        help="Target repository root containing campaign artifacts (default: .)",
    )
    p_plan.add_argument(
        "--screen",
        type=str,
        default=None,
        help="Path to screen.jsonl checkpoints (defaults to campaign.screen_path)",
    )
    p_plan.add_argument(
        "--holdout",
        type=str,
        default=None,
        help="Path to holdout.jsonl checkpoints (defaults to campaign.holdout_path)",
    )
    p_plan.add_argument(
        "--round-id",
        type=str,
        default="round_01",
        help="Screening round identifier for cache env_id scoping (default: round_01)",
    )
    p_plan.add_argument(
        "--cache-db",
        type=str,
        default=None,
        help="Optional existing SQLite replay cache path for cache-aware cost estimation (default: none)",
    )
    p_plan.add_argument(
        "--max-spend-usd",
        type=float,
        default=None,
        help="Optional USD spend cap override for pre-flight budget check (defaults to campaign.max_spend_usd)",
    )
    p_plan.add_argument(
        "--prompt-cache",
        type=str,
        choices=("off", "auto", "anthropic"),
        default="off",
        help="Prompt caching mode for cache-aware pre-flight USD bounds: off, auto, or anthropic (default: off)",
    )
    p_plan.set_defaults(_handler=lambda a: _run_handler(_handle_plan, a))

    # agent schema
    p_schema = agent_sub.add_parser(
        "schema",
        help="Emit Draft 2020-12 Pydantic JSON Schema for an agent contract model to stdout",
    )
    p_schema.add_argument(
        "model",
        type=str,
        choices=(
            "campaign",
            "checkpoint",
            "round_summary",
            "verdict",
            "business_impact",
            "business_portfolio",
            "epoch_record",
            "epoch_plan",
            "distill_config",
            "distill_result",
            "root_cause_report",
        ),
        help=(
            "Agent contract model name to emit JSON Schema for "
            "(choices: campaign, checkpoint, round_summary, verdict, business_impact, "
            "business_portfolio, epoch_record, epoch_plan, distill_config, "
            "distill_result, root_cause_report)"
        ),
    )
    p_schema.set_defaults(_handler=lambda a: _run_handler(_handle_schema, a))


__all__ = [
    "_handle_demo",
    "_handle_init",
    "_handle_plan",
    "_handle_schema",
    "register_init_plan_subcommands",
]
