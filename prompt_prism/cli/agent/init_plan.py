"""CLI handlers and parser registration for ``agent {demo, init, plan, schema}``."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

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

    out_path = Path(args.out)
    if out_path.exists() and out_path.is_dir():
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Output path '{out_path}' is a directory; expected a file path.",
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_text = yaml.safe_dump(
        campaign.model_dump(mode="json"), sort_keys=False, allow_unicode=True
    )
    out_path.write_text(yaml_text, encoding="utf-8")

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
    from ...agent.errors import AgentHarnessError, ErrorCode
    from ...agent.importers import load_checkpoints_jsonl
    from ...agent.runner import (
        ReplayArm,
        env_id_screen_control,
        estimate_run_cost,
        filter_eligible_checkpoints,
        make_default_payload_builder,
    )
    from ...agent.stats import enforce_session_independence, select_screening_design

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
    raw_screen = load_checkpoints_jsonl(screen_path)
    screen_cps, dropped_dups = enforce_session_independence(raw_screen, strict=False)
    design, arms = select_screening_design(campaign)

    _builder = make_default_payload_builder(campaign, repo_root)

    eligible_screen, dropped_incompat = filter_eligible_checkpoints(
        screen_cps, arms=arms, arm_payload_builder=_builder
    )
    cache_path = Path(args.cache_db) if args.cache_db else None
    if cache_path is not None and not cache_path.is_file():
        cache_path = None

    screen_cost = estimate_run_cost(
        campaign,
        arms,
        eligible_screen,
        repeats=1,
        env_id=env_id_screen_control(campaign.campaign_id, args.round_id),
        cache_path=cache_path,
        repo_root=repo_root,
        arm_payload_builder=_builder,
        max_spend_usd=args.max_spend_usd,
        enforce_budget=False,
    )

    n_holdout_sessions: int | None = None
    attainable_tier: str | None = None
    meets_target: bool | None = None
    holdout_cost_dict: Dict[str, Any] | None = None

    if args.holdout or campaign.holdout_path:
        holdout_path = _resolve_split_path(
            args.holdout,
            campaign.holdout_path,
            campaign_path=camp_path,
            repo_root=repo_root,
            label="holdout",
        )
        holdout_cps = load_checkpoints_jsonl(holdout_path)
        screen_sids = {cp.session_id for cp in eligible_screen}
        holdout_sids = {cp.session_id for cp in holdout_cps}
        if overlap := sorted(screen_sids & holdout_sids):
            raise AgentHarnessError.from_code(
                ErrorCode.SPLIT_LEAKAGE,
                f"Screen and holdout splits share {len(overlap)} session_id(s): {overlap[:5]}",
                {"overlap_sessions": overlap[:10]},
            )
        n_holdout_sessions = len(holdout_sids)
        attainable_tier = campaign.attainable_tier(n_holdout_sessions).value
        meets_target = campaign.meets_target_tier(n_holdout_sessions)
        inc_arm = ReplayArm(
            arm_id="incumbent", levels={f.factor_id: 1 for f in campaign.factors}
        )
        cand_arm = ReplayArm(
            arm_id="candidate", levels={f.factor_id: 0 for f in campaign.factors}
        )
        holdout_cost = estimate_run_cost(
            campaign,
            [inc_arm, cand_arm],
            holdout_cps,
            repeats=campaign.confirm_repeats,
            env_id="holdout:plan_preview",
            cache_path=cache_path,
            repo_root=repo_root,
            arm_payload_builder=_builder,
            max_spend_usd=args.max_spend_usd,
            enforce_budget=False,
        )
        holdout_cost_dict = holdout_cost.model_dump(mode="json")

    _log(
        f"Planned '{campaign.campaign_id}': design={design.plan_id} ({len(arms)} arms) x "
        f"{len(eligible_screen)} screen checkpoints, est_usd=${screen_cost.est_usd:.4f} "
        f"(within_budget={screen_cost.within_budget})."
    )
    return (
        {
            "ok": True,
            "command": "plan",
            "campaign_id": campaign.campaign_id,
            "spec_sha256": campaign.spec_sha256(),
            "design_plan_id": design.plan_id,
            "design_resolution": design.resolution,
            "num_factors": len(campaign.factors),
            "num_arms": len(arms),
            "n_screen_checkpoints": len(eligible_screen),
            "n_screen_sessions": len({cp.session_id for cp in eligible_screen}),
            "deduplicated_screen_ids": dropped_dups,
            "dropped_checkpoint_ids": dropped_incompat,
            "screen_cost_estimate": screen_cost.model_dump(mode="json"),
            "holdout_cost_estimate": holdout_cost_dict,
            "n_holdout_sessions": n_holdout_sessions,
            "target_evidence_tier": campaign.target_evidence_tier.value,
            "attainable_tier": attainable_tier,
            "meets_target_tier": meets_target,
            "within_budget": screen_cost.within_budget,
        },
        int(ExitCode.OK),
    )


def _handle_schema(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    from ...agent.business_impact import BusinessImpactReport, PortfolioBusinessImpact
    from ...agent.models import (
        CampaignSpecV1,
        CheckpointRecordV1,
        RoundSummaryV1,
        VerdictV1,
    )

    model_map: Dict[str, Any] = {
        "campaign": CampaignSpecV1,
        "checkpoint": CheckpointRecordV1,
        "round_summary": RoundSummaryV1,
        "verdict": VerdictV1,
        "business_impact": BusinessImpactReport,
        "business_portfolio": PortfolioBusinessImpact,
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
        help="Auto-slice SKILL.md, CLAUDE.md/AGENTS.md, or tools.json into campaign.yaml",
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
        choices=("skill_md", "instructions_md", "mcp_tools"),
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
        ),
        help=(
            "Agent contract model name to emit JSON Schema for "
            "(choices: campaign, checkpoint, round_summary, verdict, business_impact, business_portfolio)"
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
