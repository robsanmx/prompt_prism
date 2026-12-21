"""CLI handlers and parser registration for ``agent {screen, confirm}``."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Tuple

from ...core.exit_codes import ExitCode
from .common import (
    _git_show_file,
    _load_campaign_yaml,
    _log,
    _resolve_client,
    _resolve_git_context,
    _resolve_split_path,
    _run_handler,
)


def _handle_screen(args: argparse.Namespace) -> Tuple[str, int]:
    from ...agent.importers import load_checkpoints_jsonl
    from ...agent.runner import (
        ReplayArm,
        SpendTracker,
        env_id_incumbent_triage,
        env_id_screen_control,
        run_replay_matrix,
    )
    from ...agent.stats import (
        VertexCheckResult,
        build_round_summary,
        check_synthesized_vertex,
        enforce_session_independence,
        run_screening_attribution,
        select_screening_design,
        triage_incumbent_flakiness,
    )
    from ...agent.workspace import emit_unified_diff, splice_campaign

    camp_path = Path(args.campaign).resolve()
    repo_root = Path(args.repo).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    campaign = _load_campaign_yaml(camp_path)
    screen_path = _resolve_split_path(
        args.screen,
        campaign.screen_path,
        campaign_path=camp_path,
        repo_root=repo_root,
        label="screen",
    )
    screen_cps, _ = enforce_session_independence(
        load_checkpoints_jsonl(screen_path), strict=False
    )
    client = _resolve_client(args.client, use_mock=bool(getattr(args, "mock", False)))
    cache_path = (
        Path(args.cache_db) if args.cache_db else (out_dir / "replay_cache.sqlite")
    )
    design, arms = select_screening_design(campaign)
    inc_levels = {f.factor_id: 1 for f in campaign.factors}
    inc_arm = ReplayArm(arm_id="incumbent", levels=inc_levels)

    total_cost = 0.0
    total_cells = 0
    total_cached = 0
    triage = None
    inc_control_cells = None
    effective_budget = float(
        campaign.max_spend_usd if args.max_spend_usd is None else args.max_spend_usd
    )
    spend_tracker = SpendTracker(budget_usd=effective_budget)

    if not args.skip_triage:
        _log(
            f"Running 2x incumbent flakiness triage on {len(screen_cps)} checkpoints..."
        )
        triage_run = run_replay_matrix(
            campaign,
            [inc_arm],
            screen_cps,
            repeats=2,
            env_id=env_id_incumbent_triage(),
            client=client,
            cache_path=cache_path,
            repo_root=repo_root,
            max_spend_usd=args.max_spend_usd,
            max_workers=args.max_workers,
            spend_tracker=spend_tracker,
        )
        triage = triage_incumbent_flakiness(
            triage_run.cells, screen_cps, campaign.scoring
        )
        inc_control_cells = [c for c in triage_run.cells if c.repeat_idx == 0]
        total_cost += triage_run.actual_cost_usd
        total_cells += len(triage_run.cells)
        total_cached += triage_run.cached_count

    screen_env = env_id_screen_control(campaign.campaign_id, args.round_id)
    _log(
        f"Running screening DoE ({design.plan_id}, {len(arms)} arms x {len(screen_cps)} checkpoints)..."
    )
    screen_run = run_replay_matrix(
        campaign,
        arms,
        screen_cps,
        repeats=1,
        env_id=screen_env,
        client=client,
        cache_path=cache_path,
        repo_root=repo_root,
        max_spend_usd=args.max_spend_usd,
        max_workers=args.max_workers,
        spend_tracker=spend_tracker,
    )
    total_cost += screen_run.actual_cost_usd
    total_cells += len(screen_run.cells)
    total_cached += screen_run.cached_count

    attribution = run_screening_attribution(
        campaign,
        screen_run.cells,
        screen_cps,
        n_sign_flip=int(args.n_sign_flip),
        seed=int(args.seed),
    )

    synth_levels = dict(attribution.synthesized_levels)
    if synth_levels == inc_levels:
        vertex = VertexCheckResult(
            status="SKIPPED",
            reason="Synthesized levels match incumbent; no clauses pruned.",
        )
    else:
        if inc_control_cells is None:
            inc_run = run_replay_matrix(
                campaign,
                [inc_arm],
                screen_cps,
                repeats=1,
                env_id=f"{screen_env}:incumbent",
                client=client,
                cache_path=cache_path,
                repo_root=repo_root,
                max_spend_usd=args.max_spend_usd,
                max_workers=args.max_workers,
                spend_tracker=spend_tracker,
            )
            inc_control_cells = inc_run.cells
            total_cost += inc_run.actual_cost_usd
            total_cells += len(inc_run.cells)
            total_cached += inc_run.cached_count

        vertex_arm = ReplayArm(arm_id="synthesized_vertex", levels=synth_levels)
        _log("Running active 1-arm synthesized-vertex check...")
        vertex_run = run_replay_matrix(
            campaign,
            [vertex_arm],
            screen_cps,
            repeats=1,
            env_id=f"{screen_env}:vertex",
            client=client,
            cache_path=cache_path,
            repo_root=repo_root,
            max_spend_usd=args.max_spend_usd,
            max_workers=args.max_workers,
            spend_tracker=spend_tracker,
        )
        total_cost += vertex_run.actual_cost_usd
        total_cells += len(vertex_run.cells)
        total_cached += vertex_run.cached_count
        vertex = check_synthesized_vertex(
            campaign,
            inc_control_cells,
            vertex_run.cells,
            screen_cps,
            expected_additive_delta=attribution.expected_additive_delta,
            expected_additive_se=attribution.expected_additive_se,
            raise_on_conflict=False,
        )

    mod_files = splice_campaign(campaign, repo_root, synth_levels)
    patch_text = emit_unified_diff(repo_root, mod_files)
    patch_path = out_dir / "candidate.patch"
    patch_path.write_text(patch_text, encoding="utf-8")

    summary_path = out_dir / "round_summary.json"
    summary = build_round_summary(
        campaign,
        args.round_id,
        attribution,
        vertex=vertex,
        triage=triage,
        cost_usd=round(total_cost, 6),
        cache_hit_ratio=(total_cached / total_cells) if total_cells > 0 else 0.0,
        artifact_paths={
            "candidate_patch": str(patch_path),
            "round_summary": str(summary_path),
        },
    )
    compact_json = summary.to_bounded_json()
    summary_path.write_text(compact_json + "\n", encoding="utf-8")

    _log(
        f"Screen complete: vertex={vertex.status}, patch={patch_path}, "
        f"summary={summary_path} ({len(compact_json.encode('utf-8'))} bytes)."
    )
    return compact_json, int(ExitCode.OK)


def _handle_confirm(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    from ...agent.errors import AgentHarnessError, ErrorCode, exit_code_for
    from ...agent.importers import load_checkpoints_jsonl
    from ...agent.models import (
        FactorDecision,
        RoundSummaryV1,
        canonical_bundle_sha256,
        canonical_partition_sha256,
    )
    from ...agent.runner import ReplayArm, env_id_holdout, run_replay_matrix
    from ...agent.stats import (
        VertexCheckResult,
        acquire_holdout_lease,
        enforce_session_independence,
        evaluate_confirmation,
        required_confirmation_slices,
    )
    from ...agent.workspace import emit_unified_diff, read_repo_file, splice_campaign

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
    holdout_cps, _ = enforce_session_independence(
        load_checkpoints_jsonl(holdout_path), strict=True
    )

    if args.screen or campaign.screen_path:
        screen_path = _resolve_split_path(
            args.screen,
            campaign.screen_path,
            campaign_path=camp_path,
            repo_root=repo_root,
            label="screen",
        )
        screen_sids = {cp.session_id for cp in load_checkpoints_jsonl(screen_path)}
        holdout_sids = {cp.session_id for cp in holdout_cps}
        if overlap := sorted(screen_sids & holdout_sids):
            raise AgentHarnessError.from_code(
                ErrorCode.SPLIT_LEAKAGE,
                f"Holdout split overlaps screen split on {len(overlap)} session_id(s): {overlap[:5]}",
                {"overlap_sessions": overlap[:10]},
            )

    summary_path = (
        Path(args.summary) if args.summary else (out_dir / "round_summary.json")
    )
    summary: Any = None
    if summary_path.is_file():
        summary = RoundSummaryV1.model_validate_json(
            summary_path.read_text(encoding="utf-8")
        )

    factor_decisions: Dict[str, FactorDecision] = {}
    vertex_result: Any = None
    if args.levels_json:
        raw_lvls = json.loads(args.levels_json)
        if not isinstance(raw_lvls, dict):
            raise AgentHarnessError.from_code(
                ErrorCode.INVALID_SCHEMA,
                "--levels-json must decode to a JSON object mapping factor_id -> 0|1.",
            )
        selected_levels = {str(k): int(v) for k, v in raw_lvls.items()}
    elif summary is not None:
        selected_levels = dict(summary.synthesized_levels)
        factor_decisions = {f.factor_id: f.decision for f in summary.factors}
        if summary.vertex_status == "VERTEX_CONFLICT":
            v_codes = [ErrorCode.VERTEX_CONFLICT]
            if summary.safety_regressions > 0:
                v_codes.append(ErrorCode.SAFETY_REGRESSION)
            vertex_result = VertexCheckResult(
                status="VERTEX_CONFLICT",
                vertex_delta=summary.vertex_delta or 0.0,
                safety_regressions=summary.safety_regressions,
                failure_codes=v_codes,
                reason="Carry-forward VERTEX_CONFLICT from round_summary.json",
            )
        elif (
            summary.vertex_status == "SAFETY_REGRESSION"
            or summary.safety_regressions > 0
        ):
            vertex_result = VertexCheckResult(
                status="SAFETY_REGRESSION",
                vertex_delta=summary.vertex_delta or 0.0,
                safety_regressions=summary.safety_regressions,
                failure_codes=[ErrorCode.SAFETY_REGRESSION],
                reason="Carry-forward SAFETY_REGRESSION from round_summary.json",
            )
    else:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"No round_summary.json found at '{summary_path}' and --levels-json not provided.",
        )

    available_slices = sorted({cp.slice_id for cp in holdout_cps})
    req_slices = required_confirmation_slices(
        campaign, selected_levels, available_slices=available_slices
    )
    eval_cps = [cp for cp in holdout_cps if cp.slice_id in set(req_slices)]
    if not set(req_slices).issubset({cp.slice_id for cp in eval_cps}):
        raise AgentHarnessError.from_code(
            ErrorCode.BLAST_RADIUS_UNCOVERED,
            f"Holdout split missing required confirmation slice(s): {req_slices}.",
            {"required_slices": req_slices, "available_slices": available_slices},
        )

    git_top, prefix, base_commit_sha = _resolve_git_context(repo_root, args.base_ref)
    base_files: Dict[str, str] = {}
    for rel in campaign.artifact_paths:
        _, disk = read_repo_file(repo_root, rel)
        committed = _git_show_file(git_top, base_commit_sha, f"{prefix}{rel}")
        if disk != committed:
            raise AgentHarnessError.from_code(
                ErrorCode.STALE_BASE_REF,
                f"Working tree file '{rel}' differs from committed --base-ref '{args.base_ref}'; commit or stash before confirming.",
                {"file_path": rel, "base_ref": args.base_ref},
            )
        base_files[rel] = committed

    mod_files = splice_campaign(campaign, repo_root, selected_levels)
    patch_text = emit_unified_diff(repo_root, mod_files)
    patch_path = out_dir / "candidate.patch"
    patch_path.write_text(patch_text, encoding="utf-8")

    base_bundle_sha = canonical_bundle_sha256(base_files)
    cand_bundle_sha = canonical_bundle_sha256(mod_files)
    patch_sha = hashlib.sha256(patch_path.read_bytes()).hexdigest()
    holdout_part_sha = canonical_partition_sha256(eval_cps)

    ledger_path = (
        Path(args.ledger) if args.ledger else (out_dir / "holdout_ledger.json")
    )
    lease = acquire_holdout_lease(
        ledger_path,
        holdout_partition_sha256=holdout_part_sha,
        candidate_sha256=cand_bundle_sha,
        model_id=campaign.model_id,
        decoding_sha256=campaign.decoding_sha256(),
        max_holdout_reads=campaign.max_holdout_reads,
    )
    _log(
        f"Holdout lease {lease.lease_id} (slot {lease.slot_index}/{lease.max_slots}, "
        f"reused={lease.reused}); running {campaign.confirm_repeats}x paired confirmation "
        f"on {len(eval_cps)} checkpoints..."
    )

    client = _resolve_client(args.client, use_mock=bool(getattr(args, "mock", False)))
    cache_path = (
        Path(args.cache_db) if args.cache_db else (out_dir / "replay_cache.sqlite")
    )
    inc_arm = ReplayArm(
        arm_id="incumbent", levels={f.factor_id: 1 for f in campaign.factors}
    )
    cand_arm = ReplayArm(arm_id="candidate", levels=selected_levels)
    run_res = run_replay_matrix(
        campaign,
        [inc_arm, cand_arm],
        eval_cps,
        repeats=campaign.confirm_repeats,
        env_id=env_id_holdout(lease.lease_id),
        client=client,
        cache_path=cache_path,
        repo_root=repo_root,
        max_spend_usd=args.max_spend_usd,
        max_workers=args.max_workers,
    )

    inc_cells = [c for c in run_res.cells if c.arm_id == "incumbent"]
    cand_cells = [c for c in run_res.cells if c.arm_id == "candidate"]

    verdict = evaluate_confirmation(
        campaign,
        inc_cells,
        cand_cells,
        eval_cps,
        base_commit_sha=base_commit_sha,
        base_bundle_sha256=base_bundle_sha,
        candidate_bundle_sha256=cand_bundle_sha,
        candidate_patch_sha256=patch_sha,
        selected_levels=selected_levels,
        factor_decisions=factor_decisions,
        holdout_lease=lease,
        vertex_result=vertex_result,
        required_slices=req_slices,
        screening_noise_floor_rms=(
            summary.noise_floor_rms if summary is not None else None
        ),
    )
    verdict = verdict.model_copy(
        update={
            "metadata": {
                "artifact_paths": list(campaign.artifact_paths),
                "cost_usd": run_res.actual_cost_usd,
                "cache_hit_ratio": run_res.cache_hit_ratio,
            }
        }
    )

    verdict_path = out_dir / "verdict.json"
    verdict_path.write_text(verdict.model_dump_json(indent=2) + "\n", encoding="utf-8")

    _log(
        f"Confirm complete: tier={verdict.evidence_tier.value}, "
        f"promotable={verdict.promotable}, delta={verdict.quality_delta:+.4f}, "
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
    p_confirm.add_argument(
        "--levels-json",
        type=str,
        default=None,
        help="Optional explicit JSON object mapping factor_id -> 0|1 instead of reading round_summary.json",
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
