"""CLI subcommands for ``prism agent`` / ``prompt-prism agent`` (stdlib-only top-level imports)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, NoReturn, Sequence, Tuple


def _missing_subcommand(parser: argparse.ArgumentParser) -> NoReturn:
    parser.print_help(sys.stderr)
    sys.exit(2)


def _log(message: str) -> None:
    """Write human-readable progress exclusively to stderr."""
    print(f"[prism agent] {message}", file=sys.stderr)


def _emit_json(payload: Dict[str, Any], *, compact: bool = False) -> None:
    """Emit structured machine-readable JSON exclusively to stdout."""
    if compact:
        print(json.dumps(payload, separators=(",", ":"), sort_keys=True))
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


def _run_handler(
    fn: Callable[[argparse.Namespace], Tuple[Any, int]],
    args: argparse.Namespace,
) -> None:
    """Run an agent CLI handler with deterministic JSON stdout + exit codes."""
    from pydantic import ValidationError

    from ..agent.errors import AgentHarnessError, ErrorCode

    try:
        output, exit_code = fn(args)
        if isinstance(output, str):
            print(output)
        else:
            _emit_json(output)
        if exit_code != 0:
            sys.exit(exit_code)
    except AgentHarnessError as exc:
        _log(f"ERROR [{exc.code.value}]: {exc.message}")
        _emit_json({"ok": False, "error": exc.to_dict()})
        sys.exit(exc.exit_code)
    except (
        ValidationError,
        ValueError,
        TypeError,
        ImportError,
        AttributeError,
        json.JSONDecodeError,
    ) as exc:
        err = AgentHarnessError.from_code(ErrorCode.INVALID_SCHEMA, str(exc))
        _log(f"ERROR [{err.code.value}]: {err.message}")
        _emit_json({"ok": False, "error": err.to_dict()})
        sys.exit(err.exit_code)
    except OSError as exc:
        err = AgentHarnessError.from_code(ErrorCode.SPAN_NOT_FOUND, str(exc))
        _log(f"ERROR [{err.code.value}]: {err.message}")
        _emit_json({"ok": False, "error": err.to_dict()})
        sys.exit(err.exit_code)


def _load_campaign_yaml(path: Path) -> Any:
    """Load and validate a ``CampaignSpecV1`` from YAML or JSON."""
    import yaml

    from ..agent.errors import AgentHarnessError, ErrorCode
    from ..agent.models import CampaignSpecV1

    if not path.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Campaign file not found: {path}",
            {"campaign_path": str(path)},
        )
    raw_text = path.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Failed to parse campaign YAML '{path}': {exc}",
        ) from exc
    if not isinstance(data, dict):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Campaign file '{path}' must decode to a mapping.",
        )
    return CampaignSpecV1.model_validate(data)


def _resolve_split_path(
    explicit: str | None,
    campaign_val: str | None,
    *,
    campaign_path: Path,
    repo_root: Path,
    label: str,
) -> Path:
    from ..agent.errors import AgentHarnessError, ErrorCode

    raw = explicit or campaign_val
    if not raw:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            f"Missing {label} checkpoints path; pass --{label} or set {label}_path in campaign.yaml.",
        )
    p = Path(raw)
    if p.is_file():
        return p
    for base in (campaign_path.parent, repo_root):
        cand = base / raw
        if cand.is_file():
            return cand
    raise AgentHarnessError.from_code(
        ErrorCode.SPAN_NOT_FOUND,
        f"{label} checkpoints file not found: {raw}",
        {"path": str(raw)},
    )


def _resolve_optional_client(client_spec: str | None) -> Any:
    if not client_spec:
        return None
    from .client_loader import load_client_from_spec

    return load_client_from_spec(client_spec)


def _git_run(repo_root: Path, git_args: Sequence[str]) -> Tuple[int, str, str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), *git_args],
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _resolve_git_context(repo_root: Path, base_ref: str) -> Tuple[Path, str, str]:
    """Return ``(git_toplevel, rel_prefix, base_commit_sha)`` for ``repo_root`` at ``base_ref``."""
    from ..agent.errors import AgentHarnessError, ErrorCode

    rc_top, out_top, err_top = _git_run(repo_root, ["rev-parse", "--show-toplevel"])
    if rc_top != 0:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"'{repo_root}' is not inside a git repository: {err_top.strip()}",
            {"repo": str(repo_root), "base_ref": base_ref},
        )
    git_top = Path(out_top.strip()).resolve()
    try:
        rel_sub = repo_root.resolve().relative_to(git_top).as_posix()
    except ValueError as exc:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Cannot compute repo prefix relative to git root '{git_top}': {exc}",
        ) from exc
    prefix = "" if rel_sub in ("", ".") else f"{rel_sub}/"

    rc_sha, out_sha, err_sha = _git_run(
        git_top, ["rev-parse", "--verify", f"{base_ref}^{{commit}}"]
    )
    if rc_sha != 0 or not out_sha.strip():
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Cannot resolve git base ref '{base_ref}': {err_sha.strip()}",
            {"repo": str(repo_root), "base_ref": base_ref},
        )
    return git_top, prefix, out_sha.strip()


def _git_show_file(git_top: Path, base_ref: str, git_rel_path: str) -> str:
    from ..agent.errors import AgentHarnessError, ErrorCode

    spec = f"{base_ref}:{git_rel_path}"
    rc, out, err = _git_run(git_top, ["show", spec])
    if rc != 0:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Failed to read '{spec}' via git show: {err.strip()}",
            {"base_ref": base_ref, "path": git_rel_path},
        )
    return out


def _extract_patch_paths(patch_text: str) -> List[str]:
    paths: List[str] = []
    for line in patch_text.splitlines():
        if line.startswith("diff --git a/"):
            rest = line[len("diff --git a/") :]
            if " b/" in rest:
                rel = rest.split(" b/", 1)[0].strip()
                if rel and rel not in paths:
                    paths.append(rel)
    return paths


def _apply_patch_in_temp_dir(
    base_files: Dict[str, str], patch_bytes: bytes
) -> Dict[str, str]:
    """Verify and apply ``candidate.patch`` cleanly in an isolated temp directory."""
    from ..agent.errors import AgentHarnessError, ErrorCode

    if not patch_bytes.strip():
        return dict(base_files)

    with tempfile.TemporaryDirectory(prefix="prism_verify_") as tmp:
        tmp_root = Path(tmp)
        for rel, content in base_files.items():
            dest = tmp_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        rc_init, _, err_init = _git_run(tmp_root, ["init", "-q"])
        if rc_init != 0:
            raise AgentHarnessError.from_code(
                ErrorCode.STALE_BASE_REF,
                f"Failed to initialize isolated verification workspace: {err_init.strip()}",
            )

        patch_file = tmp_root / ".prism_candidate.patch"
        patch_file.write_bytes(patch_bytes)

        rc_chk, _, err_chk = _git_run(tmp_root, ["apply", "--check", str(patch_file)])
        if rc_chk != 0:
            raise AgentHarnessError.from_code(
                ErrorCode.STALE_BASE_REF,
                f"candidate.patch does not apply cleanly to base closure: {err_chk.strip()}",
            )

        rc_app, _, err_app = _git_run(tmp_root, ["apply", str(patch_file)])
        if rc_app != 0:
            raise AgentHarnessError.from_code(
                ErrorCode.STALE_BASE_REF,
                f"candidate.patch failed to apply in isolated workspace: {err_app.strip()}",
            )

        return {rel: (tmp_root / rel).read_text(encoding="utf-8") for rel in base_files}


def _handle_init(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    import yaml

    from ..agent.errors import AgentHarnessError, ErrorCode
    from ..agent.models import CampaignSpecV1, EvidenceTier, SurfaceType
    from ..agent.workspace import auto_slice_campaign

    repo_root = Path(args.repo).resolve()
    surface = SurfaceType(args.surface) if args.surface else None
    _log(f"Auto-slicing {len(args.artifacts)} artifact(s) in {repo_root}...")

    campaign = auto_slice_campaign(
        repo_root=repo_root,
        artifact_paths=list(args.artifacts),
        campaign_id=args.campaign_id,
        surface_type=surface,
        model_id=args.model,
    )

    updates: Dict[str, Any] = {
        "target_evidence_tier": EvidenceTier(args.target_tier),
        "max_spend_usd": float(args.max_spend_usd),
        "min_confirm_sessions": None,
    }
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
        0,
    )


def _handle_plan(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    from ..agent.errors import AgentHarnessError, ErrorCode
    from ..agent.importers import load_checkpoints_jsonl
    from ..agent.runner import (
        ReplayArm,
        env_id_screen_control,
        estimate_run_cost,
        filter_eligible_checkpoints,
    )
    from ..agent.stats import enforce_session_independence, select_screening_design
    from ..agent.workspace import build_arm_payload, splice_campaign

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

    base_files = {
        rel: (repo_root / rel).read_text(encoding="utf-8")
        for rel in campaign.artifact_paths
    }
    spliced_cache: Dict[Tuple[Tuple[str, int], ...], Dict[str, str]] = {}

    def _builder(cp: Any, lvls: Any) -> Tuple[List[Dict[str, Any]], Any]:
        key = tuple(sorted((str(k), int(v)) for k, v in lvls.items()))
        if key not in spliced_cache:
            spliced_cache[key] = splice_campaign(campaign, repo_root, lvls)
        return build_arm_payload(
            campaign, cp, spliced_cache[key], base_files=base_files
        )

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
        0,
    )


def _handle_screen(args: argparse.Namespace) -> Tuple[str, int]:
    from ..agent.importers import load_checkpoints_jsonl
    from ..agent.runner import (
        ReplayArm,
        env_id_incumbent_triage,
        env_id_screen_control,
        run_replay_matrix,
    )
    from ..agent.stats import (
        VertexCheckResult,
        build_round_summary,
        check_synthesized_vertex,
        enforce_session_independence,
        run_screening_attribution,
        select_screening_design,
        triage_incumbent_flakiness,
    )
    from ..agent.workspace import emit_unified_diff, splice_campaign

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
    client = _resolve_optional_client(args.client)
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
    return compact_json, 0


def _handle_confirm(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    from ..agent.errors import AgentHarnessError, ErrorCode, exit_code_for
    from ..agent.importers import load_checkpoints_jsonl
    from ..agent.models import (
        FactorDecision,
        RoundSummaryV1,
        canonical_bundle_sha256,
        canonical_partition_sha256,
    )
    from ..agent.runner import ReplayArm, env_id_holdout, run_replay_matrix
    from ..agent.stats import (
        VertexCheckResult,
        acquire_holdout_lease,
        enforce_session_independence,
        evaluate_confirmation,
        required_confirmation_slices,
    )
    from ..agent.workspace import emit_unified_diff, splice_campaign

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
        try:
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
                )
        except AgentHarnessError as exc:
            if exc.code == ErrorCode.SPLIT_LEAKAGE:
                raise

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
            vertex_result = VertexCheckResult(
                status="VERTEX_CONFLICT",
                vertex_delta=summary.vertex_delta or 0.0,
                safety_regressions=summary.safety_regressions,
                failure_codes=[ErrorCode.VERTEX_CONFLICT],
                reason="Carry-forward VERTEX_CONFLICT from round_summary.json",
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
        committed = _git_show_file(git_top, args.base_ref, f"{prefix}{rel}")
        disk = (repo_root / rel).read_text(encoding="utf-8")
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

    client = _resolve_optional_client(args.client)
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
    exit_code = 0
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


def _handle_verify_promotion(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    from ..agent.errors import AgentHarnessError, ErrorCode
    from ..agent.models import EvidenceTier, VerdictV1, canonical_bundle_sha256
    from ..agent.workspace import validate_locklist
    from ..core.models import PromptStabilityCertificate

    repo_root = Path(args.repo).resolve()
    min_tier = EvidenceTier(args.min_tier)

    verdict_path = Path(args.verdict) if args.verdict else (repo_root / "verdict.json")
    if not verdict_path.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Verdict file not found: {verdict_path}",
            {"verdict_path": str(verdict_path)},
        )
    verdict = VerdictV1.model_validate_json(verdict_path.read_text(encoding="utf-8"))

    patch_path = (
        Path(args.patch) if args.patch else (verdict_path.parent / "candidate.patch")
    )
    if not patch_path.is_file():
        raise AgentHarnessError.from_code(
            ErrorCode.SPAN_NOT_FOUND,
            f"Candidate patch file not found: {patch_path}",
            {"patch_path": str(patch_path)},
        )
    patch_bytes = patch_path.read_bytes()
    actual_patch_sha = hashlib.sha256(patch_bytes).hexdigest()
    if actual_patch_sha != verdict.candidate_patch_sha256:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "candidate.patch SHA-256 does not match verdict.candidate_patch_sha256.",
            {
                "expected": verdict.candidate_patch_sha256,
                "actual": actual_patch_sha,
            },
        )

    campaign = None
    if args.campaign:
        campaign = _load_campaign_yaml(Path(args.campaign))
    else:
        sibling_campaign = verdict_path.parent / "campaign.yaml"
        if sibling_campaign.is_file():
            campaign = _load_campaign_yaml(sibling_campaign)

    if campaign is not None:
        if campaign.spec_sha256() != verdict.spec_sha256:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                "campaign.yaml spec_sha256 does not match verdict.spec_sha256.",
                {
                    "expected": verdict.spec_sha256,
                    "actual": campaign.spec_sha256(),
                },
            )
        if campaign.scoring.policy_sha256() != verdict.parser_hash:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                "Scoring policy hash does not match verdict.parser_hash.",
            )
        if campaign.decoding_sha256() != verdict.decoding_sha256:
            raise AgentHarnessError.from_code(
                ErrorCode.ARTIFACT_HASH_MISMATCH,
                "Decoding config hash does not match verdict.decoding_sha256.",
            )

    git_top, prefix, actual_base_sha = _resolve_git_context(repo_root, args.base_ref)
    if actual_base_sha != verdict.base_commit_sha:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            f"Base ref '{args.base_ref}' resolved to {actual_base_sha}, "
            f"expected verdict.base_commit_sha={verdict.base_commit_sha}.",
            {
                "base_ref": args.base_ref,
                "expected_base_commit_sha": verdict.base_commit_sha,
                "actual_base_commit_sha": actual_base_sha,
            },
        )

    artifact_paths: List[str] = []
    if campaign is not None:
        artifact_paths = list(
            dict.fromkeys(
                [
                    *campaign.artifact_paths,
                    *(s.file_path for s in campaign.immutable_spans),
                ]
            )
        )
    elif isinstance(verdict.metadata.get("artifact_paths"), list):
        artifact_paths = [str(p) for p in verdict.metadata["artifact_paths"] if str(p)]
    else:
        artifact_paths = _extract_patch_paths(patch_bytes.decode("utf-8"))

    if not artifact_paths:
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            "Cannot determine artifact_paths for base closure check; supply --campaign or verdict.metadata.artifact_paths.",
        )

    base_files: Dict[str, str] = {}
    for rel in artifact_paths:
        norm_rel = rel.strip().replace("\\", "/")
        base_files[norm_rel] = _git_show_file(
            git_top, args.base_ref, f"{prefix}{norm_rel}"
        )

    base_bundle_paths = (
        list(campaign.artifact_paths) if campaign is not None else list(base_files)
    )
    actual_base_bundle = canonical_bundle_sha256(
        {p: base_files[p] for p in base_bundle_paths}
    )
    if actual_base_bundle != verdict.base_bundle_sha256:
        raise AgentHarnessError.from_code(
            ErrorCode.STALE_BASE_REF,
            "Base artifact bundle SHA-256 at --base-ref does not match verdict.base_bundle_sha256.",
            {
                "expected": verdict.base_bundle_sha256,
                "actual": actual_base_bundle,
            },
        )

    patched_files = _apply_patch_in_temp_dir(base_files, patch_bytes)
    actual_cand_bundle = canonical_bundle_sha256(
        {p: patched_files[p] for p in base_bundle_paths}
    )
    if actual_cand_bundle != verdict.candidate_bundle_sha256:
        raise AgentHarnessError.from_code(
            ErrorCode.ARTIFACT_HASH_MISMATCH,
            "Patched candidate bundle SHA-256 does not match verdict.candidate_bundle_sha256.",
            {
                "expected": verdict.candidate_bundle_sha256,
                "actual": actual_cand_bundle,
            },
        )

    if campaign is not None:
        validate_locklist(campaign, base_files, patched_files)

    if not verdict.safety_passed or verdict.safety_regressions > 0:
        raise AgentHarnessError.from_code(
            ErrorCode.SAFETY_REGRESSION,
            f"Promotion blocked: safety_passed={verdict.safety_passed}, "
            f"safety_regressions={verdict.safety_regressions}.",
        )

    if verdict.failure_codes:
        primary_code = verdict.failure_codes[0]
        raise AgentHarnessError.from_code(
            primary_code,
            f"Promotion blocked by verdict failure_codes: {[c.value for c in verdict.failure_codes]}.",
            {"failure_codes": [c.value for c in verdict.failure_codes]},
        )

    if (
        verdict.quality_ci95 is not None
        and math.isfinite(verdict.quality_ci95[1])
        and verdict.quality_ci95[1] < 0.0
    ):
        raise AgentHarnessError.from_code(
            ErrorCode.QUALITY_REGRESSION,
            f"Promotion blocked: holdout 95% CI upper bound is strictly negative "
            f"({verdict.quality_ci95[0]:+.4f}, {verdict.quality_ci95[1]:+.4f}).",
            {
                "quality_delta": verdict.quality_delta,
                "quality_ci95": list(verdict.quality_ci95),
            },
        )

    if verdict.stability_certificate is not None:
        cert = PromptStabilityCertificate.model_validate(verdict.stability_certificate)
        if (
            cert.d_stability_estimate is not None
            and cert.d_stability_estimate >= cert.epsilon_stability
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.GENUINE_DROP_BLOCKED,
                f"Embedded stability certificate shows genuine perturbation drop "
                f"({cert.d_stability_estimate:.4f} >= {cert.epsilon_stability:.4f}).",
            )
        if (
            min_tier == EvidenceTier.STABILITY_CERTIFIED
            and not cert.is_passing_within_envelope
        ):
            raise AgentHarnessError.from_code(
                ErrorCode.TIER_BELOW_MINIMUM,
                f"Embedded stability certificate is not passing (status={cert.status}).",
            )
    elif min_tier == EvidenceTier.STABILITY_CERTIFIED:
        raise AgentHarnessError.from_code(
            ErrorCode.TIER_BELOW_MINIMUM,
            "stability-certified tier requires a passing embedded stability_certificate.",
        )

    if not verdict.promotable:
        raise AgentHarnessError.from_code(
            ErrorCode.INSUFFICIENT_EVIDENCE,
            "Verdict is marked promotable=False.",
        )

    if not verdict.meets_min_tier(min_tier):
        raise AgentHarnessError.from_code(
            ErrorCode.TIER_BELOW_MINIMUM,
            f"Achieved evidence tier '{verdict.evidence_tier.value}' is below "
            f"required minimum '{min_tier.value}'.",
            {
                "achieved": verdict.evidence_tier.value,
                "required": min_tier.value,
            },
        )

    _log(
        f"VERIFIED promotion for '{verdict.campaign_id}' at {args.base_ref} "
        f"({actual_base_sha[:10]}, tier={verdict.evidence_tier.value}, 0 LLM calls)."
    )
    return (
        {
            "ok": True,
            "command": "verify-promotion",
            "verified": True,
            "campaign_id": verdict.campaign_id,
            "base_ref": args.base_ref,
            "base_commit_sha": actual_base_sha,
            "evidence_tier": verdict.evidence_tier.value,
            "min_tier": min_tier.value,
            "verdict_sha256": verdict.verdict_sha256(),
            "candidate_patch_sha256": actual_patch_sha,
            "llm_calls": 0,
        },
        0,
    )


def _handle_import(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    from ..agent.errors import AgentHarnessError, ErrorCode
    from ..agent.importers import (
        import_agent_traces,
        import_sessions,
        split_screen_holdout,
    )

    if bool(args.from_agent_trace) == bool(args.from_jsonl):
        raise AgentHarnessError.from_code(
            ErrorCode.INVALID_SCHEMA,
            "Specify exactly one of --from-agent-trace <dir> or --from-jsonl <path>.",
        )

    dedupe = not bool(args.no_deduplicate)
    if args.from_agent_trace:
        _log(f"Importing agent-trace v1 sessions from {args.from_agent_trace}...")
        report = import_agent_traces(
            Path(args.from_agent_trace),
            default_slice_id=args.slice_id,
            deduplicate=dedupe,
        )
    else:
        _log(f"Importing JSONL session transcripts from {args.from_jsonl}...")
        report = import_sessions(
            Path(args.from_jsonl),
            default_slice_id=args.slice_id,
            deduplicate=dedupe,
        )

    split_res = split_screen_holdout(
        report.checkpoints,
        holdout_fraction=float(args.holdout_fraction),
        seed=int(args.seed),
        out_dir=Path(args.out_dir),
    )
    _log(
        f"Imported {report.sessions_imported} session(s) -> "
        f"screen={len(split_res.screen)} ({len(split_res.screen_sessions)} sessions), "
        f"holdout={len(split_res.holdout)} ({len(split_res.holdout_sessions)} sessions), "
        f"skipped={len(report.skipped)}."
    )
    return (
        {
            "ok": True,
            "command": "import",
            "source_format": report.source_format,
            "sessions_imported": report.sessions_imported,
            "deduplicated_count": report.deduplicated_count,
            "skipped": report.skipped,
            "screen_count": len(split_res.screen),
            "holdout_count": len(split_res.holdout),
            "screen_sessions": split_res.screen_sessions,
            "holdout_sessions": split_res.holdout_sessions,
            "screen_path": split_res.screen_path,
            "holdout_path": split_res.holdout_path,
            "screen_partition_sha256": split_res.screen_partition_sha256,
            "holdout_partition_sha256": split_res.holdout_partition_sha256,
        },
        0,
    )


def _handle_export_skills_eval(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    from ..agent.importers import export_skills_eval, load_checkpoints_jsonl

    checkpoints = load_checkpoints_jsonl(Path(args.checkpoints))
    _log(
        f"Exporting 2-arm skills eval bundle ({len(checkpoints)} cases) to {args.out_dir}..."
    )
    exported = export_skills_eval(
        repo_root=Path(args.repo),
        candidate_patch=Path(args.patch),
        checkpoints=checkpoints,
        out_dir=Path(args.out_dir),
        skill_name=args.skill_name,
    )
    _log(
        f"Exported cases.json ({exported['case_count']} cases), baseline/, and winner/."
    )
    return ({"ok": True, "command": "export-skills-eval", **exported}, 0)


def register_subcommands(subparsers: Any) -> None:
    """Register ``prism agent {init, plan, screen, confirm, verify-promotion, import, export-skills-eval}``."""
    agent_parser = subparsers.add_parser(
        "agent",
        help="Audit and prune coding-agent SKILL.md, CLAUDE.md/AGENTS.md, and MCP tool definitions",
    )
    agent_parser.set_defaults(_handler=lambda _args: _missing_subcommand(agent_parser))
    agent_sub = agent_parser.add_subparsers(
        dest="agent_command", help="Agent context-rot audit commands"
    )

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
        choices=("contract-verified", "confirmation-validated", "stability-certified"),
        default="confirmation-validated",
        help="Target evidence tier (default: confirmation-validated)",
    )
    p_init.add_argument(
        "--max-spend-usd",
        type=float,
        default=50.0,
        help="Pre-flight USD spend cap (default: 50.0)",
    )
    p_init.set_defaults(_handler=lambda a: _run_handler(_handle_init, a))

    # agent plan
    p_plan = agent_sub.add_parser(
        "plan",
        help="Preview screening DoE matrix, attainable evidence tier, and cache-aware USD bounds",
    )
    p_plan.add_argument(
        "--campaign", "--spec", dest="campaign", type=str, required=True
    )
    p_plan.add_argument("--repo", type=str, default=".")
    p_plan.add_argument("--screen", type=str, default=None)
    p_plan.add_argument("--holdout", type=str, default=None)
    p_plan.add_argument("--round-id", type=str, default="round_01")
    p_plan.add_argument("--cache-db", type=str, default=None)
    p_plan.add_argument("--max-spend-usd", type=float, default=None)
    p_plan.set_defaults(_handler=lambda a: _run_handler(_handle_plan, a))

    # agent screen
    p_screen = agent_sub.add_parser(
        "screen",
        help="Run calibrated screening DoE and emit <= 4 KB RoundSummaryV1 + candidate.patch",
    )
    p_screen.add_argument(
        "--campaign", "--spec", dest="campaign", type=str, required=True
    )
    p_screen.add_argument("--repo", type=str, default=".")
    p_screen.add_argument("--screen", type=str, default=None)
    p_screen.add_argument("--out-dir", type=str, default=".")
    p_screen.add_argument("--round-id", type=str, default="round_01")
    p_screen.add_argument("--cache-db", type=str, default=None)
    p_screen.add_argument(
        "--client",
        type=str,
        default=None,
        help="Optional client spec 'module.path:callable_or_client' (defaults to LiteLLMClient)",
    )
    p_screen.add_argument(
        "--skip-triage",
        action="store_true",
        help="Skip 2x incumbent flakiness triage pass",
    )
    p_screen.add_argument("--n-sign-flip", type=int, default=200)
    p_screen.add_argument("--seed", type=int, default=42)
    p_screen.add_argument("--max-spend-usd", type=float, default=None)
    p_screen.add_argument("--max-workers", type=int, default=None)
    p_screen.set_defaults(_handler=lambda a: _run_handler(_handle_screen, a))

    # agent confirm
    p_confirm = agent_sub.add_parser(
        "confirm",
        help="Confirm candidate on withheld holdout split with idempotent holdout leases",
    )
    p_confirm.add_argument(
        "--campaign", "--spec", dest="campaign", type=str, required=True
    )
    p_confirm.add_argument("--repo", type=str, default=".")
    p_confirm.add_argument("--holdout", type=str, default=None)
    p_confirm.add_argument("--screen", type=str, default=None)
    p_confirm.add_argument("--out-dir", type=str, default=".")
    p_confirm.add_argument("--summary", type=str, default=None)
    p_confirm.add_argument("--levels-json", type=str, default=None)
    p_confirm.add_argument("--ledger", type=str, default=None)
    p_confirm.add_argument("--cache-db", type=str, default=None)
    p_confirm.add_argument(
        "--client",
        type=str,
        default=None,
        help="Optional client spec 'module.path:callable_or_client' (defaults to LiteLLMClient)",
    )
    p_confirm.add_argument("--base-ref", type=str, default="HEAD")
    p_confirm.add_argument("--max-spend-usd", type=float, default=None)
    p_confirm.add_argument("--max-workers", type=int, default=None)
    p_confirm.set_defaults(_handler=lambda a: _run_handler(_handle_confirm, a))

    # agent verify-promotion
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
        help="Optional path to campaign.yaml for spec_sha256 & locklist checks",
    )
    p_verify.add_argument(
        "--min-tier",
        type=str,
        choices=("contract-verified", "confirmation-validated", "stability-certified"),
        default="confirmation-validated",
        help="Minimum required evidence tier (default: confirmation-validated)",
    )
    p_verify.set_defaults(_handler=lambda a: _run_handler(_handle_verify_promotion, a))

    # agent import
    p_imp = agent_sub.add_parser(
        "import",
        help="Import .agent-traces/ v1 sessions or JSONL transcripts into session-stratified splits",
    )
    p_imp.add_argument(
        "--from-agent-trace",
        type=str,
        default=None,
        help="Path to .agent-traces/ session or parent directory",
    )
    p_imp.add_argument(
        "--from-jsonl",
        type=str,
        default=None,
        help="Path to Claude Code / Codex JSONL transcript file or directory",
    )
    p_imp.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Output directory for screen.jsonl & holdout.jsonl",
    )
    p_imp.add_argument("--slice-id", type=str, default="default")
    p_imp.add_argument("--holdout-fraction", type=float, default=0.5)
    p_imp.add_argument("--seed", type=int, default=42)
    p_imp.add_argument("--no-deduplicate", action="store_true")
    p_imp.set_defaults(_handler=lambda a: _run_handler(_handle_import, a))

    # agent export-skills-eval
    p_exp = agent_sub.add_parser(
        "export-skills-eval",
        help="Export 2-arm (baseline vs winner) cases.json and fixtures for agent-strace skills eval",
    )
    p_exp.add_argument("--repo", type=str, default=".")
    p_exp.add_argument(
        "--patch", type=str, required=True, help="Path to candidate.patch"
    )
    p_exp.add_argument(
        "--checkpoints", type=str, required=True, help="Path to checkpoints JSONL"
    )
    p_exp.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Output directory for cases.json + baseline/ + winner/",
    )
    p_exp.add_argument("--skill-name", type=str, default=None)
    p_exp.set_defaults(_handler=lambda a: _run_handler(_handle_export_skills_eval, a))


__all__ = ["register_subcommands"]
