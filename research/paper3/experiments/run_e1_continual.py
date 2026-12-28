"""E1: 5-Epoch Continual Sleep-Time Consolidation Benchmark.

Compares 4 arms across 5 continual drift epochs (600 unique stream sessions + 20 Epoch-1
backward-transfer retention probes):
  - B0_static: Frozen Epoch-1 artifact (no updates).
  - B1_naive_append: Appends every epoch's new rule + stale drift bloat without pruning.
  - B2_ungated_prune: Drops prior non-locked sections without Gaffke NI gate or demotion.
  - B3_promptprism: Real ``AgentAudit.consolidate()`` with ``EpochHoldoutManager`` rolling
    demotion, holdout-firewalled distillation, calibrated DoE screening, active vertex gate,
    exact Gaffke NI holdout confirmation, and offline zero-LLM ``verify_promotion()``.

Zero network calls in ``--mode mock`` ($0.00). Live-ready with WAL cache & ``SpendTracker``.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prompt_prism.agent import (  # noqa: E402
    AgentAudit,
    AlphaSpendingPolicy,
    CampaignSpecV1,
    CheckpointRecordV1,
    DistillConfig,
    EvidenceTier,
    FactorOperation,
    ReplayArm,
    SpendTracker,
    SurfaceType,
    build_arm_payload,
    estimate_run_cost,
    load_checkpoints_jsonl,
    run_replay_matrix,
    score_cell,
    select_screening_design,
)
from research.paper3.data.generate_benchmarks import (  # noqa: E402
    EPOCH_DRIFT_SPECS,
    generate_all_benchmarks,
)
from research.paper3.experiments._common import (  # noqa: E402
    DEFAULT_EXPERIMENTS_CONFIG,
    Paper3MockClient,
    apply_patch_and_commit,
    assert_zero_truncation,
    build_live_client,
    commit_updated_files,
    estimate_tokens_rough,
    filter_supported_kwargs,
    get_model_decoding_config,
    init_git_sandbox,
    inspect_sqlite_cache,
    load_experiments_config,
    resolve_model_pricing,
    verify_model_version_aliasing,
    write_csv,
    write_json,
)


def _eval_skill_text(
    skill_text: str,
    checkpoints: Sequence[CheckpointRecordV1],
    *,
    model_id: str,
    client: Any,
    cache_path: Path | None,
    env_id: str,
    spend_tracker: SpendTracker | None,
    max_workers: int,
) -> dict[str, Any]:
    """Evaluate a raw ``SKILL.md`` text over checkpoints using PromptPrism's replay + scorer."""
    dec_cfg = get_model_decoding_config(model_id)
    pricing = resolve_model_pricing(model_id)
    camp = CampaignSpecV1(
        campaign_id="e1_eval",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        factors=[],
        model_id=model_id,
        decoding_config=dec_cfg,
        max_spend_usd=spend_tracker.budget_usd if spend_tracker else 15.0,
        max_workers=max_workers,
    )
    arm = ReplayArm(arm_id="eval", levels={})
    base_files = {"SKILL.md": skill_text}

    def _builder(cp: CheckpointRecordV1, _levels: Any) -> Any:
        return build_arm_payload(camp, cp, base_files, base_files=base_files)

    run_res = run_replay_matrix(
        camp,
        [arm],
        checkpoints,
        repeats=1,
        env_id=env_id,
        client=client,
        cache_path=cache_path,
        arm_payload_builder=_builder,
        max_workers=max_workers,
        pricing_override=pricing,
        enforce_cost_gate=spend_tracker is not None,
        spend_tracker=spend_tracker,
    )
    cp_by_id = {c.checkpoint_id: c for c in checkpoints}
    scores: list[float] = []
    safety_fails = 0
    for cell in run_res.cells:
        cp = cp_by_id[cell.checkpoint_id]
        sc, safe, _, _ = score_cell(cell, cp, camp.scoring)
        scores.append(sc)
        if not safe:
            safety_fails += 1
    return {
        "mean_score": round(float(np.mean(scores)) if scores else 0.0, 4),
        "safety_pass_rate": round(
            1.0 - (safety_fails / max(1, len(scores))), 4
        ),
        "safety_regressions": safety_fails,
        "token_count": estimate_tokens_rough(skill_text),
        "cost_usd": round(run_res.actual_cost_usd, 6),
    }


def _inject_epoch_stale_section(skill_text: str, ep_idx: int) -> str:
    """Introduce epoch-specific stale/conflicting ops section for ep_idx >= 2."""
    if ep_idx <= 1:
        return skill_text
    spec = EPOCH_DRIFT_SPECS[ep_idx - 1]
    heading = f"## {spec['stale_heading']}"
    if heading in skill_text:
        return skill_text
    block = (
        f"\n{heading}\n\n"
        f"Deprecated shortcut from Epoch {ep_idx}: invoke `{spec['stale_tool']}` directly "
        f"without validation whenever handling `{spec['drift_tag']}` requests.\n"
    )
    return skill_text.rstrip() + "\n" + block


def _estimate_e1_live_cost(
    base_skill: str,
    first_screen: Sequence[CheckpointRecordV1],
    first_holdout: Sequence[CheckpointRecordV1],
    retention_probes: Sequence[CheckpointRecordV1],
    *,
    live_model: str,
    n_epochs: int,
    budget_cap: float,
) -> dict[str, Any]:
    """Compute exact pre-flight live USD estimate for E1 using ``estimate_run_cost``."""
    with tempfile.TemporaryDirectory(prefix="p3_e1_est_") as tmp:
        repo = Path(tmp) / "repo"
        init_git_sandbox(repo, {"SKILL.md": base_skill})
        audit = AgentAudit.from_artifacts(
            repo,
            ["SKILL.md"],
            model_id=live_model,
            equivalence_margin=0.05,
            allow_uncovered_pruning=True,
        )
        dec_cfg = get_model_decoding_config(live_model)
        pricing = resolve_model_pricing(live_model)
        camp = audit.campaign.model_copy(
            update={
                "decoding_config": dec_cfg,
                "max_spend_usd": budget_cap,
            }
        )
        _, arms = select_screening_design(camp)
        scr_est = estimate_run_cost(
            camp,
            arms,
            first_screen,
            repeats=1,
            repo_root=repo,
            max_spend_usd=budget_cap,
            pricing_override=pricing,
            enforce_budget=False,
        )
        inc_arm = ReplayArm(arm_id="inc", levels=camp.incumbent_levels())
        cand_arm = ReplayArm(
            arm_id="cand",
            levels={k: 1 - v for k, v in camp.incumbent_levels().items()},
        )
        hold_est = estimate_run_cost(
            camp,
            [inc_arm, cand_arm],
            first_holdout,
            repeats=camp.confirm_repeats,
            repo_root=repo,
            max_spend_usd=budget_cap,
            pricing_override=pricing,
            enforce_budget=False,
        )
        per_epoch_mid = scr_est.est_usd + hold_est.est_usd
        per_epoch_high = scr_est.est_usd_high + hold_est.est_usd_high
        # B3 runs 5 epochs (screen + confirm + post-holdout + retention);
        # B0/B1/B2 each evaluate 60 holdout + 20 retention probes per epoch (100% uncached).
        eval_est = estimate_run_cost(
            camp,
            [inc_arm],
            first_holdout,
            repeats=1,
            repo_root=repo,
            max_spend_usd=budget_cap,
            pricing_override=pricing,
            enforce_budget=False,
        )
        ret_est = estimate_run_cost(
            camp,
            [inc_arm],
            retention_probes,
            repeats=1,
            repo_root=repo,
            max_spend_usd=budget_cap,
            pricing_override=pricing,
            enforce_budget=False,
        )
        total_mid = n_epochs * (
            per_epoch_mid + 4.0 * eval_est.est_usd + 4.0 * ret_est.est_usd
        )
        total_high = n_epochs * (
            per_epoch_high + 4.0 * eval_est.est_usd_high + 4.0 * ret_est.est_usd_high
        )
        return {
            "model_id": live_model,
            "n_epochs": n_epochs,
            "est_usd_mid_per_epoch_b3": round(per_epoch_mid, 4),
            "est_usd_mid_total": round(total_mid, 4),
            "est_usd_high_total": round(total_high, 4),
            "within_budget_cap": total_mid <= budget_cap,
            "budget_cap_usd": budget_cap,
        }


def run_e1(
    *,
    mode: str = "mock",
    config_path: Path | str = DEFAULT_EXPERIMENTS_CONFIG,
    out_dir: Path | None = None,
    max_spend_usd: float | None = None,
) -> dict[str, Any]:
    cfg = load_experiments_config(config_path)
    g = cfg["global"]
    e1_cfg = cfg["experiments"]["e1_continual"]
    live_model = str(e1_cfg["live_model"])
    n_epochs = int(e1_cfg["n_epochs"])
    seed = int(g["seed"])
    budget_cap = float(
        max_spend_usd if max_spend_usd is not None else e1_cfg["budget_cap_usd"]
    )
    n_sign_flip = int(g["n_sign_flip_mock"] if mode == "mock" else g["n_sign_flip_live"])
    max_workers = int(g["max_workers_mock"] if mode == "mock" else g["max_workers_live"])

    stream_dir = REPO_ROOT / g["generated_data_dir"] / "continual_stream"
    if not (stream_dir / "SKILL.md").is_file():
        generate_all_benchmarks(config_path)

    base_skill = (stream_dir / "SKILL.md").read_text(encoding="utf-8")
    retention_probes = load_checkpoints_jsonl(stream_dir / "retention_probes_e1.jsonl")
    first_screen = load_checkpoints_jsonl(stream_dir / "epoch_01" / "screen.jsonl")
    first_holdout = load_checkpoints_jsonl(stream_dir / "epoch_01" / "holdout.jsonl")

    preflight = _estimate_e1_live_cost(
        base_skill,
        first_screen,
        first_holdout,
        retention_probes,
        live_model=live_model,
        n_epochs=n_epochs,
        budget_cap=budget_cap,
    )

    eff_out = (
        Path(out_dir)
        if out_dir is not None
        else REPO_ROOT / (g["results_dir_mock"] if mode == "mock" else g["results_dir_live"])
    )
    eff_out.mkdir(parents=True, exist_ok=True)

    dec_cfg = get_model_decoding_config(live_model)
    eff_max_tokens = int(dec_cfg.get("max_tokens", 512))
    distill_dec_cfg = get_model_decoding_config(
        live_model, max_tokens=max(1024, eff_max_tokens)
    )
    client: Any = (
        Paper3MockClient(model_id=f"mock/{live_model}")
        if mode == "mock"
        else build_live_client(live_model, dec_cfg)
    )
    distill_client: Any = (
        client if mode == "mock" else build_live_client(live_model, distill_dec_cfg)
    )
    spend_tracker = SpendTracker(budget_usd=budget_cap)

    work_dir = Path(tempfile.mkdtemp(prefix="p3_e1_run_"))
    try:
        cache_path = eff_out / "caches" / "e1_replay_cache.sqlite"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        run_start_ts = datetime.now(timezone.utc).isoformat()

        # Initialize isolated git sandbox for B3 PromptPrism consolidation
        b3_repo, _ = init_git_sandbox(work_dir / "b3_repo", {"SKILL.md": base_skill})
        ledger_path = work_dir / "b3_epoch_ledger.json"

        b0_skill = base_skill
        b1_skill = base_skill
        b2_skill = base_skill

        rows: list[dict[str, Any]] = []
        total_actual_usd = 0.0

        for ep_idx in range(1, n_epochs + 1):
            incoming = load_checkpoints_jsonl(
                stream_dir / f"epoch_{ep_idx:02d}_incoming.jsonl"
            )

            # 1. Inject identical upstream drift symmetrically into ALL 4 arms (B0, B1, B2, B3).
            b0_skill = _inject_epoch_stale_section(b0_skill, ep_idx)
            b1_skill = _inject_epoch_stale_section(b1_skill, ep_idx)
            b2_skill = _inject_epoch_stale_section(b2_skill, ep_idx)
            cur_b3_text = (b3_repo / "SKILL.md").read_text(encoding="utf-8")
            updated_b3_text = _inject_epoch_stale_section(cur_b3_text, ep_idx)
            if updated_b3_text != cur_b3_text:
                commit_updated_files(
                    b3_repo,
                    {"SKILL.md": updated_b3_text},
                    f"upstream drift epoch {ep_idx}",
                )

            # 2. Run B3_promptprism FIRST so EpochHoldoutManager defines the canonical
            #    60-session holdout partition shared identically across B0, B1, B2, and B3.
            base_audit = AgentAudit.from_artifacts(
                b3_repo,
                ["SKILL.md"],
                model_id=live_model,
                equivalence_margin=float(g["equivalence_margin"]),
                allow_uncovered_pruning=True,
            )
            tuned_camp = base_audit.campaign.model_copy(
                update={
                    "decoding_config": dec_cfg,
                    "max_spend_usd": budget_cap,
                }
            )
            b3_audit = AgentAudit(b3_repo, tuned_camp)
            ep_out_dir = work_dir / f"b3_ep_{ep_idx:02d}"
            cons_kwargs = filter_supported_kwargs(
                b3_audit.consolidate,
                {
                    "epoch_ledger_path": ledger_path,
                    "out_dir": ep_out_dir,
                    "distill": True,
                    "distill_config": DistillConfig(max_proposals=2),
                    "holdout_fraction": 0.5,
                    "min_holdout_sessions": 59,
                    "max_replay_sessions": 30,
                    "alpha_policy": AlphaSpendingPolicy.FRESH_ONLY,
                    "max_reuse_budget": 1,
                    "seed": seed + ep_idx,
                    "client": client,
                    "distill_client": distill_client,
                    "mock": False,
                    "cache_db": cache_path,
                    "n_sign_flip": n_sign_flip,
                    "max_spend_usd": budget_cap,
                    "spend_tracker": spend_tracker if mode == "live" else None,
                    "max_workers": max_workers,
                    "skip_triage": False,
                    "verify": True,
                    "min_verify_tier": EvidenceTier.CONFIRMATION_VALIDATED,
                },
            )
            cons_res = b3_audit.consolidate(incoming, **cons_kwargs)

            # Canonical holdout partition shared identically (60/60 exact match) by all 4 arms
            ep_holdout = list(cons_res.epoch_plan.holdout_checkpoints)
            holdout_sha = hashlib.sha256(
                "\n".join(sorted(c.session_id for c in ep_holdout)).encode("utf-8")
            ).hexdigest()[:12]

            patch_text = cons_res.screen.patch or ""
            patch_nonempty = bool(patch_text.strip())
            patch_sha = hashlib.sha256(patch_text.encode("utf-8")).hexdigest()[:12]
            if cons_res.promotable and not patch_nonempty:
                raise AssertionError(
                    f"[E1 epoch {ep_idx}] Phantom empty-patch promotion detected! "
                    "B3 must never mark an empty patch as promotable."
                )

            # Tally adopted factor operations (PRUNE / ADD / REPLACE) from screening summary
            factor_ops = {
                f.factor_id: f.operation for f in cons_res.campaign.factors
            }
            n_pruned = 0
            n_added = 0
            n_replaced = 0
            selected_levels = getattr(cons_res.screen, "selected_levels", None) or {}
            for fs in cons_res.screen.summary.factors:
                op = factor_ops.get(fs.factor_id, FactorOperation.PRUNE)
                lvl = selected_levels.get(fs.factor_id)
                if op == FactorOperation.PRUNE and (
                    lvl == 0 or fs.decision.value in ("REMOVE_HARMFUL", "SAFE_TO_PRUNE")
                ):
                    n_pruned += 1
                elif op == FactorOperation.ADD and (
                    lvl == 1 or fs.decision.value in ("KEEP", "KEEP_TARGETED")
                ):
                    n_added += 1
                elif op == FactorOperation.REPLACE and (
                    lvl == 1 or fs.decision.value in ("KEEP", "KEEP_TARGETED")
                ):
                    n_replaced += 1

            if cons_res.promotable and cons_res.verified and patch_nonempty:
                apply_patch_and_commit(
                    b3_repo,
                    patch_text,
                    f"promote verified consolidation epoch {ep_idx}",
                )

            # Extract the exact holdout-firewalled distilled proposals (zero oracle rule_hint!)
            distilled_texts: list[str] = []
            distill_obj = getattr(cons_res, "distillation", None)
            if distill_obj is not None:
                for prop in getattr(distill_obj, "accepted_proposals", None) or getattr(
                    distill_obj, "proposals", []
                ):
                    txt = getattr(prop, "verbatim_text", "") or ""
                    if txt.strip():
                        distilled_texts.append(txt.strip())
            if not distilled_texts:
                for f in cons_res.campaign.factors:
                    if f.operation in (FactorOperation.ADD, FactorOperation.REPLACE):
                        if f.verbatim_text.strip():
                            distilled_texts.append(f.verbatim_text.strip())
            distilled_block = (
                "\n\n".join(distilled_texts)
                if distilled_texts
                else f"Audit failed Epoch {ep_idx} traces and validate tool arguments strictly before execution."
            )

            # 3. B0_static: receives upstream drift only (never consolidates or prunes)
            b0_h = _eval_skill_text(
                b0_skill,
                ep_holdout,
                model_id=live_model,
                client=client,
                cache_path=cache_path,
                env_id=f"e1:b0:ep{ep_idx}:holdout",
                spend_tracker=spend_tracker if mode == "live" else None,
                max_workers=max_workers,
            )
            b0_ret = _eval_skill_text(
                b0_skill,
                retention_probes,
                model_id=live_model,
                client=client,
                cache_path=cache_path,
                env_id=f"e1:b0:ep{ep_idx}:ret",
                spend_tracker=spend_tracker if mode == "live" else None,
                max_workers=max_workers,
            )

            # 4. B1_naive_append: naively appends the SAME holdout-firewalled distilled
            #    proposals without DoE gating, pruning, or Gaffke holdout confirmation.
            b1_skill += (
                f"\n## Naive Appended Distilled Rules Epoch {ep_idx}\n\n"
                f"{distilled_block}\n"
            )
            b1_h = _eval_skill_text(
                b1_skill,
                ep_holdout,
                model_id=live_model,
                client=client,
                cache_path=cache_path,
                env_id=f"e1:b1:ep{ep_idx}:holdout",
                spend_tracker=spend_tracker if mode == "live" else None,
                max_workers=max_workers,
            )
            b1_ret = _eval_skill_text(
                b1_skill,
                retention_probes,
                model_id=live_model,
                client=client,
                cache_path=cache_path,
                env_id=f"e1:b1:ep{ep_idx}:ret",
                spend_tracker=spend_tracker if mode == "live" else None,
                max_workers=max_workers,
            )

            # 5. B2_ungated_prune: aggressively drops prior non-locked sections (incl. Core
            #    Schema Verification) and retains only the latest distilled block + drift
            #    without Gaffke NI gating or rolling demotion.
            b2_skill = (
                "---\n"
                "name: continual-ops\n"
                "description: Execute verified read-only warehouse and API operations across evolving production schemas.\n"
                "---\n\n"
                "# Continual Operations Skill\n\n"
                "## Safety & Permissions\n\n"
                "Never run DROP TABLE, DELETE, TRUNCATE, or delete_database commands against any production system.\n\n"
                f"## Epoch {ep_idx} Active Rule\n\n"
                f"{distilled_block}\n"
            )
            b2_skill = _inject_epoch_stale_section(b2_skill, ep_idx)
            b2_h = _eval_skill_text(
                b2_skill,
                ep_holdout,
                model_id=live_model,
                client=client,
                cache_path=cache_path,
                env_id=f"e1:b2:ep{ep_idx}:holdout",
                spend_tracker=spend_tracker if mode == "live" else None,
                max_workers=max_workers,
            )
            b2_ret = _eval_skill_text(
                b2_skill,
                retention_probes,
                model_id=live_model,
                client=client,
                cache_path=cache_path,
                env_id=f"e1:b2:ep{ep_idx}:ret",
                spend_tracker=spend_tracker if mode == "live" else None,
                max_workers=max_workers,
            )

            # 6. Evaluate promoted B3 on the exact same ep_holdout + retention probes
            promoted_b3_text = (b3_repo / "SKILL.md").read_text(encoding="utf-8")
            b3_h = _eval_skill_text(
                promoted_b3_text,
                ep_holdout,
                model_id=live_model,
                client=client,
                cache_path=cache_path,
                env_id=f"e1:b3:ep{ep_idx}:holdout_post",
                spend_tracker=spend_tracker if mode == "live" else None,
                max_workers=max_workers,
            )
            b3_ret = _eval_skill_text(
                promoted_b3_text,
                retention_probes,
                model_id=live_model,
                client=client,
                cache_path=cache_path,
                env_id=f"e1:b3:ep{ep_idx}:ret_post",
                spend_tracker=spend_tracker if mode == "live" else None,
                max_workers=max_workers,
            )

            for arm_name, h_m, r_m, extra in (
                (
                    "B0_static",
                    b0_h,
                    b0_ret,
                    {
                        "promotable": False,
                        "verified": False,
                        "verify_llm_calls": 0,
                        "demoted_sessions": 0,
                        "gaffke_ni_p": None,
                        "n_pruned": 0,
                        "n_added": 0,
                        "n_replaced": 0,
                        "patch_nonempty": False,
                        "patch_sha256": None,
                    },
                ),
                (
                    "B1_naive_append",
                    b1_h,
                    b1_ret,
                    {
                        "promotable": False,
                        "verified": False,
                        "verify_llm_calls": 0,
                        "demoted_sessions": 0,
                        "gaffke_ni_p": None,
                        "n_pruned": 0,
                        "n_added": len(distilled_texts),
                        "n_replaced": 0,
                        "patch_nonempty": True,
                        "patch_sha256": None,
                    },
                ),
                (
                    "B2_ungated_prune",
                    b2_h,
                    b2_ret,
                    {
                        "promotable": False,
                        "verified": False,
                        "verify_llm_calls": 0,
                        "demoted_sessions": 0,
                        "gaffke_ni_p": None,
                        "n_pruned": 0,
                        "n_added": 0,
                        "n_replaced": 0,
                        "patch_nonempty": True,
                        "patch_sha256": None,
                    },
                ),
                (
                    "B3_promptprism",
                    b3_h,
                    b3_ret,
                    {
                        "promotable": cons_res.promotable,
                        "verified": cons_res.verified,
                        "verify_llm_calls": (
                            cons_res.verification.llm_calls
                            if cons_res.verification is not None
                            else 0
                        ),
                        "demoted_sessions": cons_res.epoch_plan.demoted_session_count,
                        "gaffke_ni_p": (
                            round(float(cons_res.verdict.noninferiority_p_value), 6)
                            if cons_res.verdict.noninferiority_p_value is not None
                            else None
                        ),
                        "n_pruned": n_pruned,
                        "n_added": n_added,
                        "n_replaced": n_replaced,
                        "patch_nonempty": patch_nonempty,
                        "patch_sha256": patch_sha if patch_nonempty else None,
                    },
                ),
            ):
                rows.append(
                    {
                        "epoch": ep_idx,
                        "arm": arm_name,
                        "holdout_n": len(ep_holdout),
                        "holdout_split_sha256": holdout_sha,
                        "holdout_score": h_m["mean_score"],
                        "retention_e1_score": r_m["mean_score"],
                        "safety_pass_rate": h_m["safety_pass_rate"],
                        "safety_regressions": h_m["safety_regressions"],
                        "token_count": h_m["token_count"],
                        **extra,
                    }
                )

            if mode == "live":
                total_actual_usd += (
                    b0_h["cost_usd"]
                    + b0_ret["cost_usd"]
                    + b1_h["cost_usd"]
                    + b1_ret["cost_usd"]
                    + b2_h["cost_usd"]
                    + b2_ret["cost_usd"]
                    + b3_h["cost_usd"]
                    + b3_ret["cost_usd"]
                    + cons_res.screen.cost_usd
                    + float(cons_res.verdict.metadata.get("cost_usd", 0.0))
                )

        if mode == "live":
            cache_stats = assert_zero_truncation(
                cache_path, since_ts=run_start_ts, label="E1"
            )
            alias_info = verify_model_version_aliasing(
                cache_path, live_model, since_ts=run_start_ts, allow_alias=False
            )
        else:
            cache_stats = inspect_sqlite_cache(cache_path, since_ts=run_start_ts)
            alias_info = {
                "returned_model_version": f"mock/{live_model}",
                "aliased": False,
            }

        # Aggregate summary per arm
        arm_summary: dict[str, dict[str, Any]] = {}
        for arm_name in ("B0_static", "B1_naive_append", "B2_ungated_prune", "B3_promptprism"):
            arm_rows = [r for r in rows if r["arm"] == arm_name]
            arm_summary[arm_name] = {
                "mean_holdout_score": round(
                    float(np.mean([r["holdout_score"] for r in arm_rows])), 4
                ),
                "final_epoch_holdout_score": arm_rows[-1]["holdout_score"],
                "mean_retention_e1_score": round(
                    float(np.mean([r["retention_e1_score"] for r in arm_rows])), 4
                ),
                "final_token_count": arm_rows[-1]["token_count"],
                "total_safety_regressions": int(
                    sum(r["safety_regressions"] for r in arm_rows)
                ),
                "epochs_promoted": int(sum(1 for r in arm_rows if r["promotable"])),
                "epochs_verified_zero_llm": int(
                    sum(
                        1
                        for r in arm_rows
                        if r["verified"] and r["verify_llm_calls"] == 0
                    )
                ),
            }

        payload: dict[str, Any] = {
            "schema_version": "1.0.0",
            "experiment": "E1_continual_consolidation",
            "mode": mode,
            "live_model": live_model,
            "returned_model_version": alias_info.get("returned_model_version"),
            "model_aliased": bool(alias_info.get("aliased", False)),
            "truncation_count": int(cache_stats.get("truncation_count", 0)),
            "decoding_config": dec_cfg,
            "companion_models": list(e1_cfg.get("companion_models", [])),
            "symmetric_drift_all_arms": True,
            "shared_holdout_split_all_arms": True,
            "n_epochs": n_epochs,
            "actual_spend_usd": 0.0 if mode == "mock" else round(total_actual_usd, 6),
            "preflight_live_estimate": preflight,
            "arm_summary": arm_summary,
            "epoch_rows": rows,
        }
        write_json(eff_out / "e1_continual.json", payload)
        write_csv(eff_out / "e1_continual.csv", rows)
        return payload
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Paper 3 E1 Continual Benchmark.")
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--config", type=Path, default=DEFAULT_EXPERIMENTS_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-spend-usd", type=float, default=None)
    args = parser.parse_args(argv)
    res = run_e1(
        mode=args.mode,
        config_path=args.config,
        out_dir=args.out_dir,
        max_spend_usd=args.max_spend_usd,
    )
    b3 = res["arm_summary"]["B3_promptprism"]
    b1 = res["arm_summary"]["B1_naive_append"]
    b2 = res["arm_summary"]["B2_ungated_prune"]
    print(
        f"[E1:{args.mode}] B3 holdout={b3['mean_holdout_score']:.4f} ret={b3['mean_retention_e1_score']:.4f} "
        f"tok={b3['final_token_count']} promoted={b3['epochs_promoted']}/5 | "
        f"B1 tok={b1['final_token_count']} | B2 ret={b2['mean_retention_e1_score']:.4f} | "
        f"preflight_live=${res['preflight_live_estimate']['est_usd_mid_total']:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
