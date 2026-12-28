"""E2: Epoch Holdout Alpha-Spending Monte Carlo Calibration & Rolling Demotion Study.

Part 1 (100% real statistical simulation at $0.00):
  Runs ``10,000`` Monte Carlo trials at the ``H0`` non-inferiority boundary (``margin=0.05``,
  ``alpha=0.05``, ``B=5`` continual epochs) comparing:
    - ``unbudgeted_reuse``: Reuses a fixed holdout 5 times at unadjusted ``alpha=0.05``
    - ``fresh_only``: ``AlphaSpendingPolicy.FRESH_ONLY`` via ``compute_effective_alpha``
    - ``bonferroni``: ``AlphaSpendingPolicy.BONFERRONI`` (``alpha / 5 = 0.01`` per slot)
    - ``geometric``: ``AlphaSpendingPolicy.GEOMETRIC`` (``alpha / 2^(t+1)`` per slot)
  Evaluates exact Gaffke finite-sample p-values via ``prompt_prism.analysis._bounded_bounds.gaffke_p_upper``
  at both ``N=60`` (Paper 3 standard holdout size) and ``N=130`` (powered multi-reuse regime).

Part 2:
  Compares 5-epoch rolling holdout demotion (``max_replay_sessions=None``) vs no-demotion
  (``max_replay_sessions=0``) using ``EpochHoldoutManager``, verifying zero cross-epoch
  holdout leakage and measuring Epoch-1 backward-transfer retention.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prompt_prism.agent import (  # noqa: E402
    AgentAudit,
    AgentHarnessError,
    AlphaSpendingPolicy,
    CampaignSpecV1,
    EpochHoldoutManager,
    ErrorCode,
    ReplayArm,
    SurfaceType,
    build_arm_payload,
    load_checkpoints_jsonl,
    run_replay_matrix,
    score_cell,
)
from prompt_prism.agent.epochs import compute_effective_alpha  # noqa: E402
from prompt_prism.analysis._bounded_bounds import gaffke_p_upper  # noqa: E402
from research.paper3.data.generate_benchmarks import (  # noqa: E402
    generate_all_benchmarks,
)
from research.paper3.experiments._common import (  # noqa: E402
    DEFAULT_EXPERIMENTS_CONFIG,
    Paper3MockClient,
    apply_patch_and_commit,
    init_git_sandbox,
    load_experiments_config,
    write_csv,
    write_json,
)


def _gaffke_binary_p_table(n: int, margin: float) -> np.ndarray:
    """Exact Gaffke p-value lookup table for k=0..n binary {0,1} regressions using real ``gaffke_p_upper``."""
    table = np.empty(n + 1, dtype=float)
    for k in range(n + 1):
        vals = np.zeros(n, dtype=float)
        if k > 0:
            vals[:k] = 1.0
        table[k] = float(gaffke_p_upper(vals, margin, upper=1.0))
    return table


def run_fwer_monte_carlo(
    *,
    n_trials: int = 10000,
    n_epochs: int = 5,
    alpha: float = 0.05,
    margin: float = 0.05,
    holdout_sizes: Sequence[int] = (60, 130),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run real 10,000-trial Monte Carlo Type-I error / FWER calibration using Gaffke & ``compute_effective_alpha``."""
    rng = np.random.default_rng(seed)
    results: list[dict[str, Any]] = []

    # Precompute exact alpha schedules directly from PromptPrism's compute_effective_alpha
    bonf_alphas = [
        compute_effective_alpha(
            alpha,
            policy=AlphaSpendingPolicy.BONFERRONI,
            reuse_slot=slot,
            max_reuse_budget=n_epochs,
        )
        for slot in range(n_epochs)
    ]
    geom_alphas = [
        compute_effective_alpha(
            alpha,
            policy=AlphaSpendingPolicy.GEOMETRIC,
            reuse_slot=slot,
            max_reuse_budget=n_epochs,
        )
        for slot in range(n_epochs)
    ]
    fresh_alpha_0 = compute_effective_alpha(
        alpha,
        policy=AlphaSpendingPolicy.FRESH_ONLY,
        reuse_slot=0,
        max_reuse_budget=1,
    )
    # Confirm slot 1 fails closed under FRESH_ONLY
    fresh_blocked_reuse = False
    try:
        compute_effective_alpha(
            alpha,
            policy=AlphaSpendingPolicy.FRESH_ONLY,
            reuse_slot=1,
            max_reuse_budget=1,
        )
    except AgentHarnessError as exc:
        fresh_blocked_reuse = exc.code == ErrorCode.HOLDOUT_BUDGET_EXHAUSTED
    if not fresh_blocked_reuse:
        raise AssertionError("FRESH_ONLY failed to block reuse_slot=1!")

    for n_holdout in holdout_sizes:
        p_table = _gaffke_binary_p_table(n_holdout, margin)
        # Under H0 boundary (true regression probability == margin = 0.05), simulate
        # B=5 null candidate evaluations per trial on the holdout partition.
        k_draws = rng.binomial(n=n_holdout, p=margin, size=(n_trials, n_epochs))
        p_draws = p_table[k_draws]

        # 1. Unbudgeted Reuse: tests all B=5 epochs at unadjusted alpha=0.05
        unbudgeted_rej = p_draws < alpha
        unbudgeted_fwer = float(np.mean(np.any(unbudgeted_rej, axis=1)))
        unbudgeted_per_epoch = float(np.mean(unbudgeted_rej))

        # 2. FRESH_ONLY: permits exactly 1 evaluation per holdout partition at alpha=0.05 (blocks slots 2..B)
        fresh_rej_slot0 = p_draws[:, 0] < fresh_alpha_0
        fresh_fwer = float(np.mean(fresh_rej_slot0))

        # 3. BONFERRONI: alpha_t = alpha / B across all B=5 reuse slots
        bonf_thr = np.asarray(bonf_alphas, dtype=float)[None, :]
        bonf_rej = p_draws < bonf_thr
        bonf_fwer = float(np.mean(np.any(bonf_rej, axis=1)))
        bonf_per_epoch = float(np.mean(bonf_rej))

        # 4. GEOMETRIC: alpha_t = alpha / 2^(t+1) across all B=5 reuse slots
        geom_thr = np.asarray(geom_alphas, dtype=float)[None, :]
        geom_rej = p_draws < geom_thr
        geom_fwer = float(np.mean(np.any(geom_rej, axis=1)))
        geom_per_epoch = float(np.mean(geom_rej))

        # 5. Adaptive worst-case union-bound stress test on shared holdout:
        #    If an adversary adapts the candidate at slot r based on r-1 prior binary
        #    pass/fail decisions, there are up to 2^r reachable hypotheses at slot r
        #    (sum_{r=0}^{B-1} 2^r = 2^B - 1 total hypotheses). Under unbudgeted reuse
        #    this inflates worst-case FWER dramatically; under FRESH_ONLY (1 slot)
        #    adaptivity across reuse slots is structurally impossible (0 reuse slots).
        adaptive_hypotheses_total = int((1 << n_epochs) - 1)
        adaptive_worst_case_bonf = min(
            1.0,
            sum((1 << slot) * bonf_alphas[slot] for slot in range(n_epochs)),
        )
        adaptive_worst_case_geom = min(
            1.0,
            sum((1 << slot) * geom_alphas[slot] for slot in range(n_epochs)),
        )
        adaptive_worst_case_unbud = min(1.0, adaptive_hypotheses_total * alpha)
        adaptive_worst_case_fresh = float(fresh_fwer)

        se_fn = lambda rate: round(float(np.sqrt(rate * (1.0 - rate) / n_trials)), 5)  # noqa: E731

        for (
            policy_name,
            metric_scope,
            fwer,
            per_ep,
            alpha_sched,
            slots_allowed,
            adaptive_ub,
        ) in (
            (
                "unbudgeted_reuse",
                "shared_holdout_5slot_fwer",
                unbudgeted_fwer,
                unbudgeted_per_epoch,
                [alpha] * n_epochs,
                n_epochs,
                adaptive_worst_case_unbud,
            ),
            (
                "fresh_only",
                "per_epoch_type1_error",
                fresh_fwer,
                fresh_fwer,
                [fresh_alpha_0],
                1,
                adaptive_worst_case_fresh,
            ),
            (
                "bonferroni",
                "shared_holdout_5slot_fwer",
                bonf_fwer,
                bonf_per_epoch,
                bonf_alphas,
                n_epochs,
                adaptive_worst_case_bonf,
            ),
            (
                "geometric",
                "shared_holdout_5slot_fwer",
                geom_fwer,
                geom_per_epoch,
                geom_alphas,
                n_epochs,
                adaptive_worst_case_geom,
            ),
        ):
            results.append(
                {
                    "n_holdout": int(n_holdout),
                    "n_trials": int(n_trials),
                    "n_epochs": int(n_epochs),
                    "nominal_alpha": float(alpha),
                    "margin": float(margin),
                    "policy": policy_name,
                    "metric_scope": metric_scope,
                    "null_dgp": "independent_binomial_non_adaptive",
                    "slots_allowed": int(slots_allowed),
                    "sum_alpha_spent": round(float(sum(alpha_sched)), 6),
                    "empirical_fwer": round(fwer, 5),
                    "fwer_mc_se": se_fn(fwer),
                    "mean_per_epoch_rejection": round(per_ep, 5),
                    "adaptive_worst_case_union_bound": round(float(adaptive_ub), 5),
                    "controls_fwer_at_alpha": bool(fwer <= alpha + 3.0 * se_fn(fwer)),
                }
            )
    return results


def _eval_skill_retention_deterministic(
    skill_text: str,
    retention_probes: Sequence[Any],
    *,
    env_id: str,
) -> float:
    """Evaluate Epoch-1 retention probes via deterministic Paper3MockClient replay ($0.00)."""
    camp = CampaignSpecV1(
        campaign_id="e2_retention_eval",
        artifact_paths=["SKILL.md"],
        surface_type=SurfaceType.SKILL_MD,
        factors=[],
        model_id="gemini/gemini-3.5-flash-lite",
        max_spend_usd=100.0,
    )
    arm = ReplayArm(arm_id="eval", levels={})
    files = {"SKILL.md": skill_text}
    res = run_replay_matrix(
        camp,
        [arm],
        retention_probes,
        repeats=1,
        env_id=env_id,
        client=Paper3MockClient(model_id="mock/deterministic-replay"),
        cache_path=None,
        arm_payload_builder=lambda cp, _lvl: build_arm_payload(
            camp, cp, files, base_files=files
        ),
        max_workers=1,
        enforce_cost_gate=False,
    )
    cp_by_id = {c.checkpoint_id: c for c in retention_probes}
    scores = [
        score_cell(cell, cp_by_id[cell.checkpoint_id], camp.scoring)[0]
        for cell in res.cells
    ]
    return round(float(np.mean(scores)) if scores else 0.0, 4)


def run_rolling_demotion_comparison(
    stream_dir: Path,
    *,
    n_epochs: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compare 5-epoch rolling holdout demotion vs no-demotion using real ``EpochHoldoutManager``
    and real deterministic ``AgentAudit.screen()`` + replay evaluation on ``retention_probes_e1.jsonl``."""
    base_skill = (stream_dir / "SKILL.md").read_text(encoding="utf-8")
    retention_probes = load_checkpoints_jsonl(stream_dir / "retention_probes_e1.jsonl")
    work_dir = Path(tempfile.mkdtemp(prefix="p3_e2_demote_"))
    try:
        rows: list[dict[str, Any]] = []
        for arm_name, max_replay in (
            ("rolling_demotion", None),
            ("no_demotion", 0),
        ):
            mgr = EpochHoldoutManager(work_dir / f"{arm_name}_ledger.json")
            arm_repo, _ = init_git_sandbox(
                work_dir / f"{arm_name}_repo", {"SKILL.md": base_skill}
            )
            e1_sessions: set[str] = set()
            seen_holdout_all: set[str] = set()
            mock_client = Paper3MockClient(model_id="mock/e2-deterministic-replay")

            for ep_idx in range(1, n_epochs + 1):
                incoming = load_checkpoints_jsonl(
                    stream_dir / f"epoch_{ep_idx:02d}_incoming.jsonl"
                )
                plan = mgr.prepare_epoch(
                    incoming,
                    base_alpha=0.05,
                    holdout_fraction=0.5,
                    min_holdout_sessions=59,
                    max_replay_sessions=max_replay,
                    alpha_policy=AlphaSpendingPolicy.FRESH_ONLY,
                    max_reuse_budget=1,
                    seed=seed + ep_idx,
                )
                rec = plan.epoch_record
                mgr.record_epoch_outcome(
                    rec.epoch_id,
                    promoted=True,
                    verdict_sha256=rec.canonical_sha256(),
                )
                if ep_idx == 1:
                    e1_sessions = set(rec.holdout_session_ids)

                # Fail-closed zero cross-epoch holdout leakage verification
                cur_hold = set(rec.holdout_session_ids)
                if cur_hold & seen_holdout_all:
                    raise AssertionError(
                        f"Cross-epoch holdout leakage in {arm_name} epoch {ep_idx}!"
                    )
                seen_holdout_all.update(cur_hold)

                # Real AgentAudit.screen() over the epoch's screen checkpoints (with or
                # without retired-holdout rolling demotion) under deterministic replay.
                audit = AgentAudit.from_artifacts(
                    arm_repo,
                    ["SKILL.md"],
                    model_id="gemini/gemini-3.5-flash-lite",
                    equivalence_margin=0.05,
                    allow_uncovered_pruning=True,
                )
                if audit.campaign.factors and plan.screen_checkpoints:
                    scr = audit.screen(
                        plan.screen_checkpoints,
                        client=mock_client,
                        mock=False,
                        n_sign_flip=500,
                        max_workers=1,
                        round_id=f"e2_{arm_name}_ep{ep_idx}",
                        skip_triage=True,
                        seed=seed + ep_idx,
                        max_spend_usd=1000.0,
                    )
                    if scr.patch.strip():
                        apply_patch_and_commit(
                            arm_repo,
                            scr.patch,
                            f"{arm_name} epoch {ep_idx} screen patch",
                        )

                cur_skill = (arm_repo / "SKILL.md").read_text(encoding="utf-8")
                e1_retention_score = _eval_skill_retention_deterministic(
                    cur_skill,
                    retention_probes,
                    env_id=f"e2:{arm_name}:ep{ep_idx}:ret",
                )

                screen_set = set(rec.screen_session_ids)
                e1_coverage = (
                    len(e1_sessions & screen_set) / float(len(e1_sessions))
                    if ep_idx > 1 and e1_sessions
                    else (1.0 if ep_idx == 1 else 0.0)
                )
                rows.append(
                    {
                        "arm": arm_name,
                        "epoch": ep_idx,
                        "new_sessions": plan.new_session_count,
                        "demoted_sessions": plan.demoted_session_count,
                        "screen_sessions": len(rec.screen_session_ids),
                        "holdout_sessions": len(rec.holdout_session_ids),
                        "e1_holdout_replay_coverage": round(e1_coverage, 4),
                        "e1_backward_transfer_retention": e1_retention_score,
                        "retention_eval_method": "deterministic_mock_replay_on_retention_probes_e1",
                        "zero_holdout_leakage": True,
                    }
                )
        return rows
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def run_e2(
    *,
    mode: str = "mock",
    config_path: Path | str = DEFAULT_EXPERIMENTS_CONFIG,
    out_dir: Path | None = None,
    max_spend_usd: float | None = None,
) -> dict[str, Any]:
    del max_spend_usd  # E2 Monte Carlo + EpochHoldoutManager study is $0.00 in both modes
    cfg = load_experiments_config(config_path)
    g = cfg["global"]
    e2_cfg = cfg["experiments"]["e2_epochs_mc"]

    stream_dir = REPO_ROOT / g["generated_data_dir"] / "continual_stream"
    if not (stream_dir / "epoch_01_incoming.jsonl").is_file():
        generate_all_benchmarks(config_path)

    eff_out = (
        Path(out_dir)
        if out_dir is not None
        else REPO_ROOT / (g["results_dir_mock"] if mode == "mock" else g["results_dir_live"])
    )
    eff_out.mkdir(parents=True, exist_ok=True)

    mc_rows = run_fwer_monte_carlo(
        n_trials=int(e2_cfg["n_trials"]),
        n_epochs=int(e2_cfg["n_epochs"]),
        alpha=float(e2_cfg["alpha"]),
        margin=float(e2_cfg["equivalence_margin"]),
        holdout_sizes=[int(x) for x in e2_cfg["holdout_sizes"]],
        seed=int(e2_cfg["seed"]),
    )
    demotion_rows = run_rolling_demotion_comparison(
        stream_dir,
        n_epochs=int(e2_cfg["n_epochs"]),
        seed=int(e2_cfg["seed"]),
    )

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "experiment": "E2_epochs_mc_and_demotion",
        "mode": mode,
        "simulation_is_real_exact_gaffke": True,
        "actual_spend_usd": 0.0,
        "preflight_live_estimate": {
            "est_usd_mid_total": 0.0,
            "est_usd_high_total": 0.0,
            "note": "E2 Monte Carlo calibration (10,000 trials) and EpochHoldoutManager ledger audit run strictly offline at $0.00.",
        },
        "monte_carlo_fwer": mc_rows,
        "rolling_demotion_comparison": demotion_rows,
    }
    write_json(eff_out / "e2_epochs_mc.json", payload)
    write_csv(eff_out / "e2_epochs_mc_fwer.csv", mc_rows)
    write_csv(eff_out / "e2_epochs_demotion.csv", demotion_rows)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Paper 3 E2 Monte Carlo & Demotion Study.")
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--config", type=Path, default=DEFAULT_EXPERIMENTS_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-spend-usd", type=float, default=None)
    args = parser.parse_args(argv)
    res = run_e2(
        mode=args.mode,
        config_path=args.config,
        out_dir=args.out_dir,
        max_spend_usd=args.max_spend_usd,
    )
    n130 = {r["policy"]: r["empirical_fwer"] for r in res["monte_carlo_fwer"] if r["n_holdout"] == 130}
    n60 = {r["policy"]: r["empirical_fwer"] for r in res["monte_carlo_fwer"] if r["n_holdout"] == 60}
    print(
        f"[E2:{args.mode}] 10k-trial Gaffke FWER (alpha=0.05, B=5) | "
        f"N=60: unbudgeted={n60['unbudgeted_reuse']:.4f}, fresh={n60['fresh_only']:.4f}, "
        f"bonf={n60['bonferroni']:.4f}, geom={n60['geometric']:.4f} | "
        f"N=130: unbudgeted={n130['unbudgeted_reuse']:.4f}, fresh={n130['fresh_only']:.4f}, "
        f"bonf={n130['bonferroni']:.4f}, geom={n130['geometric']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
