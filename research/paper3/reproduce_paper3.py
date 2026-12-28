"""Unified reproducible runner for PromptPrism Paper 3 Benchmark Suite (E1-E5).

Usage:
    .venv/bin/python research/paper3/reproduce_paper3.py --mode mock
    .venv/bin/python research/paper3/reproduce_paper3.py --mode mock --only e2,e5
    .venv/bin/python research/paper3/reproduce_paper3.py --mode live --max-spend-usd 15.0

Writes all Tier-3 outputs strictly to:
  - ``research/paper3/results/mock/`` when ``--mode mock`` ($0.00, zero network calls)
  - ``research/paper3/results/live/`` when ``--mode live`` (WAL cached, SpendTracker capped)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.paper3.data.generate_benchmarks import (  # noqa: E402
    generate_all_benchmarks,
)
from research.paper3.experiments._common import (  # noqa: E402
    DEFAULT_EXPERIMENTS_CONFIG,
    load_experiments_config,
    write_csv,
    write_json,
)
from research.paper3.experiments.run_e1_continual import run_e1  # noqa: E402
from research.paper3.experiments.run_e2_epochs_mc import run_e2  # noqa: E402
from research.paper3.experiments.run_e3_frameworks import run_e3  # noqa: E402
from research.paper3.experiments.run_e4_model_ladder import run_e4  # noqa: E402
from research.paper3.experiments.run_e5_ablations import run_e5  # noqa: E402

ALL_EXPERIMENTS: tuple[str, ...] = ("e1", "e2", "e3", "e4", "e5")

_RUNNER_MAP: dict[str, Callable[..., dict[str, Any]]] = {
    "e1": run_e1,
    "e2": run_e2,
    "e3": run_e3,
    "e4": run_e4,
    "e5": run_e5,
}


def _parse_only(raw: str | None) -> list[str]:
    if not raw:
        return list(ALL_EXPERIMENTS)
    selected = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    invalid = [s for s in selected if s not in _RUNNER_MAP]
    if invalid:
        raise ValueError(
            f"Unknown experiment(s) in --only: {invalid}. Valid: {list(ALL_EXPERIMENTS)}."
        )
    return list(dict.fromkeys(selected))


def _headline_metric(exp_key: str, res: dict[str, Any]) -> str:
    if exp_key == "e1":
        b3 = res["arm_summary"]["B3_promptprism"]
        b1 = res["arm_summary"]["B1_naive_append"]
        b2 = res["arm_summary"]["B2_ungated_prune"]
        return (
            f"B3 score={b3['mean_holdout_score']:.3f} ret={b3['mean_retention_e1_score']:.3f} "
            f"tok={b3['final_token_count']} ({b3['epochs_promoted']}/5 promoted) vs "
            f"B1 tok={b1['final_token_count']}, B2 ret={b2['mean_retention_e1_score']:.3f}"
        )
    if exp_key == "e2":
        n130 = {
            r["policy"]: r["empirical_fwer"]
            for r in res["monte_carlo_fwer"]
            if r["n_holdout"] == 130
        }
        return (
            f"10k-MC FWER(N=130): unbudg={n130['unbudgeted_reuse']:.4f}, "
            f"fresh={n130['fresh_only']:.4f}, bonf={n130['bonferroni']:.4f}, "
            f"geom={n130['geometric']:.4f}"
        )
    if exp_key == "e3":
        fws = res["frameworks"]
        ok = sum(1 for r in fws if r["verified"] and r["verify_llm_calls"] == 0)
        return f"{ok}/{len(fws)} frameworks verified offline (llm_calls=0)"
    if exp_key == "e4":
        n_models = len(res.get("models_evaluated", []))
        h3b = res.get("generational_persistence_h3b", {})
        prior_d = h3b.get("prior_gen", {}).get("l2_64k_mean_delta", 0.0)
        late_d = h3b.get("late_2026", {}).get("l2_64k_mean_delta", 0.0)
        return (
            f"{n_models} models (prior vs late-2026) x (L1+8K/32K/64K); "
            f"64K gain prior={prior_d:+.3f}, late2026={late_d:+.3f}"
        )
    if exp_key == "e5":
        sym = res["selection_ablation"]["symmetric_selection"]
        asym = res["selection_ablation"]["asymmetric_selection"]
        sec = res["security_audit"]
        return (
            f"Bloat: sym={sym['neutral_false_adoptions']}/20 vs asym={asym['neutral_false_adoptions']}/20; "
            f"Security: {sec['passed_checks']}/{sec['total_checks']} PASS"
        )
    return ""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce PromptPrism Paper 3 Benchmark Suite (E1-E5)."
    )
    parser.add_argument(
        "--mode",
        choices=("mock", "live"),
        default="mock",
        help="Execution mode: 'mock' ($0.00 offline) or 'live' (WAL-cached real APIs).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated subset of experiments to run (e.g. e1,e2,e5).",
    )
    parser.add_argument(
        "--max-spend-usd",
        type=float,
        default=15.0,
        help="Global hard spend ceiling in USD (default: 15.0).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_EXPERIMENTS_CONFIG,
        help="Path to experiments.yaml.",
    )
    parser.add_argument(
        "--regenerate-data",
        action="store_true",
        help="Force regeneration of deterministic benchmark datasets.",
    )
    args = parser.parse_args(argv)

    selected = _parse_only(args.only)
    cfg = load_experiments_config(args.config)
    g = cfg["global"]

    out_dir = REPO_ROOT / (
        g["results_dir_mock"] if args.mode == "mock" else g["results_dir_live"]
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = REPO_ROOT / g["dataset_manifest_path"]
    gen_dir = REPO_ROOT / g["generated_data_dir"]
    if args.regenerate_data or not manifest_path.is_file() or not gen_dir.is_dir():
        generate_all_benchmarks(args.config)

    t0_all = time.perf_counter()
    results_by_exp: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    remaining_budget = float(args.max_spend_usd)

    for exp_key in selected:
        t0 = time.perf_counter()
        exp_cfg_key = {
            "e1": "e1_continual",
            "e2": "e2_epochs_mc",
            "e3": "e3_frameworks",
            "e4": "e4_model_ladder",
            "e5": "e5_ablations",
        }[exp_key]
        exp_cap = min(
            remaining_budget, float(cfg["experiments"][exp_cfg_key]["budget_cap_usd"])
        )
        res = _RUNNER_MAP[exp_key](
            mode=args.mode,
            config_path=args.config,
            out_dir=out_dir,
            max_spend_usd=max(0.01, exp_cap),
        )
        elapsed = round(time.perf_counter() - t0, 2)
        results_by_exp[exp_key] = res

        actual_usd = float(res.get("actual_spend_usd", 0.0))
        if args.mode == "live":
            remaining_budget = max(0.0, remaining_budget - actual_usd)

        pf = res.get("preflight_live_estimate", {})
        est_mid = float(pf.get("est_usd_mid_total", 0.0))
        summary_rows.append(
            {
                "experiment": exp_key.upper(),
                "mode": args.mode,
                "elapsed_s": elapsed,
                "actual_spend_usd": round(actual_usd, 6),
                "preflight_live_usd_est": round(est_mid, 4),
                "headline": _headline_metric(exp_key, res),
            }
        )

    total_elapsed = round(time.perf_counter() - t0_all, 2)
    total_actual_usd = round(sum(r["actual_spend_usd"] for r in summary_rows), 6)
    total_preflight_usd = round(sum(r["preflight_live_usd_est"] for r in summary_rows), 4)

    try:
        rel_out = str(out_dir.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        rel_out = str(out_dir)

    master_payload = {
        "schema_version": "1.0.0",
        "study_id": cfg["study_id"],
        "mode": args.mode,
        "experiments_run": selected,
        "max_spend_usd_cap": float(args.max_spend_usd),
        "total_actual_spend_usd": total_actual_usd,
        "total_preflight_live_usd_est": total_preflight_usd,
        "within_global_live_cap": total_preflight_usd <= float(args.max_spend_usd),
        "total_elapsed_s": total_elapsed,
        "results_dir": rel_out,
        "summary_rows": summary_rows,
    }
    write_json(out_dir / "paper3_summary.json", master_payload)
    write_csv(out_dir / "paper3_summary.csv", summary_rows)

    print("\n" + "=" * 96)
    print(
        f"PromptPrism Paper 3 Benchmark Suite Summary | mode={args.mode} | "
        f"out={rel_out}"
    )
    print("=" * 96)
    print(f"{'Exp':<5} {'Time(s)':<8} {'Actual($)':<10} {'LiveEst($)':<11} Headline")
    print("-" * 96)
    for row in summary_rows:
        print(
            f"{row['experiment']:<5} {row['elapsed_s']:<8.2f} "
            f"${row['actual_spend_usd']:<9.4f} ${row['preflight_live_usd_est']:<10.2f} "
            f"{row['headline']}"
        )
    print("-" * 96)
    print(
        f"TOTAL elapsed={total_elapsed:.2f}s | actual_spend=${total_actual_usd:.4f} | "
        f"pre-flight live USD est=${total_preflight_usd:.2f} / cap=${args.max_spend_usd:.2f} "
        f"(within_cap={master_payload['within_global_live_cap']})"
    )
    print("=" * 96)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
