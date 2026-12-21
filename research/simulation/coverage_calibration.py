"""
Section 8.3: Monte Carlo Simulation Calibration for the Coverage-Aware Pruning Gate.

Extends Study A's SyntheticDGP with conditional-rule clauses affecting a fraction
p in {0.02, 0.05, 0.20, 1.00} of baseline items across both continuous and binary
`{0, 1}` outcomes in a 16-run 2^(6-2)IV fractional factorial design, plus exact &
empirical null-boundary Type I error audits under Gaffke bounded-mean inference.

Measures:
1. False-prune rate: probability a real conditional rule is mislabeled `SAFE_TO_PRUNE`
   WITHOUT the coverage gate (baseline-only) vs. WITH the coverage gate.
2. Dead-clause pruning power: probability a true dead clause (`tau_F = 0, tau_T = 0`)
   is labeled `SAFE_TO_PRUNE` across `(n_per_factor_discovery, targeted_margin, noise)`
   for both continuous and binary `{0, 1}` grids (including `n_T in {36, 40, 50, 60}`).
3. Null-boundary Type I error audit: exact binomial `{0, 1}` and Monte Carlo signed
   `{-1, 0, +1}` / clipped continuous Type I error at the boundary `E[C] = margin`.

Usage:
    python -m research.simulation.coverage_calibration --outcome-type both --reps 120 --out research/results/coverage_calibration.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Literal, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prompt_prism.analysis._bounded_bounds import gaffke_p_upper  # noqa: E402
from prompt_prism.analysis.diagnostics import (  # noqa: E402
    run_calibrated_attribution_audit,
)
from prompt_prism.design.generators import FractionalFactorialGenerator  # noqa: E402
from research.simulation.dgp import DGPConfig, SyntheticDGP  # noqa: E402

OutcomeMode = Literal["continuous", "binary", "both"]


def _format_github_table(rows: Sequence[Sequence[Any]], headers: Sequence[str]) -> str:
    """Format rows and headers as a GitHub-flavored Markdown table."""
    str_headers = [str(h) for h in headers]
    str_rows = [[str(cell) for cell in row] for row in rows]
    widths = [
        (
            max(len(str_headers[i]), *(len(r[i]) for r in str_rows))
            if str_rows
            else len(str_headers[i])
        )
        for i in range(len(str_headers))
    ]
    header_line = (
        "| "
        + " | ".join(str_headers[i].ljust(widths[i]) for i in range(len(str_headers)))
        + " |"
    )
    sep_line = (
        "|-" + "-|-".join("-" * widths[i] for i in range(len(str_headers))) + "-|"
    )
    body_lines = [
        "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(str_headers))) + " |"
        for r in str_rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def _design_combos_6f() -> List[Tuple[int, ...]]:
    design = FractionalFactorialGenerator.from_plan_id("2(6-2)IV")
    fids = list(design.factor_ids)
    return [tuple(int(run.factor_levels[fid]) for fid in fids) for run in design.runs]


def _generate_binary_design_dataset(
    *,
    combos: Sequence[Tuple[int, ...]],
    factor_ids: Sequence[str],
    n_baseline: int,
    n_targeted_per_factor: int,
    p_trig: float,
    tau_c: float,
    flip_noise: float,
    seed: int,
) -> Tuple[pd.DataFrame, Dict[str, Set[str]], Set[str]]:
    """Generate a paired binary `{0, 1}` exact-match factorial dataset.

    Models realistic `temperature=0` (``flip_noise=0.0``) or lightly noisy
    (``flip_noise > 0``) binary LLM evaluations where:
    - Factors `A` (+0.08), `B` (-0.08), `F` (+0.06) affect baseline accuracy on fixed item subsets.
    - Conditional rule `C` activates on a fraction `p_trig` of baseline items and 100% of
      `C`'s targeted items, improving binary accuracy by `tau_c` on triggered items.
    - Dead clause `D` has zero true effect on both baseline (`F`) and targeted (`T`) items.
    """
    rng = np.random.default_rng(seed)
    baseline_ids: Set[str] = {f"item_{i:04d}" for i in range(n_baseline)}
    coverage_map: Dict[str, Set[str]] = {fid: set() for fid in factor_ids}

    item_specs: List[Tuple[str, bool, Dict[str, bool], str]] = []
    # (sample_id, base_pass, triggered_map, kind)
    for i in range(n_baseline):
        sid = f"item_{i:04d}"
        base_pass = bool(rng.random() < 0.75)
        trig_c = bool(rng.random() < p_trig)
        trig_d = bool(rng.random() < p_trig)
        if trig_c:
            coverage_map["C"].add(sid)
        if trig_d:
            coverage_map["D"].add(sid)
        item_specs.append((sid, base_pass, {"C": trig_c, "D": trig_d}, "baseline"))

    for fid in factor_ids:
        for t_idx in range(n_targeted_per_factor):
            sid = f"targ_{fid}_{t_idx:04d}"
            base_pass = bool(rng.random() < 0.75)
            trig_c = True if fid == "C" else bool(rng.random() < p_trig)
            trig_d = True if fid == "D" else bool(rng.random() < p_trig)
            coverage_map[fid].add(sid)
            item_specs.append((sid, base_pass, {"C": trig_c, "D": trig_d}, "targeted"))

    # Per-item deterministic response potentials for factors A (+0.08), B (-0.08), F (+0.06), C (+tau_c when triggered)
    item_a_helps: Dict[str, bool] = {}
    item_b_hurts: Dict[str, bool] = {}
    item_f_helps: Dict[str, bool] = {}
    item_c_helps: Dict[str, bool] = {}
    for sid, base_pass, trig_map, _kind in item_specs:
        item_a_helps[sid] = (not base_pass) and bool(rng.random() < 0.32)
        item_b_hurts[sid] = base_pass and bool(rng.random() < 0.11)
        item_f_helps[sid] = (not base_pass) and bool(rng.random() < 0.24)
        item_c_helps[sid] = bool(trig_map["C"]) and bool(rng.random() < tau_c)

    records: List[Dict[str, Any]] = []
    for run_id, combo in enumerate(combos):
        levels = dict(zip(factor_ids, combo))
        for sid, base_pass, _trig_map, kind in item_specs:
            # If C helps on this item, item fails when C=0 and passes when C=1
            if item_c_helps[sid]:
                y = 1 if levels["C"] == 1 else 0
            else:
                y = 1 if base_pass else 0
                if levels["A"] == 1 and item_a_helps[sid]:
                    y = 1
                if levels["F"] == 1 and item_f_helps[sid]:
                    y = 1
                if levels["B"] == 1 and item_b_hurts[sid]:
                    y = 0
            if flip_noise > 0.0 and rng.random() < flip_noise:
                y = 1 - y
            records.append(
                {
                    "run_id": run_id,
                    "sample_id": sid,
                    "kind": kind,
                    **levels,
                    "metric": float(y),
                }
            )

    return pd.DataFrame(records), coverage_map, baseline_ids


def run_false_prune_comparison(
    *,
    p_values: Sequence[float] = (0.02, 0.05, 0.20, 1.00),
    contrast_sds: Sequence[float] = (0.08, 0.11, 0.15),
    binary_flip_noises: Sequence[float] = (0.0, 0.02),
    targeted_effects: Sequence[float] = (0.15, 0.25),
    n_baseline: int = 100,
    n_targeted: int = 40,
    equivalence_margin: float = 0.03,
    targeted_margin: float = 0.08,
    min_targeted_items: int = 40,
    alpha: float = 0.05,
    reps: int = 120,
    seed: int = 2026,
    outcome_type: Literal["continuous", "binary"] = "continuous",
) -> List[Dict[str, Any]]:
    """Compare false-prune rates on a real conditional rule (`C`) with vs. without the coverage gate."""
    combos = _design_combos_6f()
    factor_ids = ["A", "B", "C", "D", "E", "F"]
    rows: List[Dict[str, Any]] = []
    run_noise = 0.02
    noise_grid = contrast_sds if outcome_type == "continuous" else binary_flip_noises

    for tau_t in targeted_effects:
        for noise_param in noise_grid:
            het_sd = (
                float(np.sqrt(max(0.0, noise_param**2 - (run_noise / 2.0) ** 2)))
                if outcome_type == "continuous"
                else 0.0
            )
            for p_trig in p_values:
                fp_no_gate = 0
                fp_with_gate = 0
                keep_with_gate = 0

                for r in range(reps):
                    draw_seed = (
                        seed
                        + r * 31
                        + int(round(p_trig * 1000))
                        + int(round(noise_param * 1000)) * 7
                    )
                    if outcome_type == "binary":
                        df, cov_map, base_ids = _generate_binary_design_dataset(
                            combos=combos,
                            factor_ids=factor_ids,
                            n_baseline=n_baseline,
                            n_targeted_per_factor=n_targeted,
                            p_trig=p_trig,
                            tau_c=tau_t,
                            flip_noise=noise_param,
                            seed=draw_seed,
                        )
                        bounded_flag: bool = True
                    else:
                        cfg = DGPConfig(
                            scenario_id=f"fp_p{p_trig}_sd{noise_param}_tau{tau_t}_r{r}",
                            k=6,
                            factor_ids=factor_ids,
                            num_items=n_baseline,
                            num_replicates=1,
                            baseline_intercept=0.55,
                            main_effects={"A": 0.08, "B": -0.08, "F": 0.06},
                            conditional_effects={
                                "C": (p_trig, tau_t),
                                "D": (p_trig, 0.0),
                            },
                            num_targeted_per_factor=n_targeted,
                            item_sd=0.08,
                            noise_sd=run_noise,
                            contrast_heterogeneity_sd=het_sd,
                            outcome_type="continuous",
                            seed=draw_seed,
                        )
                        cube = SyntheticDGP.generate_design_dataset(cfg, combos)
                        df = cube.dataframe
                        cov_map = cube.coverage_map
                        base_ids = cube.baseline_sample_ids
                        bounded_flag = False

                    df_base = df[df["sample_id"].isin(base_ids)]

                    # 1. Unguarded baseline-only audit (coverage=None)
                    audit_ung = run_calibrated_attribution_audit(
                        data=df_base,
                        factor_cols=factor_ids,
                        target_col="metric",
                        alpha=alpha,
                        equivalence_margin=equivalence_margin,
                        bounded_unit_interval=bounded_flag,
                        n_sign_flip=0,
                    )
                    c_ung = next(d for d in audit_ung.factors if d.factor_id == "C")
                    if c_ung.pruning_verdict == "SAFE_TO_PRUNE":
                        fp_no_gate += 1

                    # 2. Coverage-gated audit (baseline F + targeted T)
                    audit_gated = run_calibrated_attribution_audit(
                        data=df,
                        factor_cols=factor_ids,
                        target_col="metric",
                        alpha=alpha,
                        equivalence_margin=equivalence_margin,
                        coverage=cov_map,
                        baseline_sample_ids=base_ids,
                        min_targeted_items=min(min_targeted_items, n_targeted),
                        targeted_margin=targeted_margin,
                        bounded_unit_interval=bounded_flag,
                        overlap_policy="warn",
                        n_sign_flip=0,
                    )
                    c_gated = next(d for d in audit_gated.factors if d.factor_id == "C")
                    if c_gated.pruning_verdict == "SAFE_TO_PRUNE":
                        fp_with_gate += 1
                    elif c_gated.pruning_verdict in {"KEEP", "KEEP_TARGETED"}:
                        keep_with_gate += 1

                rows.append(
                    {
                        "outcome_type": outcome_type,
                        "tau_targeted": tau_t,
                        "contrast_sd": noise_param,
                        "trigger_p": p_trig,
                        "n_baseline": n_baseline,
                        "n_targeted": n_targeted,
                        "equivalence_margin": equivalence_margin,
                        "targeted_margin": targeted_margin,
                        "reps": reps,
                        "false_prune_no_gate": fp_no_gate / reps,
                        "false_prune_with_gate": fp_with_gate / reps,
                        "keep_rate_with_gate": keep_with_gate / reps,
                    }
                )
    return rows


def run_dead_clause_power_grid(
    *,
    n_targeted_grid: Sequence[int] = (36, 40, 50, 60),
    targeted_margin_grid: Sequence[float] = (0.05, 0.06, 0.08),
    contrast_sds: Sequence[float] = (0.08, 0.11, 0.15),
    binary_flip_noises: Sequence[float] = (0.0, 0.02),
    n_baseline: int = 100,
    equivalence_margin: float = 0.03,
    min_targeted_items: int = 36,
    alpha: float = 0.05,
    reps: int = 150,
    seed: int = 4096,
    outcome_type: Literal["continuous", "binary"] = "continuous",
) -> List[Dict[str, Any]]:
    """Measure dead-clause pruning power (overall and targeted NI gate) across (n_T, targeted_margin, noise)."""
    combos = _design_combos_6f()
    factor_ids = ["A", "B", "C", "D", "E", "F"]
    rows: List[Dict[str, Any]] = []
    run_noise = 0.02
    noise_grid = contrast_sds if outcome_type == "continuous" else binary_flip_noises

    for noise_param in noise_grid:
        het_sd = (
            float(np.sqrt(max(0.0, noise_param**2 - (run_noise / 2.0) ** 2)))
            if outcome_type == "continuous"
            else 0.0
        )
        for n_t in n_targeted_grid:
            # Generate `reps` datasets once per (noise_param, n_t) and evaluate every targeted_margin
            draws: List[Tuple[pd.DataFrame, Dict[str, Set[str]], Set[str]]] = []
            for r in range(reps):
                draw_seed = (
                    seed + r * 37 + n_t * 13 + int(round(noise_param * 1000)) * 5
                )
                if outcome_type == "binary":
                    draws.append(
                        _generate_binary_design_dataset(
                            combos=combos,
                            factor_ids=factor_ids,
                            n_baseline=n_baseline,
                            n_targeted_per_factor=n_t,
                            p_trig=0.05,
                            tau_c=0.25,
                            flip_noise=noise_param,
                            seed=draw_seed,
                        )
                    )
                else:
                    cfg = DGPConfig(
                        scenario_id=f"dead_sd{noise_param}_nt{n_t}_r{r}",
                        k=6,
                        factor_ids=factor_ids,
                        num_items=n_baseline,
                        num_replicates=1,
                        baseline_intercept=0.55,
                        main_effects={"A": 0.08, "B": -0.08, "F": 0.06},
                        conditional_effects={"C": (0.05, 0.25), "D": (0.05, 0.0)},
                        num_targeted_per_factor=n_t,
                        item_sd=0.08,
                        noise_sd=run_noise,
                        contrast_heterogeneity_sd=het_sd,
                        outcome_type="continuous",
                        seed=draw_seed,
                    )
                    cube = SyntheticDGP.generate_design_dataset(cfg, combos)
                    draws.append(
                        (cube.dataframe, cube.coverage_map, cube.baseline_sample_ids)
                    )

            bounded_flag = outcome_type == "binary"
            eff_min_t = min(min_targeted_items, n_t)

            for m_t in targeted_margin_grid:
                ni_pass_count = 0
                f_tost_pass_count = 0
                safe_prune_count = 0
                fp_c_count = 0

                for df_draw, cov_map, base_ids in draws:
                    audit = run_calibrated_attribution_audit(
                        data=df_draw,
                        factor_cols=factor_ids,
                        target_col="metric",
                        alpha=alpha,
                        equivalence_margin=equivalence_margin,
                        coverage=cov_map,
                        baseline_sample_ids=base_ids,
                        min_targeted_items=eff_min_t,
                        targeted_margin=m_t,
                        bounded_unit_interval=bounded_flag,
                        overlap_policy="warn",
                        n_sign_flip=0,
                    )
                    by_f = {d.factor_id: d for d in audit.factors}
                    d_dead = by_f["D"]
                    c_real = by_f["C"]

                    if d_dead.tost_p_value < alpha:
                        f_tost_pass_count += 1
                    if (
                        d_dead.p_noninferiority_targeted is not None
                        and d_dead.p_noninferiority_targeted < alpha
                    ):
                        ni_pass_count += 1
                    if d_dead.pruning_verdict == "SAFE_TO_PRUNE":
                        safe_prune_count += 1
                    if c_real.pruning_verdict == "SAFE_TO_PRUNE":
                        fp_c_count += 1

                rows.append(
                    {
                        "outcome_type": outcome_type,
                        "contrast_sd": noise_param,
                        "n_per_factor_discovery": n_t,
                        "targeted_margin": m_t,
                        "n_baseline": n_baseline,
                        "equivalence_margin": equivalence_margin,
                        "reps": reps,
                        "targeted_ni_power": ni_pass_count / reps,
                        "baseline_tost_power": f_tost_pass_count / reps,
                        "joint_prune_power": safe_prune_count / reps,
                        "real_rule_false_prune_rate": fp_c_count / reps,
                    }
                )
    return rows


def run_null_boundary_type1_audit(
    *,
    alpha: float = 0.05,
    reps: int = 500,
    seed: int = 202607,
) -> List[Dict[str, Any]]:
    """Audit exact binary `{0, 1}` and MC signed `{-1, 0, +1}` null-boundary Type I error under Gaffke."""
    rows: List[Dict[str, Any]] = []

    # 1. Exact analytical binomial {0, 1} boundary cells (zero MC variance)
    exact_cells: List[Tuple[str, int, float]] = [
        ("binary_tost_exact", 100, 0.01),
        ("binary_tost_exact", 300, 0.01),
        ("binary_tost_exact", 400, 0.01),
        ("binary_ni_exact", 36, 0.08),
        ("binary_ni_exact", 40, 0.08),
        ("binary_ni_exact", 50, 0.08),
        ("binary_ni_exact", 60, 0.08),
        ("binary_ni_exact", 100, 0.08),
    ]
    for kind, n_items, margin in exact_cells:
        type1 = 0.0
        for k in range(n_items + 1):
            c_vec = np.zeros(n_items, dtype=float)
            c_vec[:k] = 1.0
            if kind == "binary_tost_exact":
                p_val = max(
                    gaffke_p_upper(c_vec, margin, upper=1.0),
                    gaffke_p_upper(-c_vec, margin, upper=1.0),
                )
            else:
                p_val = gaffke_p_upper(c_vec, margin, upper=1.0)
            if p_val < alpha:
                type1 += float(stats.binom.pmf(k, n_items, margin))
            elif k / n_items >= margin:
                break
        rows.append(
            {
                "audit_kind": kind,
                "n_items": n_items,
                "margin": margin,
                "alpha": alpha,
                "reps": None,
                "type1_error": type1,
                "mc_se": 0.0,
                "controlled": bool(type1 <= alpha + 1e-12),
            }
        )

    # 2. Signed {-1, 0, +1} Monte Carlo null boundary (E[C] = margin with p_neg=0.05, p_pos=margin+0.05)
    rng = np.random.default_rng(seed)
    signed_cells: List[Tuple[int, float]] = [
        (40, 0.08),
        (60, 0.08),
        (100, 0.08),
        (300, 0.01),
    ]
    for n_items, margin in signed_cells:
        p_neg = 0.05
        p_pos = margin + p_neg
        p_zero = 1.0 - p_pos - p_neg
        rejects = 0
        for _ in range(reps):
            c_vec = rng.choice(
                np.array([-1.0, 0.0, 1.0]),
                size=n_items,
                p=[p_neg, p_zero, p_pos],
            )
            p_val = gaffke_p_upper(c_vec, margin, upper=1.0)
            if p_val < alpha:
                rejects += 1
        rate = rejects / float(reps)
        se = float(np.sqrt(rate * (1.0 - rate) / float(reps))) if reps > 0 else 0.0
        rows.append(
            {
                "audit_kind": "signed_trinary_ni_mc",
                "n_items": n_items,
                "margin": margin,
                "alpha": alpha,
                "reps": reps,
                "type1_error": rate,
                "mc_se": se,
                "controlled": bool(rate <= alpha + 2.0 * max(se, 1e-4)),
            }
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Section 8.3 Monte Carlo coverage-gate calibration study."
    )
    parser.add_argument(
        "--outcome-type",
        choices=("continuous", "binary", "both"),
        default="both",
        help="Outcome distribution(s) to calibrate (default: both)",
    )
    parser.add_argument("--reps", type=int, default=120, help="Replications per cell")
    parser.add_argument(
        "--equivalence-margin",
        type=float,
        default=0.03,
        help="Baseline TOST equivalence margin (default: 0.03)",
    )
    parser.add_argument(
        "--skip-null-audit",
        action="store_true",
        help="Skip the exact & MC null-boundary Type I error audit",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output JSON path for calibration results",
    )
    args = parser.parse_args()

    outcome_modes: List[Literal["continuous", "binary"]] = (
        ["continuous", "binary"] if args.outcome_type == "both" else [args.outcome_type]
    )

    fp_rows: List[Dict[str, Any]] = []
    power_rows: List[Dict[str, Any]] = []
    for mode in outcome_modes:
        fp_rows.extend(
            run_false_prune_comparison(
                reps=args.reps,
                equivalence_margin=args.equivalence_margin,
                outcome_type=mode,
            )
        )
        power_rows.extend(
            run_dead_clause_power_grid(
                reps=args.reps,
                equivalence_margin=args.equivalence_margin,
                outcome_type=mode,
            )
        )

    null_rows = (
        []
        if args.skip_null_audit
        else run_null_boundary_type1_audit(reps=max(args.reps, 200))
    )

    print("\n=== 1. False-Prune Rate: Unguarded Baseline vs. Coverage Gate ===")
    print(
        _format_github_table(
            [
                [
                    r["outcome_type"],
                    r["tau_targeted"],
                    r["contrast_sd"],
                    r["trigger_p"],
                    f"{r['false_prune_no_gate']:.1%}",
                    f"{r['false_prune_with_gate']:.1%}",
                    f"{r['keep_rate_with_gate']:.1%}",
                ]
                for r in fp_rows
            ],
            headers=[
                "Outcome",
                "tau_T",
                "SD / FlipNoise",
                "p",
                "FP (No Gate)",
                "FP (Gated)",
                "Keep (Gated)",
            ],
        )
    )

    print("\n=== 2. Dead-Clause Pruning Power across (n_T, targeted_margin, Noise) ===")
    print(
        _format_github_table(
            [
                [
                    r["outcome_type"],
                    r["contrast_sd"],
                    r["n_per_factor_discovery"],
                    r["targeted_margin"],
                    f"{r['targeted_ni_power']:.1%}",
                    f"{r['baseline_tost_power']:.1%}",
                    f"{r['joint_prune_power']:.1%}",
                    f"{r['real_rule_false_prune_rate']:.1%}",
                ]
                for r in power_rows
            ],
            headers=[
                "Outcome",
                "SD / FlipNoise",
                "n_T",
                "targeted_margin",
                "NI Power (T)",
                "TOST Power (F)",
                "Joint Prune Power",
                "FP (Real Rule)",
            ],
        )
    )

    if null_rows:
        print("\n=== 3. Null-Boundary Type I Error Audit (Gaffke Bounded-Mean) ===")
        print(
            _format_github_table(
                [
                    [
                        r["audit_kind"],
                        r["n_items"],
                        r["margin"],
                        f"{r['type1_error']:.4f}",
                        f"{r['mc_se']:.4f}",
                        "PASS" if r["controlled"] else "FAIL",
                    ]
                    for r in null_rows
                ],
                headers=[
                    "Audit",
                    "N",
                    "Margin",
                    "Type I Error",
                    "MC SE",
                    "<= alpha",
                ],
            )
        )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "outcome_type": args.outcome_type,
                    "reps": args.reps,
                    "equivalence_margin": args.equivalence_margin,
                    "false_prune_comparison": fp_rows,
                    "dead_clause_power_grid": power_rows,
                    "null_boundary_type1_audit": null_rows,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"\nSaved calibration results to {out_p}")


if __name__ == "__main__":
    main()
