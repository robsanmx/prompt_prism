"""
Adversarial Statistical Calibration & Bounded-Mean Inference Regression Suite (v2.2.1).

Deterministic exact tests (zero Monte Carlo flake) locking down:
1. Exact binomial Type I error <= 0.05 across k=0..N for bounded TOST and targeted NI
   (eliminating the 3.95x TOST and 3.19x NI sparse-flip inflation).
2. Non-zero dead-clause pruning power at shipped defaults (min_targeted_items=40,
   targeted_margin=0.08, alpha=0.05).
3. Exact binomial Type I error <= 0.05 for evaluate_simultaneous_perturbation_certificate()
   and SQuAD-2 sparse continuous F1 determinism / no-blowup (< 0.08, exact ~0.0332 on
   committed benchmark JSON).
4. Gaffke (2005) / Vlassis-Thomas (2026) mathematical properties & all 4 red-team guardrails
   (monotonicity, < 1e-10 Beta vs Gil-Pelaez parity, upper-support ValueError, cluster-ratio
   bounds + skewed-cluster warning, MC fallback determinism +3*SE conservatism).
5. Unbounded certificate regularized studentized bootstrap + Kish ESS < 15 fallback.
6. Legacy optimizer.py grand-mean block intercept and anova.py BH is_significant fixes.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from prompt_prism.analysis import _bounded_bounds as bb
from prompt_prism.analysis._bounded_bounds import (
    gaffke_p_upper,
    gaffke_ratio_p_upper,
    gaffke_ratio_ucb,
    gaffke_ucb,
    min_bounded_items_for_margin,
)
from prompt_prism.analysis.diagnostics import run_calibrated_attribution_audit
from prompt_prism.analysis.selection import (
    CERTIFICATION_ALGORITHM_VERSION,
    evaluate_simultaneous_perturbation_certificate,
)
from prompt_prism.core.factors import Factor
from prompt_prism.core.models import OperatingEnvelopeSpec
from prompt_prism.evaluation.metrics import ExactMatch
from prompt_prism.experiment import Experiment


def _make_binary_contrast_df(
    n_items: int,
    n_flips: int,
    *,
    factor_id: str = "A",
    flip_sign: int = 1,
) -> pd.DataFrame:
    """Build a paired binary {0, 1} DataFrame with exactly `n_flips` contrasts of `flip_sign`."""
    rows = []
    for i in range(n_items):
        sid = f"s_{i:04d}"
        if i < n_flips:
            s0, s1 = (0.0, 1.0) if flip_sign > 0 else (1.0, 0.0)
        else:
            s0, s1 = 1.0, 1.0
        rows.append({"run_id": 0, "sample_id": sid, factor_id: 0, "score": s0})
        rows.append({"run_id": 1, "sample_id": sid, factor_id: 1, "score": s1})
    return pd.DataFrame(rows)


def _sample_cert_envelope(
    env_ids: list[str], *, maximize: bool = True
) -> OperatingEnvelopeSpec:
    return OperatingEnvelopeSpec(
        task_id="calibration_adversarial",
        model_id="mock-model",
        model_version="v1",
        dataset_partition_hash="h_part",
        parser_hash="h_parser",
        perturbation_env_ids=env_ids,
        maximize=maximize,
    )


# ---------------------------------------------------------------------------
# 1. Exact Binomial Type I Error for Bounded TOST and Targeted NI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_items", [100, 300, 400])
def test_binary_tost_exact_type1_error_controlled_at_margin_001(n_items: int):
    """Exact binomial Type I error sum_k Binom(N, m; k) * I[tost_p(k) < 0.05] <= 0.05."""
    margin = 0.01
    alpha = 0.05
    type1 = 0.0
    for k in range(n_items + 1):
        c_vec = np.zeros(n_items, dtype=float)
        c_vec[:k] = 1.0
        p_tost = max(
            gaffke_p_upper(c_vec, margin, upper=1.0),
            gaffke_p_upper(-c_vec, margin, upper=1.0),
        )
        if p_tost < alpha:
            type1 += float(stats.binom.pmf(k, n_items, margin))
        elif k / n_items >= margin:
            # Monotone: no larger k can reject once p_tost >= alpha and k/N >= margin
            break
    assert type1 <= alpha + 1e-12


@pytest.mark.parametrize("n_items", [20, 36, 40, 100])
def test_binary_ni_exact_type1_error_controlled_at_margin_008(n_items: int):
    """Exact binomial Type I error for targeted NI at m_T=0.08 stays <= 0.05 for all N."""
    margin = 0.08
    alpha = 0.05
    type1 = 0.0
    for k in range(n_items + 1):
        c_vec = np.zeros(n_items, dtype=float)
        c_vec[:k] = 1.0
        p_ni = gaffke_p_upper(c_vec, margin, upper=1.0)
        if p_ni < alpha:
            type1 += float(stats.binom.pmf(k, n_items, margin))
        elif k / n_items >= margin:
            break
    assert type1 <= alpha + 1e-12


def test_diagnostics_n300_k1_m001_blocks_false_prune_and_sets_gaffke_method():
    """Specific sparse-flip failure case: N=300, k=1, m=0.01 must give tost_p >= 0.05 and NOT SAFE_TO_PRUNE."""
    df = _make_binary_contrast_df(n_items=300, n_flips=1)
    audit = run_calibrated_attribution_audit(
        df,
        ["A"],
        "score",
        equivalence_margin=0.01,
        alpha=0.05,
        bounded_unit_interval=True,
        n_sign_flip=0,
    )
    assert (
        audit.inference_method
        == "item_clustered_contrast_t_test_with_bh_and_gaffke_tost"
    )
    diag = audit.factors[0]
    # Exact binomial CDF P(Binom(300, 0.01) <= 1) = 0.197650...
    assert diag.tost_p_value == pytest.approx(
        float(stats.binom.cdf(1, 300, 0.01)), abs=1e-9
    )
    assert diag.tost_p_value >= 0.05
    assert diag.pruning_verdict != "SAFE_TO_PRUNE"
    assert diag.pruning_verdict == "INCONCLUSIVE"


def test_diagnostics_tost_method_modes_and_feasibility_warnings():
    """Verify student_t opt-out warning, gaffke on unbounded ValueError, and feasibility warnings."""
    df_small = _make_binary_contrast_df(n_items=30, n_flips=1)

    # Default 'auto' emits feasibility warning since N=30 < N_min(0.05, 0.01)=299
    audit_auto = run_calibrated_attribution_audit(
        df_small,
        ["A"],
        "score",
        equivalence_margin=0.01,
        bounded_unit_interval=True,
        n_sign_flip=0,
    )
    assert any("feasibility warning" in w.lower() for w in audit_auto.warnings)
    assert (
        audit_auto.inference_method
        == "item_clustered_contrast_t_test_with_bh_and_gaffke_tost"
    )

    # Explicit student_t on bounded data emits calibration warning and uses student_t method label
    audit_st = run_calibrated_attribution_audit(
        df_small,
        ["A"],
        "score",
        equivalence_margin=0.01,
        bounded_unit_interval=True,
        n_sign_flip=0,
        tost_method="student_t",
    )
    assert (
        audit_st.inference_method == "item_clustered_contrast_t_test_with_bh_and_tost"
    )
    assert any("tost_method='student_t'" in w for w in audit_st.warnings)
    assert not any("feasibility warning" in w.lower() for w in audit_st.warnings)

    # Explicit student_t fails closed to 1.0 when se == 0 even on bounded data
    df_zero = _make_binary_contrast_df(n_items=400, n_flips=0)
    audit_st_zero = run_calibrated_attribution_audit(
        df_zero,
        ["A"],
        "score",
        equivalence_margin=0.05,
        bounded_unit_interval=True,
        n_sign_flip=0,
        tost_method="student_t",
    )
    assert audit_st_zero.factors[0].tost_p_value == 1.0

    # Explicit gaffke on unbounded data raises ValueError
    df_unbounded = df_small.copy()
    df_unbounded["score"] = df_unbounded["score"] * 100.0 + 50.0
    with pytest.raises(ValueError, match="tost_method='gaffke'"):
        run_calibrated_attribution_audit(
            df_unbounded,
            ["A"],
            "score",
            equivalence_margin=5.0,
            n_sign_flip=0,
            tost_method="gaffke",
        )

    # Invalid tost_method raises ValueError
    with pytest.raises(ValueError, match="tost_method"):
        run_calibrated_attribution_audit(
            df_small,
            ["A"],
            "score",
            tost_method="invalid",  # type: ignore[arg-type]
        )

    # Targeted feasibility warning when min_targeted_items < N_min(alpha, targeted_margin)
    audit_targ_warn = run_calibrated_attribution_audit(
        df_zero,
        ["A"],
        "score",
        coverage={"A": [f"s_{i:04d}" for i in range(40)]},
        overlap_policy="warn",
        bounded_unit_interval=True,
        equivalence_margin=0.01,
        min_targeted_items=20,  # < N_min(0.05, 0.08) = 36
        n_sign_flip=0,
    )
    assert any(
        "min_targeted_items=20 < N_min=36" in w for w in audit_targ_warn.warnings
    )


# ---------------------------------------------------------------------------
# 2. Shipped Default Targeted Power (min_targeted_items=40, m_T=0.08, alpha=0.05)
# ---------------------------------------------------------------------------


def test_default_min_targeted_items_40_dead_binary_clause_achieves_safe_to_prune():
    """At shipped defaults (min_targeted_items=40, m_T=0.08, alpha=0.05), a dead binary
    clause with k=0 flips achieves SAFE_TO_PRUNE (resolving the 0%-power contradiction).
    """
    base_ids = [f"b_{i:04d}" for i in range(300)]
    targ_ids = [f"t_{i:04d}" for i in range(40)]
    rows = []
    for sid in base_ids + targ_ids:
        rows.append({"run_id": 0, "sample_id": sid, "A": 0, "score": 1.0})
        rows.append({"run_id": 1, "sample_id": sid, "A": 1, "score": 1.0})
    df = pd.DataFrame(rows)

    audit = run_calibrated_attribution_audit(
        df,
        ["A"],
        "score",
        coverage={"A": targ_ids},
        baseline_sample_ids=base_ids,
        bounded_unit_interval=True,
        n_sign_flip=0,
    )
    assert audit.min_targeted_items == 40
    assert audit.targeted_margin == pytest.approx(0.08)
    assert min_bounded_items_for_margin(0.05, 0.08) == 36
    assert min_bounded_items_for_margin(0.05, 0.01) == 299
    assert not any("feasibility warning" in w.lower() for w in audit.warnings)

    diag = audit.factors[0]
    assert diag.n_targeted == 40
    assert diag.tost_p_value == pytest.approx(0.99**300, rel=1e-9)
    assert diag.p_noninferiority_targeted == pytest.approx(0.92**40, rel=1e-9)
    assert diag.pruning_verdict == "SAFE_TO_PRUNE"


def test_experiment_diagnose_defaults_min_targeted_40_and_forwards_tost_method():
    """Experiment.diagnose() defaults min_targeted_items=40 and passes tost_method through."""
    factors = [Factor.binary("dead", level_1_content="Filler.")]
    exp = Experiment.from_factors(
        factors=factors,
        data_template="{{ q }}",
        metrics=[ExactMatch()],
        target_metric="exact_match",
    )
    ds = [{"id": f"s_{i:02d}", "q": f"q{i}", "target": "ok"} for i in range(40)]
    exp.run(ds, client=lambda _p: "ok", max_workers=1)

    # Fail-closed default overlap_policy="error" rejects overlapping F/T
    with pytest.raises(ValueError, match="F/T sample overlap"):
        exp.diagnose(
            coverage={"A": [f"s_{i:02d}" for i in range(40)]},
            equivalence_margin=0.08,
            n_sign_flip=0,
        )

    audit_gaffke = exp.diagnose(
        coverage={"A": [f"s_{i:02d}" for i in range(40)]},
        overlap_policy="warn",
        equivalence_margin=0.08,
        n_sign_flip=0,
    )
    assert audit_gaffke.min_targeted_items == 40
    assert audit_gaffke.factors[0].pruning_verdict == "SAFE_TO_PRUNE"
    assert (
        audit_gaffke.inference_method
        == "item_clustered_contrast_t_test_with_bh_and_gaffke_tost"
    )

    audit_st = exp.diagnose(
        coverage={"A": [f"s_{i:02d}" for i in range(40)]},
        overlap_policy="warn",
        equivalence_margin=0.08,
        n_sign_flip=0,
        tost_method="student_t",
    )
    assert (
        audit_st.inference_method == "item_clustered_contrast_t_test_with_bh_and_tost"
    )
    assert audit_st.factors[0].tost_p_value == 1.0

    # Unannotated CustomMetric returning [0, 1] fails closed to bounded_unit_interval=False
    from prompt_prism.evaluation.metrics import CustomMetric

    exp_unannotated = Experiment.from_factors(
        factors=factors,
        data_template="{{ q }}",
        metrics=[CustomMetric(lambda _o, _t: 0.5, name="raw_metric")],
        target_metric="raw_metric",
    )
    exp_unannotated.run(ds, client=lambda _p: "ok", max_workers=1)
    audit_unannotated = exp_unannotated.diagnose(
        equivalence_margin=0.08,
        n_sign_flip=0,
    )
    assert audit_unannotated.bounded_unit_interval_inferred is False
    assert audit_unannotated.factors[0].tost_p_value == 1.0
    assert audit_unannotated.factors[0].pruning_verdict == "INCONCLUSIVE"


# ---------------------------------------------------------------------------
# 3. Exact Binomial Type I Error for Perturbation Certificate (selection.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_items,eps,boundary_k,expected_ucb",
    [
        (100, 0.05, 2, 0.061619),
        (200, 0.02, 1, 0.023498),
    ],
)
def test_perturbation_cert_exact_binary_type1_error_controlled(
    n_items: int, eps: float, boundary_k: int, expected_ucb: float
):
    """Exact binomial Type I error <= 0.05 for evaluate_simultaneous_perturbation_certificate."""
    assert CERTIFICATION_ALGORITHM_VERSION == "promptprism_cert_v3.0.0"
    env = _sample_cert_envelope(["pert_1"])
    ref = [1.0] * n_items
    alpha = 0.05
    type1 = 0.0

    for k in range(n_items + 1):
        if k / n_items >= eps:
            break
        pert = [0.0] * k + [1.0] * (n_items - k)
        cert = evaluate_simultaneous_perturbation_certificate(
            envelope=env,
            reference_scores=ref,
            perturbation_scores_by_env={"pert_1": pert},
            epsilon_stability=eps,
            alpha=alpha,
            n_bootstrap=200,
            seed=0,
            bounded_unit_interval=True,
        )
        if cert.status == "PASS":
            type1 += float(stats.binom.pmf(k, n_items, eps))

    assert type1 <= alpha + 1e-12

    # Specific adversarial boundary case: must FAIL with U95_sim >= eps
    pert_boundary = [0.0] * boundary_k + [1.0] * (n_items - boundary_k)
    cert_b = evaluate_simultaneous_perturbation_certificate(
        envelope=env,
        reference_scores=ref,
        perturbation_scores_by_env={"pert_1": pert_boundary},
        epsilon_stability=eps,
        alpha=alpha,
        n_bootstrap=200,
        seed=0,
        bounded_unit_interval=True,
    )
    assert cert_b.status == "FAIL"
    assert cert_b.d_stability_upper_95_sim is not None
    assert cert_b.d_stability_upper_95_sim >= eps
    assert cert_b.d_stability_upper_95_sim == pytest.approx(expected_ucb, abs=1e-4)
    assert cert_b.recommended_min_n is not None and cert_b.recommended_min_n > n_items


# ---------------------------------------------------------------------------
# 4. SQuAD-2 Sparse Continuous F1 Determinism & No-Blowup
# ---------------------------------------------------------------------------


def test_perturbation_cert_squad_sparse_continuous_f1_deterministic_and_no_blowup():
    """SQuAD-2 sparse continuous F1 drops [0.2, 0.1333, 0.0088] across N=240, E=5
    never blow up to 0.3490 and are strictly deterministic across seeds.
    """
    env_ids = [
        "repeat_r2",
        "fmt_whitespace",
        "fmt_delimiter",
        "word_paraphrase_1",
        "word_paraphrase_2",
    ]
    env = _sample_cert_envelope(env_ids)
    n = 240
    ref = [0.85] * n
    repeat_drops = [0.2, 0.1333, 0.0088] + [0.0] * (n - 3)
    pert_by_env = {
        "repeat_r2": [r - d for r, d in zip(ref, repeat_drops)],
        "fmt_whitespace": list(ref),
        "fmt_delimiter": [r - (0.05 if i == 0 else 0.0) for i, r in enumerate(ref)],
        "word_paraphrase_1": [r - (0.10 if i < 2 else 0.0) for i, r in enumerate(ref)],
        "word_paraphrase_2": list(ref),
    }

    u95_values = []
    for seed in (0, 1, 42):
        cert = evaluate_simultaneous_perturbation_certificate(
            envelope=env,
            reference_scores=ref,
            perturbation_scores_by_env=pert_by_env,
            epsilon_stability=0.02,
            alpha=0.05,
            n_bootstrap=200,
            seed=seed,
            bounded_unit_interval=True,
        )
        assert cert.d_stability_upper_95_sim is not None
        assert cert.d_stability_upper_95_sim < 0.08
        u95_values.append(cert.d_stability_upper_95_sim)
    # Deterministic across all seeds
    assert u95_values[0] == pytest.approx(u95_values[1], abs=1e-12)
    assert u95_values[0] == pytest.approx(u95_values[2], abs=1e-12)

    # Also verify exact match (~0.0332) on committed Paper 2 SQuAD-2 JSON if present
    squad_json = (
        Path(__file__).resolve().parent.parent
        / "research"
        / "results"
        / "dspy_benchmark"
        / "squad2_prism_stabilized"
        / "confirmation_scores.json"
    )
    if squad_json.is_file():
        payload = json.loads(squad_json.read_text(encoding="utf-8"))
        outer = payload["outer_scores_by_env"]
        ref_sq = outer["ref"]
        pert_sq = {k: v for k, v in outer.items() if k != "ref"}
        env_sq = _sample_cert_envelope(sorted(pert_sq.keys()))
        cert_sq_0 = evaluate_simultaneous_perturbation_certificate(
            envelope=env_sq,
            reference_scores=ref_sq,
            perturbation_scores_by_env=pert_sq,
            epsilon_stability=0.02,
            alpha=0.05,
            seed=0,
            bounded_unit_interval=True,
        )
        cert_sq_42 = evaluate_simultaneous_perturbation_certificate(
            envelope=env_sq,
            reference_scores=ref_sq,
            perturbation_scores_by_env=pert_sq,
            epsilon_stability=0.02,
            alpha=0.05,
            seed=42,
            bounded_unit_interval=True,
        )
        assert cert_sq_0.d_stability_upper_95_sim == pytest.approx(0.0332, abs=5e-4)
        assert cert_sq_0.d_stability_upper_95_sim == pytest.approx(
            cert_sq_42.d_stability_upper_95_sim, abs=1e-12
        )
        assert cert_sq_0.recommended_min_n is not None
        assert cert_sq_0.recommended_min_n > len(ref_sq)


# ---------------------------------------------------------------------------
# 5. Gaffke Engine Properties, Guardrails & Unbounded Bootstrap Fallback
# ---------------------------------------------------------------------------


def test_gaffke_beta_vs_gil_pelaez_parity_under_1e10():
    """Closed-form Beta reduction agrees with direct Gil-Pelaez quad to < 1e-10."""
    max_diff = 0.0
    for n in (20, 40, 100, 300, 500):
        for k in (0, 1, 2):
            vals = np.array([1.0] * k + [0.0] * (n - k), dtype=float)
            for m in (0.01, 0.05, 0.08):
                p_beta = gaffke_p_upper(vals, m, upper=1.0)
                p_binom = float(stats.binom.cdf(k, n, m))

                # Evaluate Gil-Pelaez integral directly without 2-point Beta short-circuit
                uniq, counts = bb._group_shifted_with_upper(vals, m, 1.0)
                nz = np.abs(uniq) > 0.0
                d, r = uniq[nz], counts[nz]
                scale = math.sqrt(float(np.sum(r * d * d)))
                a = d / scale

                def _integ(t: float, _a=a, _r=r) -> float:
                    if t == 0.0:
                        return float(np.dot(_r, _a))
                    ta = t * _a
                    lm = -0.5 * float(np.dot(_r, np.log1p(ta * ta)))
                    if lm < -700.0:
                        return 0.0
                    return math.exp(lm) * math.sin(float(np.dot(_r, np.arctan(ta)))) / t

                val, err = integrate.quad(
                    _integ, 0.0, np.inf, epsabs=1e-11, epsrel=1e-11, limit=200
                )
                assert err < 1e-9
                p_gp = 0.5 + val / math.pi
                max_diff = max(max_diff, abs(p_beta - p_binom), abs(p_beta - p_gp))
    assert max_diff < 1e-10


def test_gaffke_monotonicity_and_upper_support_validation():
    """Incrementing any c_i never decreases p_upper or UCB; exceeding upper raises ValueError."""
    base = np.array([-0.15, -0.05, 0.0, 0.0, 0.02, 0.05, 0.12, 0.20, 0.0, -0.02])
    p0 = gaffke_p_upper(base, 0.10, upper=1.0)
    u0 = gaffke_ucb(base, alpha=0.05, upper=1.0)
    for idx in range(len(base)):
        bumped = base.copy()
        bumped[idx] = min(1.0, bumped[idx] + 0.15)
        assert gaffke_p_upper(bumped, 0.10, upper=1.0) >= p0 - 1e-12
        assert gaffke_ucb(bumped, alpha=0.05, upper=1.0) >= u0 - 1e-12

    # Monotonicity in margin: higher margin -> smaller or equal p_upper
    p_lo = gaffke_p_upper(base, 0.05, upper=1.0)
    p_hi = gaffke_p_upper(base, 0.25, upper=1.0)
    assert p_hi <= p_lo

    # Exact UCB inversion check: p_upper(base, ucb) == alpha
    assert gaffke_p_upper(base, u0, upper=1.0) == pytest.approx(0.05, abs=1e-8)

    # Guardrail #2: c > upper raises ValueError
    with pytest.raises(ValueError, match="upper support"):
        gaffke_p_upper([0.0, 1.05], 0.05, upper=1.0)
    with pytest.raises(ValueError, match="upper support"):
        gaffke_ucb([0.0, 1.05], alpha=0.05, upper=1.0)
    with pytest.raises(ValueError, match="upper \\* cluster_sizes"):
        gaffke_ratio_p_upper([0.0, 2.5], [1.0, 2.0], 0.05, upper=1.0)
    with pytest.raises(ValueError, match="upper \\* cluster_sizes"):
        gaffke_ratio_ucb([0.0, 2.5], [1.0, 2.0], alpha=0.05, upper=1.0)


def test_gaffke_ratio_unequal_clusters_and_skewed_cluster_warning():
    """Verify unequal cluster ratio-mean Gaffke inversion and skewed-cluster UserWarning."""
    # Equal cluster sizes reduce identically to standard gaffke_ucb
    rng = np.random.default_rng(17)
    means = np.clip(rng.normal(0.0, 0.04, size=60), -1.0, 1.0)
    eq_sizes = np.full(60, 3.0)
    assert gaffke_ratio_ucb(
        means * 3.0, eq_sizes, alpha=0.05, upper=1.0
    ) == pytest.approx(gaffke_ucb(means, alpha=0.05, upper=1.0), abs=1e-11)

    # Mildly unequal clusters (sizes in {1, 2, 3}, m_max/m_bar = 1.5 <= 2.0): no skew warning
    mild_sizes = np.array([1.0, 2.0, 3.0] * 30)
    mild_sums = np.zeros_like(mild_sizes)
    mild_sums[0] = 0.5
    mild_sums[1] = 0.2
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        u_mild = gaffke_ratio_ucb(mild_sums, mild_sizes, alpha=0.05, upper=1.0)
        p_at_u = gaffke_ratio_p_upper(mild_sums, mild_sizes, u_mild, upper=1.0)
    assert not caught
    assert p_at_u == pytest.approx(0.05, abs=1e-8)

    # Highly skewed clusters (99x1 + 1x20, m_max/m_bar ~ 16.8 > 2.0): emits UserWarning
    skew_sizes = np.array([1.0] * 99 + [20.0])
    skew_sums = np.zeros_like(skew_sizes)
    with pytest.warns(UserWarning, match="Skewed cluster sizes"):
        u_skew = gaffke_ratio_ucb(skew_sums, skew_sizes, alpha=0.05, upper=1.0)
    assert u_skew > 0.20

    # Also verify warning + diagnostic_note propagation through selection.py
    group_ids = [f"g_{i:03d}" for i in range(99)] + ["g_giant"] * 20
    n_tot = len(group_ids)
    env = _sample_cert_envelope(["pert_1"])
    with pytest.warns(UserWarning, match="Skewed cluster sizes"):
        cert = evaluate_simultaneous_perturbation_certificate(
            envelope=env,
            reference_scores=[1.0] * n_tot,
            perturbation_scores_by_env={"pert_1": [1.0] * n_tot},
            group_ids=group_ids,
            epsilon_stability=0.05,
            alpha=0.05,
            bounded_unit_interval=True,
        )
    assert cert.status == "FAIL"
    assert cert.diagnostic_note is not None
    assert "skewed cluster sizes" in cert.diagnostic_note.lower()


def test_gaffke_quad_error_triggers_deterministic_conservative_mc_fallback(monkeypatch):
    """Guardrail #4: quad error > 1e-6 falls back to deterministic seeded MC (B=200_000 + 3*SE)."""
    vals = np.array([-0.10, -0.02, 0.0, 0.0, 0.03, 0.08, 0.15] * 10, dtype=float)
    exact_p = gaffke_p_upper(vals, 0.08, upper=1.0)

    monkeypatch.setattr(
        bb.integrate,
        "quad",
        lambda *_args, **_kwargs: (0.0, 1e-3),
    )
    mc_p1 = gaffke_p_upper(vals, 0.08, upper=1.0, seed=123)
    mc_p2 = gaffke_p_upper(vals, 0.08, upper=1.0, seed=123)
    assert mc_p1 == mc_p2
    assert mc_p1 >= exact_p - 1e-4  # +3*SE conservative margin
    assert abs(mc_p1 - exact_p) < 0.01


def test_unbounded_certificate_sparse_kish_ess_triggers_nonstudentized_fallback():
    """Unbounded metric with sparse residuals (Kish ESS < 15) emits warning and uses
    non-studentized cluster percentile max-bootstrap without b_se explosion.
    """
    env = _sample_cert_envelope(["latency_pert"], maximize=False)
    n = 100
    ref = [100.0] * n
    # Only 2 items jump by +20ms (Kish ESS ~ 2.0 < 15), mean adverse drop = +0.4ms
    pert = [120.0, 120.0] + [100.0] * (n - 2)
    with pytest.warns(UserWarning, match="Kish ESS"):
        cert = evaluate_simultaneous_perturbation_certificate(
            envelope=env,
            reference_scores=ref,
            perturbation_scores_by_env={"latency_pert": pert},
            maximize=False,
            epsilon_stability=5.0,
            alpha=0.05,
            n_bootstrap=500,
            seed=7,
            bounded_unit_interval=False,
        )
    assert cert.status == "PASS"
    assert cert.d_stability_estimate == pytest.approx(0.4)
    assert cert.d_stability_upper_95_sim is not None
    # Reasonable upper bound (~1.0-1.6ms), never studentized explosion
    assert 0.4 < cert.d_stability_upper_95_sim < 3.0
    assert cert.diagnostic_note is not None
    assert "Kish ESS" in cert.diagnostic_note


def test_unbounded_certificate_dense_ess_regularized_studentized_bootstrap():
    """Dense unbounded metric (Kish ESS >= 15) uses regularized studentized bootstrap-t
    without emitting the sparse-ESS fallback warning.
    """
    rng = np.random.default_rng(123)
    env = _sample_cert_envelope(["lat_env_1", "lat_env_2"], maximize=False)
    n = 80
    ref = 200.0 + rng.normal(0.0, 5.0, size=n)
    pert1 = ref + 1.5 + rng.normal(0.0, 2.0, size=n)
    pert2 = ref + 2.0 + rng.normal(0.0, 2.0, size=n)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cert = evaluate_simultaneous_perturbation_certificate(
            envelope=env,
            reference_scores=ref,
            perturbation_scores_by_env={"lat_env_1": pert1, "lat_env_2": pert2},
            maximize=False,
            epsilon_stability=5.0,
            alpha=0.05,
            n_bootstrap=500,
            seed=11,
            bounded_unit_interval=False,
        )
    assert not any("Kish ESS" in str(w.message) for w in caught)
    assert cert.status == "PASS"
    assert cert.d_stability_upper_95_sim is not None
    assert cert.d_stability_estimate is not None
    assert cert.d_stability_estimate < cert.d_stability_upper_95_sim < 5.0


# ---------------------------------------------------------------------------
# 6. Benjamini-Hochberg FDR Monotonicity & Exact Step-Up Parity
# ---------------------------------------------------------------------------


def test_benjamini_hochberg_monotone_and_exact_adjusted_pvalues():
    """Verify _benjamini_hochberg matches exact BH step-up formula, preserves monotonicity, and clamps to [0, 1]."""
    from prompt_prism.analysis.diagnostics import _benjamini_hochberg

    assert _benjamini_hochberg([]) == []

    # Hand-computed BH step-up for p_raw = [0.04, 0.041, 0.90, 0.90, 0.90], m=5:
    # Sorted ranks (1..5):
    #   r=5: 0.90 * 5/5 = 0.90
    #   r=4: min(0.90, 0.90 * 5/4 = 1.125) = 0.90
    #   r=3: min(0.90, 0.90 * 5/3 = 1.500) = 0.90
    #   r=2: min(0.90, 0.041 * 5/2 = 0.1025) = 0.1025
    #   r=1: min(0.1025, 0.04 * 5/1 = 0.20) = 0.1025
    p_raw = [0.04, 0.041, 0.90, 0.90, 0.90]
    expected_q = [0.1025, 0.1025, 0.90, 0.90, 0.90]
    q_vals = _benjamini_hochberg(p_raw)
    np.testing.assert_allclose(q_vals, expected_q, atol=1e-12)

    # Unsorted input preserves original index mapping and rank-order monotonicity
    p_unsorted = [0.90, 0.04, 0.50, 0.005, 0.041]
    q_unsorted = _benjamini_hochberg(p_unsorted)
    assert all(0.0 <= q <= 1.0 for q in q_unsorted)
    for i in range(len(p_unsorted)):
        for j in range(len(p_unsorted)):
            if p_unsorted[i] <= p_unsorted[j]:
                assert q_unsorted[i] <= q_unsorted[j] + 1e-12


# ---------------------------------------------------------------------------
# 7. v2.3.0 Hardening: bounded_unit_interval Warning, F/T Overlap Policy,
#    Orthogonality/Aliasing, Small-N Sign-Flip Gating & Cumulative Budget
# ---------------------------------------------------------------------------


def test_bounded_unit_interval_auto_inference_warning_vs_explicit_false():
    """Auto-inferring bounded_unit_interval=True from [0, 1] scores sets flag & warns;
    explicit False treats sub-second latency [0.2, 0.9] as unbounded (failing closed on se==0).
    """
    rows = []
    for i in range(60):
        val = 0.20 + 0.70 * (i / 59.0)
        rows.append({"run_id": 0, "sample_id": f"s_{i:03d}", "A": 0, "latency_s": val})
        rows.append({"run_id": 1, "sample_id": f"s_{i:03d}", "A": 1, "latency_s": val})
    df = pd.DataFrame(rows)

    # 0. Fail-closed v3.0.0 default (omitting bounded_unit_interval): treats [0, 1] as unbounded!
    audit_default = run_calibrated_attribution_audit(
        df,
        ["A"],
        "latency_s",
        maximize=False,
        equivalence_margin=0.08,
        n_sign_flip=0,
    )
    assert audit_default.bounded_unit_interval_inferred is False
    assert not any(
        "Auto-inferred bounded_unit_interval=True" in w for w in audit_default.warnings
    )
    assert audit_default.factors[0].tost_p_value == 1.0
    assert audit_default.factors[0].pruning_verdict == "INCONCLUSIVE"

    # 1. Explicit bounded_unit_interval=None opts into legacy auto-inference in diagnostics.py
    audit_inferred = run_calibrated_attribution_audit(
        df,
        ["A"],
        "latency_s",
        maximize=False,
        equivalence_margin=0.08,
        bounded_unit_interval=None,
        n_sign_flip=0,
    )
    assert audit_inferred.bounded_unit_interval_inferred is True
    assert any(
        "Auto-inferred bounded_unit_interval=True" in w for w in audit_inferred.warnings
    )
    assert audit_inferred.factors[0].pruning_verdict == "SAFE_TO_PRUNE"

    # 2. Explicit bounded_unit_interval=False -> unbounded zero-var fails closed to 1.0
    audit_unbounded = run_calibrated_attribution_audit(
        df,
        ["A"],
        "latency_s",
        maximize=False,
        equivalence_margin=0.08,
        bounded_unit_interval=False,
        n_sign_flip=0,
    )
    assert audit_unbounded.bounded_unit_interval_inferred is False
    assert not any(
        "Auto-inferred bounded_unit_interval=True" in w
        for w in audit_unbounded.warnings
    )
    assert audit_unbounded.factors[0].tost_p_value == 1.0
    assert audit_unbounded.factors[0].pruning_verdict == "INCONCLUSIVE"

    # 3. Explicit bounded_unit_interval=True -> no inference warning
    audit_explicit_true = run_calibrated_attribution_audit(
        df,
        ["A"],
        "latency_s",
        maximize=False,
        equivalence_margin=0.08,
        bounded_unit_interval=True,
        n_sign_flip=0,
    )
    assert audit_explicit_true.bounded_unit_interval_inferred is False
    assert not any(
        "Auto-inferred bounded_unit_interval=True" in w
        for w in audit_explicit_true.warnings
    )

    # 4. selection.py fails closed by default (omitting bounded_unit_interval) with zero auto-infer warning
    env = _sample_cert_envelope(["pert_1"], maximize=False)
    ref_lat = [0.20 + 0.70 * (i / 59.0) for i in range(60)]
    with warnings.catch_warnings(record=True) as caught_default:
        warnings.simplefilter("always")
        cert_default = evaluate_simultaneous_perturbation_certificate(
            envelope=env,
            reference_scores=ref_lat,
            perturbation_scores_by_env={"pert_1": list(ref_lat)},
            maximize=False,
            epsilon_stability=0.08,
        )
    assert not any("Auto-inferred" in str(w.message) for w in caught_default)
    assert cert_default.status == "INVALID/OUT_OF_ENVELOPE"

    # Explicit bounded_unit_interval=None emits UserWarning + diagnostic_note when auto-inferring [0, 1]
    with pytest.warns(UserWarning, match="Auto-inferred bounded_unit_interval=True"):
        cert_inferred = evaluate_simultaneous_perturbation_certificate(
            envelope=env,
            reference_scores=ref_lat,
            perturbation_scores_by_env={"pert_1": list(ref_lat)},
            maximize=False,
            epsilon_stability=0.08,
            bounded_unit_interval=None,
        )
    assert cert_inferred.diagnostic_note is not None
    assert "auto-inferred" in cert_inferred.diagnostic_note.lower()

    # With bounded_unit_interval=False, zero-var sub-second latency fails closed to INVALID
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cert_unb = evaluate_simultaneous_perturbation_certificate(
            envelope=env,
            reference_scores=ref_lat,
            perturbation_scores_by_env={"pert_1": list(ref_lat)},
            maximize=False,
            epsilon_stability=0.08,
            bounded_unit_interval=False,
        )
    assert not any("Auto-inferred" in str(w.message) for w in caught)
    assert cert_unb.status == "INVALID/OUT_OF_ENVELOPE"


def test_ft_overlap_policy_warn_exclude_targeted_and_error():
    """Verify F/T overlap_policy='warn', 'exclude_targeted', and 'error' behaviors."""
    base_ids = [f"b_{i:03d}" for i in range(60)]
    targ_ids = [f"t_{i:03d}" for i in range(40)]
    rows = []
    for sid in base_ids + targ_ids:
        is_targ = sid.startswith("t_")
        rows.append(
            {"run_id": 0, "sample_id": sid, "A": 0, "score": 0.2 if is_targ else 0.8}
        )
        rows.append(
            {"run_id": 1, "sample_id": sid, "A": 1, "score": 0.9 if is_targ else 0.8}
        )
    df = pd.DataFrame(rows)

    # 1. Default 'warn': records f_t_overlap_count=40, fraction=0.4, emits warning
    audit_warn = run_calibrated_attribution_audit(
        df,
        ["A"],
        "score",
        coverage={"A": targ_ids},
        overlap_policy="warn",
        bounded_unit_interval=True,
        n_sign_flip=0,
    )
    assert audit_warn.f_t_overlap_count == 40
    assert audit_warn.f_t_overlap_fraction == pytest.approx(0.40)
    assert audit_warn.n_items == 100
    assert any("F/T overlap detected" in w for w in audit_warn.warnings)

    # 2. 'exclude_targeted': filters F to disjoint 60 baseline items -> overlap=0, delta_F=0.0, KEEP_TARGETED
    audit_excl = run_calibrated_attribution_audit(
        df,
        ["A"],
        "score",
        coverage={"A": targ_ids},
        overlap_policy="exclude_targeted",
        bounded_unit_interval=True,
        n_sign_flip=0,
    )
    assert audit_excl.f_t_overlap_count == 0
    assert audit_excl.f_t_overlap_fraction == 0.0
    assert audit_excl.baseline_only_full_set is True
    assert audit_excl.n_items == 60
    assert audit_excl.factors[0].effect_delta == pytest.approx(0.0)
    assert audit_excl.factors[0].pruning_verdict == "KEEP_TARGETED"

    # 'exclude_targeted' raises ValueError if every item is targeted (empty F)
    with pytest.raises(ValueError, match="removed all primary F rows"):
        run_calibrated_attribution_audit(
            df,
            ["A"],
            "score",
            coverage={"A": base_ids + targ_ids},
            overlap_policy="exclude_targeted",
            bounded_unit_interval=True,
            n_sign_flip=0,
        )

    # 3. Default ('error') and explicit 'error': raise ValueError on any overlap
    with pytest.raises(ValueError, match="F/T sample overlap"):
        run_calibrated_attribution_audit(
            df,
            ["A"],
            "score",
            coverage={"A": targ_ids},
            bounded_unit_interval=True,
            n_sign_flip=0,
        )
    with pytest.raises(ValueError, match="F/T sample overlap"):
        run_calibrated_attribution_audit(
            df,
            ["A"],
            "score",
            coverage={"A": targ_ids},
            overlap_policy="error",
            bounded_unit_interval=True,
            n_sign_flip=0,
        )

    # Invalid policy raises ValueError
    with pytest.raises(ValueError, match="overlap_policy"):
        run_calibrated_attribution_audit(
            df,
            ["A"],
            "score",
            overlap_policy="ignore",  # type: ignore[arg-type]
            bounded_unit_interval=True,
            n_sign_flip=0,
        )


def test_design_orthogonality_warning_strict_error_and_res3_aliased_2fi():
    """Verify non-orthogonal G detection (rho=0.5), strict_orthogonality=True raise, and Res III aliased_2fi."""
    # Balanced non-orthogonal 8-run design with rho_AB = +0.5:
    # 3x (1,1), 1x (1,0), 1x (0,1), 3x (0,0) -> mean(x_A)=0, mean(x_B)=0, G_AB = 4/8 = 0.5, cond(G)=3.0
    runs_nonortho = [
        (0, 1, 1),
        (1, 1, 1),
        (2, 1, 1),
        (3, 1, 0),
        (4, 0, 1),
        (5, 0, 0),
        (6, 0, 0),
        (7, 0, 0),
    ]
    rows = []
    for i in range(40):
        for rid, a, b in runs_nonortho:
            rows.append(
                {
                    "run_id": rid,
                    "sample_id": f"s_{i:03d}",
                    "A": a,
                    "B": b,
                    "score": 0.5 + 0.2 * a,
                }
            )
    df_nonortho = pd.DataFrame(rows)

    audit_warn = run_calibrated_attribution_audit(
        df_nonortho,
        ["A", "B"],
        "score",
        bounded_unit_interval=True,
        strict_orthogonality=False,
        n_sign_flip=0,
    )
    assert audit_warn.design_orthogonality_max_corr == pytest.approx(0.5, abs=1e-9)
    assert audit_warn.design_condition_number == pytest.approx(3.0, abs=1e-9)
    assert any("Non-orthogonal" in w and "(A, B)" in w for w in audit_warn.warnings)

    # Default strict_orthogonality=True raises ValueError on non-orthogonal design
    with pytest.raises(ValueError, match="Non-orthogonal"):
        run_calibrated_attribution_audit(
            df_nonortho,
            ["A", "B"],
            "score",
            bounded_unit_interval=True,
            n_sign_flip=0,
        )

    with pytest.raises(ValueError, match="Non-orthogonal"):
        run_calibrated_attribution_audit(
            df_nonortho,
            ["A", "B"],
            "score",
            bounded_unit_interval=True,
            strict_orthogonality=True,
            n_sign_flip=0,
        )

    # Resolution III auto-wiring through Experiment.diagnose() populates aliased_2fi & design_resolution
    factors = [
        Factor.binary("alpha", level_1_content="Alpha."),
        Factor.binary("beta", level_1_content="Beta."),
        Factor.binary("gamma", level_1_content="Gamma."),
    ]
    exp_res3 = Experiment.from_factors(
        factors=factors,
        design="2(3-1)III",
        data_template="{{ q }}",
        metrics=[ExactMatch()],
        target_metric="exact_match",
    )
    ds = [{"id": f"q_{i:02d}", "q": f"Q{i}", "target": "ok"} for i in range(20)]
    exp_res3.run(
        ds, client=lambda p: "ok" if "Alpha." in str(p) else "no", max_workers=1
    )
    audit_res3 = exp_res3.diagnose(n_sign_flip=0)
    assert audit_res3.design_resolution == 3
    assert audit_res3.design_orthogonality_max_corr == pytest.approx(0.0, abs=1e-12)
    assert audit_res3.design_condition_number == pytest.approx(1.0, abs=1e-12)
    by_fid = {d.factor_id: d for d in audit_res3.factors}
    assert by_fid["A"].aliased_2fi == ["BC"]
    assert by_fid["B"].aliased_2fi == ["AC"]
    assert by_fid["C"].aliased_2fi == ["AB"]
    assert any(
        "Resolution 3" in w and "Aliased main effects" in w for w in audit_res3.warnings
    )


def test_small_n_skewed_outlier_gated_by_sign_flip_p_value():
    """On skewed small-N (N=25, 4 discrete flips + 21 zeros), Student-t gives q<0.05
    but exact Rademacher sign-flip gives q_flip > 0.10 -> gated to INCONCLUSIVE when enabled.
    """
    rows = []
    for i in range(25):
        s0 = 0.50
        s1 = 0.90 if i < 4 else 0.50
        rows.append({"run_id": 0, "sample_id": f"s_{i:02d}", "A": 0, "score": s0})
        rows.append({"run_id": 1, "sample_id": f"s_{i:02d}", "A": 1, "score": s1})
    df = pd.DataFrame(rows)

    audit_gated = run_calibrated_attribution_audit(
        df,
        ["A"],
        "score",
        equivalence_margin=0.01,
        bounded_unit_interval=True,
        n_sign_flip=2000,
        seed=42,
        require_sign_flip_small_n=True,
        small_n_threshold=100,
    )
    diag_g = audit_gated.factors[0]
    assert diag_g.q_value_bh < 0.05
    assert (
        diag_g.q_value_bh_sign_flip is not None and diag_g.q_value_bh_sign_flip > 0.10
    )
    assert diag_g.pruning_verdict == "INCONCLUSIVE"

    # Disabling require_sign_flip_small_n allows raw t-test q_bh < 0.05 to emit KEEP
    audit_ungated = run_calibrated_attribution_audit(
        df,
        ["A"],
        "score",
        equivalence_margin=0.01,
        bounded_unit_interval=True,
        n_sign_flip=2000,
        seed=42,
        require_sign_flip_small_n=False,
    )
    assert audit_ungated.factors[0].pruning_verdict == "KEEP"

    # Low n_sign_flip granularity warning when 0 < n_sign_flip < ceil(10 * k / alpha)
    audit_low_flip = run_calibrated_attribution_audit(
        df,
        ["A"],
        "score",
        bounded_unit_interval=True,
        n_sign_flip=50,
        seed=42,
    )
    assert any("Low sign-flip resolution" in w for w in audit_low_flip.warnings)


def test_cumulative_pruning_budget_caps_subset_and_warns_unobserved_corner():
    """5 individually SAFE_TO_PRUNE clauses in 2(5-1)V (unobserved all-zero corner) with
    max_cumulative_pruning_loss=0.025 cap recommended_prune_factors so joint_pruning_upper_bound < 0.025.
    """
    from prompt_prism.design.generators import FractionalFactorialGenerator

    design = FractionalFactorialGenerator.from_plan_id("2(5-1)V")
    fids = list(
        design.factor_ids
    )  # A..E; in 2(5-1)V (E=ABCD), (0,0,0,0,0) is UNOBSERVED!

    # Construct 320 items with exact Walsh-orthogonal item-level contrasts:
    # each factor j has exact mean +0.006 and SE=0.00448 (q_bh=0.18 > 0.05, TOST p=0.023 < 0.05 -> SAFE_TO_PRUNE),
    # while all 5 together sum to +0.030 (joint 95% UCB ~0.0465 >> 0.025)!
    rows = []
    for i in range(320):
        item_base = 10.0 + 0.05 * ((i % 7) - 3)
        walsh = [1.0 if ((i >> j) & 1) else -1.0 for j in range(5)]
        item_shifts = {fids[j]: 0.006 + 0.08 * walsh[j] for j in range(5)}
        for run in design.runs:
            lvls = run.factor_levels
            y = item_base + sum(item_shifts[f] * lvls[f] for f in fids)
            rows.append(
                {
                    "run_id": run.run_id,
                    "sample_id": f"s_{i:03d}",
                    **lvls,
                    "score": y,
                }
            )
    df = pd.DataFrame(rows)

    # 0. Default max_cumulative_pruning_loss="auto" enforces joint UCB < equivalence_margin (0.015)!
    audit_auto_budget = run_calibrated_attribution_audit(
        df,
        fids,
        "score",
        equivalence_margin=0.015,
        bounded_unit_interval=False,
        n_sign_flip=0,
    )
    assert all(d.pruning_verdict == "SAFE_TO_PRUNE" for d in audit_auto_budget.factors)
    assert len(audit_auto_budget.recommended_prune_factors) < 5
    assert audit_auto_budget.joint_pruning_upper_bound is not None
    assert audit_auto_budget.joint_pruning_upper_bound < 0.015

    # 1. Explicit max_cumulative_pruning_loss=None disables cumulative budget: all 5 recommended, joint UCB > 0.04, unobserved (0,0,0,0,0) warns!
    audit_unconstrained = run_calibrated_attribution_audit(
        df,
        fids,
        "score",
        equivalence_margin=0.015,
        bounded_unit_interval=False,
        max_cumulative_pruning_loss=None,
        n_sign_flip=0,
    )
    assert all(
        d.pruning_verdict == "SAFE_TO_PRUNE" for d in audit_unconstrained.factors
    )
    assert len(audit_unconstrained.recommended_prune_factors) == 5
    assert audit_unconstrained.joint_pruning_upper_bound is not None
    assert audit_unconstrained.joint_pruning_upper_bound > 0.04
    assert any(
        "unobserved in the screening design matrix" in w
        for w in audit_unconstrained.warnings
    )

    # 2. With max_cumulative_pruning_loss=0.025 and token_costs: greedy caps subset to ["E", "D"]
    #    (prioritizing highest token_cost / max(1e-4, u_j)) with joint_pruning_upper_bound < 0.025
    tok_costs = {"A": 50, "B": 60, "C": 70, "D": 400, "E": 500}
    audit_capped = run_calibrated_attribution_audit(
        df,
        fids,
        "score",
        equivalence_margin=0.015,
        bounded_unit_interval=False,
        token_costs=tok_costs,
        max_cumulative_pruning_loss=0.025,
        n_sign_flip=0,
    )
    assert audit_capped.recommended_prune_factors == ["E", "D"]
    assert audit_capped.estimated_prunable_tokens == 900
    assert audit_capped.joint_pruning_upper_bound is not None
    assert audit_capped.joint_pruning_upper_bound < 0.025
    assert any(
        "Cumulative pruning budget" in w and "held back" in w
        for w in audit_capped.warnings
    )

    # 3. Bounded Gaffke cumulative pruning budget check: 4 dead binary clauses in 2(4-1)IV
    design4 = FractionalFactorialGenerator.from_plan_id("2(4-1)IV")
    fids4 = list(design4.factor_ids)
    b_rows = []
    for i in range(400):
        for run in design4.runs:
            lvls = run.factor_levels
            # 1 positive flip on item 0 for each factor (delta=+0.0025 each; sum=0.010 across 4)
            y = 1.0 if (i > 0 or all(lvls[f] == 1 for f in fids4)) else 0.0
            b_rows.append(
                {
                    "run_id": run.run_id,
                    "sample_id": f"b_{i:03d}",
                    **lvls,
                    "score": y,
                }
            )
    df_b4 = pd.DataFrame(b_rows)
    audit_b4 = run_calibrated_attribution_audit(
        df_b4,
        fids4,
        "score",
        equivalence_margin=0.02,
        bounded_unit_interval=True,
        max_cumulative_pruning_loss=0.025,
        n_sign_flip=0,
    )
    assert audit_b4.joint_pruning_upper_bound is not None
    assert audit_b4.joint_pruning_upper_bound < 0.025
