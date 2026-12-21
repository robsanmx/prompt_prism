"""
Bounded Operating-Envelope Stability Certification.

Provides:
- `evaluate_simultaneous_perturbation_certificate()`: fail-closed simultaneous perturbation
  stability certification using exact deterministic Bonferroni-Gaffke (2005) / Vlassis-Thomas
  (2026) bounded-mean inference on `[0, 1]` scores and regularized paired cluster bootstrap-t
  (with Kish residual ESS guard and exact finite-B order statistics) on unbounded metrics.
"""

from __future__ import annotations

import math
import warnings
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from ..core.models import (
    OperatingEnvelopeSpec,
    PromptStabilityCertificate,
)
from ..core.schema import validate_schema_version
from ._bounded_bounds import (
    cluster_size_skew_ratio,
    estimate_gaffke_ratio_min_n,
    gaffke_ratio_ucb,
)

CERTIFICATION_ALGORITHM_VERSION: str = "promptprism_cert_v3.0.0"


def evaluate_simultaneous_perturbation_certificate(
    *,
    envelope: OperatingEnvelopeSpec,
    reference_scores: Sequence[float],
    perturbation_scores_by_env: Mapping[str, Sequence[float]],
    group_ids: Optional[Sequence[str]] = None,
    maximize: bool = True,
    epsilon_stability: float = 0.02,
    alpha: float = 0.05,
    n_bootstrap: int = 1000,
    seed: int = 20261118,
    observed_model_versions_by_env: Optional[Mapping[str, str]] = None,
    min_paired_groups: int = 20,
    bounded_unit_interval: Optional[bool] = False,
) -> PromptStabilityCertificate:
    """Compute a fail-closed `PromptStabilityCertificate` across registered perturbation environments.

    Args:
        envelope: Pinned operating envelope declaring task, model, version, dataset/parser/prompt
            digests, optimization direction (`maximize`), and expected perturbation environments.
        reference_scores: Clean reference item scores aligned 1:1 with each perturbation array.
        perturbation_scores_by_env: Mapping from registered environment ID to paired item scores.
            Unregistered extra environments fail closed as drift/integrity violations.
        group_ids: Optional cluster/group IDs (same length as `reference_scores`) for paired
            cluster bootstrap resampling.
        maximize: Direction of the metric (`True` for higher-is-better such as accuracy/F1;
            `False` for lower-is-better such as error rate or latency). Must match
            `envelope.maximize`.
        epsilon_stability: Maximum allowable simultaneous oriented adverse drop (> 0, finite).
        alpha: One-sided significance level strictly in `(0, 0.5)`.
        n_bootstrap: Paired cluster bootstrap replicates (>= 100).
        seed: Deterministic RNG seed for bootstrap resampling.
        observed_model_versions_by_env: Optional observed provider versions audited against
            `envelope.model_version`.
        min_paired_groups: Minimum number of independent paired groups/items required to issue
            a certificate (default 20, hard floor >= 5).
        bounded_unit_interval: Optional override indicating whether scores are bounded in `[0, 1]`
            (defaults to fail-closed `False` in v3.0+; pass `True` explicitly for `[0, 1]` metrics,
            or `None` to auto-detect from the observed score range with a warning). Bounded `[0, 1]`
            scores use exact deterministic Bonferroni-Gaffke bounded-mean upper bounds (reducing to
            exact Clopper-Pearson on binary flips); unbounded metrics use regularized studentized
            cluster bootstrap-t with Kish residual ESS fallback and fail closed to
            `INVALID/OUT_OF_ENVELOPE` under zero variance.
    """
    validate_schema_version(envelope.schema_version, 1, "OperatingEnvelopeSpec")

    if bool(maximize) != bool(envelope.maximize):
        raise ValueError(
            f"maximize={maximize!r} does not match envelope.maximize={envelope.maximize!r}. "
            "Pass matching maximize values on OperatingEnvelopeSpec and "
            "evaluate_simultaneous_perturbation_certificate()."
        )
    if not (math.isfinite(float(epsilon_stability)) and float(epsilon_stability) > 0.0):
        raise ValueError("epsilon_stability must be a finite float > 0")
    if not (math.isfinite(float(alpha)) and 0.0 < float(alpha) < 0.5):
        raise ValueError("alpha must be a finite float strictly between 0 and 0.5")
    if (
        isinstance(n_bootstrap, bool)
        or not isinstance(n_bootstrap, int)
        or n_bootstrap < 100
    ):
        raise ValueError("n_bootstrap must be an integer >= 100")
    if (
        isinstance(min_paired_groups, bool)
        or not isinstance(min_paired_groups, int)
        or min_paired_groups < 5
    ):
        raise ValueError("min_paired_groups must be an integer >= 5")

    ref_arr = np.asarray(list(reference_scores), dtype=float)
    n_items = int(ref_arr.size)
    expected_envs = sorted(set(envelope.perturbation_env_ids))

    if group_ids is not None and len(group_ids) != n_items:
        raise ValueError("group_ids length must match reference_scores length")

    missing_cells = 0
    drift_events: List[str] = []

    if n_items == 0 or not np.all(np.isfinite(ref_arr)):
        missing_cells += 1
        drift_events.append("invalid_or_empty_reference_scores")

    if not expected_envs:
        drift_events.append("no_registered_perturbation_environments")

    expected_env_set = set(expected_envs)
    for raw_env in sorted(perturbation_scores_by_env.keys()):
        if str(raw_env) not in expected_env_set:
            drift_events.append(f"unregistered_perturbation_env:{raw_env}")

    aligned_pert: Dict[str, np.ndarray] = {}
    for env_id in expected_envs:
        if env_id not in perturbation_scores_by_env:
            missing_cells += 1
            continue
        p_arr = np.asarray(list(perturbation_scores_by_env[env_id]), dtype=float)
        if p_arr.size != n_items or not np.all(np.isfinite(p_arr)):
            missing_cells += 1
            drift_events.append(f"unpaired_or_invalid_scores:{env_id}")
            continue
        aligned_pert[env_id] = p_arr

    if observed_model_versions_by_env is not None:
        for env_id, obs_ver in sorted(observed_model_versions_by_env.items()):
            if str(obs_ver) != envelope.model_version:
                drift_events.append(
                    f"model_version_drift:{env_id}:expected={envelope.model_version},observed={obs_ver}"
                )

    g_lists: List[np.ndarray] = []
    if n_items > 0:
        if group_ids is None:
            g_lists = [np.array([i], dtype=int) for i in range(n_items)]
        else:
            if any(
                g is None or (isinstance(g, float) and not math.isfinite(g))
                for g in group_ids
            ):
                raise ValueError("group_ids cannot contain None or non-finite values")
            buckets: Dict[str, List[int]] = {}
            for idx, g in enumerate(group_ids):
                buckets.setdefault(str(g), []).append(idx)
            g_lists = [np.array(buckets[k], dtype=int) for k in sorted(buckets)]
        n_g = len(g_lists)
        if n_g < min_paired_groups:
            drift_events.append(
                f"insufficient_paired_groups:n_groups={n_g}<min_paired_groups={min_paired_groups}"
            )
    else:
        n_g = 0

    if missing_cells > 0 or drift_events:
        reason_text = (
            "; ".join(drift_events)
            if drift_events
            else f"{missing_cells} missing environment(s)"
        )
        return PromptStabilityCertificate(
            experimental=False,
            envelope=envelope,
            status="INVALID/OUT_OF_ENVELOPE",
            alpha=float(alpha),
            n_items=n_items,
            reference_mean=(
                float(np.mean(ref_arr))
                if n_items > 0 and np.all(np.isfinite(ref_arr))
                else None
            ),
            d_stability_estimate=None,
            d_stability_upper_95_sim=None,
            epsilon_stability=float(epsilon_stability),
            missing_cells_count=missing_cells,
            drift_events=drift_events,
            diagnostic_note=f"INVALID/OUT_OF_ENVELOPE: failed closed ({reason_text}).",
        )

    sign = 1.0 if maximize else -1.0
    ref_mean = float(np.mean(ref_arr))
    n_envs = len(expected_envs)

    # Oriented adverse drop matrix: positive values indicate degradation under perturbation.
    drop_mat = np.column_stack(
        [sign * (ref_arr - aligned_pert[e]) for e in expected_envs]
    )
    d_vec = np.mean(drop_mat, axis=0)
    drops = {e: float(d_vec[i]) for i, e in enumerate(expected_envs)}
    d_est = float(np.max(d_vec))

    # Exact cluster-robust analytical SE for ratio mean sum(S_g) / sum(m_g)
    cluster_sizes = np.array([len(idxs) for idxs in g_lists], dtype=float)
    cluster_sums = np.vstack([np.sum(drop_mat[idxs, :], axis=0) for idxs in g_lists])
    residuals = cluster_sums - cluster_sizes[:, None] * d_vec[None, :]
    se_obs = np.sqrt(
        (float(n_g) / float(n_g - 1))
        * np.sum(residuals**2, axis=0)
        / (float(n_items) ** 2)
    )

    bounded_unit_interval_inferred = False
    if bounded_unit_interval is None:
        is_bounded_unit = bool(
            np.all((ref_arr >= -1e-12) & (ref_arr <= 1.0 + 1e-12))
            and all(
                np.all((aligned_pert[e] >= -1e-12) & (aligned_pert[e] <= 1.0 + 1e-12))
                for e in expected_envs
            )
        )
        if is_bounded_unit:
            bounded_unit_interval_inferred = True
            warnings.warn(
                "Auto-inferred bounded_unit_interval=True from observed score range [0, 1]; "
                "pass bounded_unit_interval=True/False explicitly to avoid misclassifying "
                "unbounded metrics whose sample happens to lie in [0, 1].",
                UserWarning,
                stacklevel=2,
            )
    else:
        is_bounded_unit = bool(bounded_unit_interval)

    per_env_drops = {e: float(drops[e]) for e in expected_envs}
    per_env_se = {e: float(se_obs[i]) for i, e in enumerate(expected_envs)}
    worst_env_id = max(expected_envs, key=lambda e: drops[e])
    repeat_envs = [e for e in expected_envs if "repeat" in e.lower()]
    repeat_noise_se: Optional[float] = (
        float(max(per_env_se[e] for e in repeat_envs)) if repeat_envs else None
    )

    zero_var_mask = se_obs <= 1e-12
    if (
        not is_bounded_unit
        and np.any(zero_var_mask)
        and d_est < float(epsilon_stability)
    ):
        zero_envs = [expected_envs[i] for i in range(n_envs) if zero_var_mask[i]]
        z_events = [f"zero_variance_unbounded_metric:{e}" for e in zero_envs]
        return PromptStabilityCertificate(
            experimental=False,
            envelope=envelope,
            status="INVALID/OUT_OF_ENVELOPE",
            alpha=float(alpha),
            n_items=n_items,
            reference_mean=ref_mean,
            d_stability_estimate=d_est,
            d_stability_upper_95_sim=None,
            epsilon_stability=float(epsilon_stability),
            missing_cells_count=0,
            drift_events=z_events,
            worst_env_id=worst_env_id,
            per_env_drops=per_env_drops,
            per_env_se=per_env_se,
            repeat_noise_se=repeat_noise_se,
            recommended_min_n=None,
            diagnostic_note=(
                "INVALID/OUT_OF_ENVELOPE: zero paired variance on unbounded metric "
                f"for environment(s) {', '.join(zero_envs)}; cannot certify stability "
                "without finite-sample scale bounds."
            ),
        )

    per_env_upper = np.empty(n_envs, dtype=float)
    q_alpha: float = 0.0
    extra_notes: List[str] = []
    if bounded_unit_interval_inferred:
        extra_notes.append(
            "Note: bounded_unit_interval=True was auto-inferred from observed scores "
            "in [0, 1]; pass bounded_unit_interval=True/False explicitly."
        )

    if is_bounded_unit:
        # Exact deterministic Bonferroni-Gaffke simultaneous upper confidence bounds
        skew_ratio = cluster_size_skew_ratio(cluster_sizes)
        if skew_ratio > 2.0:
            warnings.warn(
                f"Skewed cluster sizes detected in bounded stability certificate "
                f"(m_max/m_bar={skew_ratio:.2f} > 2.0): the known-m_max Gaffke "
                "ratio-mean assumption can make simultaneous upper bounds "
                "conservatively wide.",
                UserWarning,
                stacklevel=2,
            )
            extra_notes.append(
                f"Warning: skewed cluster sizes (m_max/m_bar={skew_ratio:.2f} > 2.0) "
                "inflate bounded ratio-mean upper bounds."
            )

        # If boundedness was auto-detected within 1e-12 tolerance, clamp FP jitter to [-1, 1]
        if bounded_unit_interval is None:
            bounded_sums = np.clip(
                cluster_sums, -cluster_sizes[:, None], cluster_sizes[:, None]
            )
        else:
            bounded_sums = cluster_sums

        alpha_bonf = float(alpha) / float(n_envs)
        for i in range(n_envs):
            per_env_upper[i] = gaffke_ratio_ucb(
                bounded_sums[:, i],
                cluster_sizes,
                alpha=alpha_bonf,
                upper=1.0,
                lower=-1.0,
                seed=seed,
                warn_skewed_clusters=False,
            )
    else:
        for i in range(n_envs):
            if zero_var_mask[i]:
                per_env_upper[i] = float(d_vec[i])

        # Unbounded paired cluster bootstrap across active (non-zero-SE) environments
        active_indices = np.where(~zero_var_mask)[0]
        if active_indices.size > 0:
            rng = np.random.default_rng(seed)
            act_sums = cluster_sums[:, active_indices]  # (n_g, n_act)
            act_d = d_vec[active_indices]  # (n_act,)
            act_se_obs = se_obs[active_indices]  # (n_act,)
            act_resid = residuals[:, active_indices]  # (n_g, n_act)
            n_act = int(active_indices.size)

            # Kish residual ESS per active environment
            r2_sum = np.sum(act_resid**2, axis=0)
            r4_sum = np.sum(act_resid**4, axis=0)
            ess_per_env = np.where(
                r4_sum > 0.0, (r2_sum**2) / np.maximum(r4_sum, 1e-300), 0.0
            )
            min_ess = float(np.min(ess_per_env))
            use_nonstudentized = min_ess < 15.0
            if use_nonstudentized:
                warnings.warn(
                    f"Sparse unbounded residuals detected (min Kish ESS={min_ess:.2f} < 15): "
                    "falling back to non-studentized cluster percentile max-bootstrap.",
                    UserWarning,
                    stacklevel=2,
                )
                extra_notes.append(
                    f"Warning: sparse unbounded residuals (min Kish ESS={min_ess:.2f} < 15); "
                    "used non-studentized cluster percentile max-bootstrap."
                )

            t_max = np.empty(n_bootstrap, dtype=float)
            chunk_size = max(1, min(n_bootstrap, 2_000_000 // max(1, n_g * n_act)))
            scale_factor = float(n_g) / float(n_g - 1)

            for start in range(0, n_bootstrap, chunk_size):
                end = min(n_bootstrap, start + chunk_size)
                b_len = end - start
                picks = rng.integers(0, n_g, size=(b_len, n_g))
                b_sizes = cluster_sizes[picks]
                b_total_n = np.sum(b_sizes, axis=1, keepdims=True)
                b_sums = act_sums[picks]
                b_means = np.sum(b_sums, axis=1) / b_total_n

                if use_nonstudentized:
                    t_mat = (b_means - act_d[None, :]) / act_se_obs[None, :]
                else:
                    b_resid = b_sums - b_sizes[:, :, None] * b_means[:, None, :]
                    b_var = scale_factor * np.sum(b_resid**2, axis=1) / (b_total_n**2)
                    b_se = np.sqrt(np.maximum(b_var, 0.0))
                    is_zero_b = b_se <= 1e-12
                    num = act_d[None, :] - b_means
                    b_se_safe = np.maximum(b_se, 0.25 * act_se_obs[None, :])
                    t_mat = np.where(
                        is_zero_b & (np.abs(num) <= 1e-12),
                        0.0,
                        num / b_se_safe,
                    )
                t_max[start:end] = np.max(t_mat, axis=1)

            # Allocate simultaneous error budget across active envs with exact finite-B order statistic
            alpha_active = float(alpha) * (float(n_act) / float(n_envs))
            t_sorted = np.sort(t_max)
            q_idx = min(
                n_bootstrap - 1,
                max(0, math.ceil((n_bootstrap + 1) * (1.0 - alpha_active)) - 1),
            )
            q_alpha = max(0.0, float(t_sorted[q_idx]))
            for global_i in active_indices:
                per_env_upper[global_i] = float(
                    d_vec[global_i] + q_alpha * se_obs[global_i]
                )

    u95_sim = float(np.max(per_env_upper))
    passes = bool(math.isfinite(u95_sim) and u95_sim < float(epsilon_stability) - 1e-12)
    recommended_min_n: Optional[int] = None
    drop_str = f"{d_est * 100.0:.2f} pp" if is_bounded_unit else f"{d_est:.4f}"
    eps_str = (
        f"{epsilon_stability * 100.0:.2f} pp"
        if is_bounded_unit
        else f"{epsilon_stability:.4f}"
    )

    if not passes:
        if d_est >= float(epsilon_stability):
            diagnostic_note = (
                f"Genuine perturbation drop: worst environment {worst_env_id!r} dropped "
                f"{drop_str} (>= epsilon {eps_str})."
            )
        else:
            binding_idx = int(np.argmax(per_env_upper))
            binding_env = expected_envs[binding_idx]
            binding_se = float(se_obs[binding_idx])
            d_bind = float(d_vec[binding_idx])
            headroom = max(1e-4, float(epsilon_stability) - max(0.0, d_bind))
            if is_bounded_unit:
                recommended_min_n = estimate_gaffke_ratio_min_n(
                    bounded_sums[:, binding_idx],
                    cluster_sizes,
                    epsilon=float(epsilon_stability),
                    alpha=float(alpha) / float(n_envs),
                    upper=1.0,
                    max_n=50_000,
                    seed=seed,
                )
            elif binding_se > 1e-9 and q_alpha > 0.0:
                est_n = int(np.ceil(n_items * ((q_alpha * binding_se) / headroom) ** 2))
                recommended_min_n = min(max(n_items + 1, est_n), 50_000)
            rep_note = (
                f" Repeat-pass noise SE={repeat_noise_se:.4f}."
                if repeat_noise_se is not None
                else ""
            )
            n_note = (
                f" Collect ~N>={recommended_min_n} paired items (currently N={n_items}) to narrow the bound."
                if recommended_min_n is not None
                else ""
            )
            diagnostic_note = (
                f"Precision-limited FAIL: worst point drop is only {drop_str} "
                f"(< epsilon {eps_str}), but simultaneous upper bound "
                f"U95_sim={u95_sim:.4f} on {binding_env!r} exceeded epsilon.{rep_note}{n_note}"
            )
    else:
        rep_suffix = (
            f" (repeat-pass noise SE={repeat_noise_se:.4f})"
            if repeat_noise_se is not None
            else ""
        )
        diagnostic_note = (
            f"Certified PASS: max drop {drop_str}, U95_sim={u95_sim:.4f} < "
            f"{epsilon_stability:.4f} across {n_envs} perturbation env(s) "
            f"on N={n_items} paired items{rep_suffix}."
        )
    if extra_notes:
        diagnostic_note = diagnostic_note + " " + " ".join(extra_notes)

    return PromptStabilityCertificate(
        experimental=False,
        envelope=envelope,
        status="PASS" if passes else "FAIL",
        alpha=float(alpha),
        n_items=n_items,
        reference_mean=ref_mean,
        d_stability_estimate=d_est,
        d_stability_upper_95_sim=u95_sim,
        epsilon_stability=float(epsilon_stability),
        missing_cells_count=0,
        drift_events=[],
        worst_env_id=worst_env_id,
        per_env_drops=per_env_drops,
        per_env_se=per_env_se,
        repeat_noise_se=repeat_noise_se,
        recommended_min_n=recommended_min_n,
        diagnostic_note=diagnostic_note,
    )
