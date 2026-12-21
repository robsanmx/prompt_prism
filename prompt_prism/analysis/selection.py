"""
Bounded Operating-Envelope Stability Certification and Deprecated Experimental Two-Stage Selection.

Provides:
- `evaluate_simultaneous_perturbation_certificate()`: fail-closed simultaneous perturbation
  stability certification using exact deterministic Bonferroni-Gaffke (2005) / Vlassis-Thomas
  (2026) bounded-mean inference on `[0, 1]` scores and regularized paired cluster bootstrap-t
  (with Kish residual ESS guard and exact finite-B order statistics) on unbounded metrics.
- `build_selection_report_from_recommendation()` and `ExperimentalTwoStageSelector`
  (deprecated; scheduled for removal in v3.0.0).
"""

from __future__ import annotations

import math
import warnings
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.models import (
    OperatingEnvelopeSpec,
    PromptEvidenceState,
    PromptSelectionReport,
    PromptStabilityCertificate,
)
from ..core.schema import validate_schema_version
from ._bounded_bounds import (
    cluster_size_skew_ratio,
    estimate_gaffke_ratio_min_n,
    gaffke_ratio_ucb,
)
from .optimizer import OptimalPromptRecommendation

PROMOTED_TO_DEFAULT_PUBLIC_API: bool = False
REAL_V4_REGISTERED_VERDICT: str = "FAIL_BOTH"
CERTIFICATION_ALGORITHM_VERSION: str = "promptprism_cert_v2.2.1"
EXPERIMENTAL_TWO_STAGE_ALGORITHM_VERSION: str = (
    "promptprism_experimental_two_stage_v4.0.0"
)


def build_selection_report_from_recommendation(
    recommendation: OptimalPromptRecommendation,
    *,
    confirmation_scores: Optional[Sequence[float]] = None,
    confirmation_envelope: Optional[OperatingEnvelopeSpec] = None,
    stability_certificate: Optional[PromptStabilityCertificate] = None,
    request_envelope: Optional[OperatingEnvelopeSpec] = None,
) -> PromptSelectionReport:
    """Build an explicit `PromptSelectionReport` from an existing `OptimalPromptRecommendation`.

    Deprecated in v2.1.0 and scheduled for removal in v3.0.0; prefer
    `run_calibrated_attribution_audit()` and
    `evaluate_simultaneous_perturbation_certificate()` directly.

    Existing `additive`, `screen_best`, and `interaction_2fi` recommendations default strictly
    to `evidence_state="predicted"` (`can_display_passing_stability_badge=False`) and are never
    relabeled as confirmation-validated or stability-certified without untouched evidence and a
    matching operating envelope.
    """
    warnings.warn(
        "build_selection_report_from_recommendation() is deprecated and scheduled for "
        "removal in v3.0.0; use run_calibrated_attribution_audit() and "
        "evaluate_simultaneous_perturbation_certificate() directly.",
        DeprecationWarning,
        stacklevel=2,
    )
    conf_mean: Optional[float] = None
    has_conf = False
    notes: List[str] = []

    if confirmation_scores is not None:
        arr = np.asarray(list(confirmation_scores), dtype=float)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError(
                "confirmation_scores must be a non-empty sequence of finite floats"
            )
        conf_mean = float(np.mean(arr))
        if confirmation_envelope is not None:
            has_conf = True
        else:
            notes.append(
                "Confirmation scores provided without OperatingEnvelopeSpec; retaining 'predicted' tier."
            )

    if stability_certificate is not None:
        eff_req_env = request_envelope or confirmation_envelope
        val_res = stability_certificate.validate_request(
            eff_req_env, has_confirmation_validation=has_conf, strict=False
        )
        if val_res.mismatch_reasons:
            notes.append(
                "Envelope validation diagnostics: "
                + ", ".join(val_res.mismatch_reasons)
            )
        return PromptSelectionReport(
            strategy=recommendation.strategy,
            evidence_state=val_res.evidence_state,
            experimental=stability_certificate.experimental,
            selected_factor_levels=dict(recommendation.optimal_factor_levels),
            predicted_or_screen_score=float(recommendation.predicted_optimal_score),
            confirmation_score=conf_mean,
            can_display_passing_stability_badge=val_res.can_display_passing_stability_badge,
            stability_badge_label=val_res.badge_label,
            envelope=eff_req_env or stability_certificate.envelope,
            certificate=stability_certificate,
            notes=notes,
        )

    if has_conf:
        return PromptSelectionReport(
            strategy=recommendation.strategy,
            evidence_state=PromptEvidenceState.CONFIRMATION_VALIDATED,
            experimental=False,
            selected_factor_levels=dict(recommendation.optimal_factor_levels),
            predicted_or_screen_score=float(recommendation.predicted_optimal_score),
            confirmation_score=conf_mean,
            can_display_passing_stability_badge=False,
            stability_badge_label="CONFIRMATION-VALIDATED ONLY (NO PERTURBATION CERTIFICATE)",
            envelope=confirmation_envelope,
            certificate=None,
            notes=notes,
        )

    notes.append(
        "Single-stage screen/model output only; evaluate on untouched confirmation items before deployment."
    )
    return PromptSelectionReport(
        strategy=recommendation.strategy,
        evidence_state=PromptEvidenceState.PREDICTED,
        experimental=False,
        selected_factor_levels=dict(recommendation.optimal_factor_levels),
        predicted_or_screen_score=float(recommendation.predicted_optimal_score),
        confirmation_score=conf_mean,
        can_display_passing_stability_badge=False,
        stability_badge_label="UNVERIFIED (SINGLE-STAGE PREDICTED ONLY)",
        envelope=confirmation_envelope,
        certificate=None,
        notes=notes,
    )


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
    bounded_unit_interval: Optional[bool] = None,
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
            (auto-detected from the observed score range when `None`). Bounded `[0, 1]` scores use
            exact deterministic Bonferroni-Gaffke bounded-mean upper bounds (reducing to exact
            Clopper-Pearson on binary flips); unbounded metrics use regularized studentized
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


class ExperimentalTwoStageSelector:
    """Deprecated experimental opt-in two-stage prompt selector (screen -> multi-env validation).

    Deprecated in v2.1.0 and scheduled for removal in v3.0.0. Requires explicit
    `experimental_opt_in=True`; validate selected prompts on untouched confirmation items
    and certify perturbation stability via `evaluate_simultaneous_perturbation_certificate()`.
    """

    def __init__(
        self,
        *,
        experimental_opt_in: bool = False,
        max_candidates: int = 4,
        alpha_validation: float = 0.05,
        n_bootstrap: int = 200,
        seed: int = 20261118,
    ) -> None:
        warnings.warn(
            "ExperimentalTwoStageSelector is deprecated and scheduled for removal in v3.0.0; "
            "use run_calibrated_attribution_audit() and "
            "evaluate_simultaneous_perturbation_certificate() directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        if not experimental_opt_in:
            raise ValueError(
                "ExperimentalTwoStageSelector requires `experimental_opt_in=True`. "
                "Experimental opt-in selector; validate on untouched confirmation items before deployment."
            )
        if not (1 <= max_candidates <= 8):
            raise ValueError("max_candidates must be in 1..8")
        if not (
            math.isfinite(float(alpha_validation))
            and 0.0 < float(alpha_validation) < 0.5
        ):
            raise ValueError(
                "alpha_validation must be a finite float strictly between 0 and 0.5"
            )
        if n_bootstrap < 50:
            raise ValueError("n_bootstrap must be >= 50")
        self.max_candidates = max_candidates
        self.alpha_validation = float(alpha_validation)
        self.n_bootstrap = n_bootstrap
        self.seed = seed

    def generate_candidates_from_screen(
        self,
        *,
        factor_ids: Sequence[str],
        run_factor_levels: Mapping[int, Mapping[str, int]],
        screen_scores_by_run: Mapping[int, Sequence[float]],
        maximize: bool = True,
    ) -> List[Tuple[int, Dict[str, int], str, float]]:
        """Generate up to `max_candidates` unique `(run_id, factor_levels, source_rule, screen_score)` tuples."""
        f_ids = list(factor_ids)
        k = len(f_ids)
        sign = 1.0 if maximize else -1.0

        run_means: Dict[int, float] = {}
        for rid, scores in sorted(screen_scores_by_run.items()):
            arr = np.asarray(list(scores), dtype=float)
            if arr.size == 0 or not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"screen_scores_by_run[{rid}] must be a non-empty sequence of finite floats"
                )
            run_means[int(rid)] = float(np.mean(arr))
        if not run_means:
            raise ValueError("screen_scores_by_run cannot be empty")

        # Build full binary grid if all levels are in {0, 1} and k <= 10
        observed_by_tuple = {
            tuple(int(run_factor_levels[rid][f]) for f in f_ids): int(rid)
            for rid in sorted(run_means)
        }
        best_obs_rid = max(sorted(run_means), key=lambda r: (sign * run_means[r], -r))

        # Fit main-effect linear model over {-1, +1}^k
        rids_sorted = sorted(run_means)
        x_pm = np.array(
            [
                [2.0 * float(run_factor_levels[r][f]) - 1.0 for f in f_ids]
                for r in rids_sorted
            ],
            dtype=float,
        )
        y_vec = np.array([sign * run_means[r] for r in rids_sorted], dtype=float)
        d_mat = np.column_stack([np.ones(len(rids_sorted)), x_pm])
        beta = np.linalg.pinv(d_mat) @ y_vec
        contrasts = 2.0 * beta[1:]  # main-effect contrasts

        # Candidate 1: main-effect sign composition (0 contrast -> 0)
        sign_tuple = tuple(1 if c > 1e-12 else 0 for c in contrasts)
        # Candidate 3: conservative thresholded recipe (retain only contrasts exceeding half median |contrast|)
        thresh = 0.5 * float(np.median(np.abs(contrasts))) if k > 0 else 0.0
        cons_tuple = tuple(1 if c > max(1e-12, thresh) else 0 for c in contrasts)
        # Candidate 4: flip weakest active factor from sign_tuple
        if k > 0:
            weak_idx = int(np.argmin(np.abs(contrasts)))
            flip_list = list(sign_tuple)
            flip_list[weak_idx] = 1 - flip_list[weak_idx]
            flip_tuple = tuple(flip_list)
        else:
            flip_tuple = sign_tuple

        def _tuple_to_rid_and_levels(
            tpl: Tuple[int, ...],
        ) -> Tuple[int, Dict[str, int], float]:
            lvls = {f: int(tpl[i]) for i, f in enumerate(f_ids)}
            if tpl in observed_by_tuple:
                rid = observed_by_tuple[tpl]
                sc = run_means[rid]
            else:
                # Deterministic synthetic cube index >= 1000 when unobserved in screen
                bit_id = sum(int(tpl[i]) << (k - 1 - i) for i in range(k))
                rid = 1000 + bit_id
                pred = float(
                    beta[0] + np.dot(2.0 * np.array(tpl, dtype=float) - 1.0, beta[1:])
                )
                sc = sign * pred
            return rid, lvls, sc

        raw_proposals = [
            (*_tuple_to_rid_and_levels(sign_tuple), "main_effect_sign"),
            (
                best_obs_rid,
                {f: int(run_factor_levels[best_obs_rid][f]) for f in f_ids},
                run_means[best_obs_rid],
                "screen_best",
            ),
            (*_tuple_to_rid_and_levels(cons_tuple), "conservative_threshold"),
            (*_tuple_to_rid_and_levels(flip_tuple), "weakest_factor_flip"),
        ]

        chosen: List[Tuple[int, Dict[str, int], str, float]] = []
        seen_tuples = set()
        for rid, lvls, sc, rule in raw_proposals:
            tpl = tuple(lvls[f] for f in f_ids)
            if tpl not in seen_tuples and len(chosen) < self.max_candidates:
                seen_tuples.add(tpl)
                chosen.append((rid, lvls, rule, sc))

        # Pad with remaining observed screen runs in descending score order if needed
        for rid in sorted(rids_sorted, key=lambda r: (-sign * run_means[r], r)):
            if len(chosen) >= self.max_candidates:
                break
            lvls = {f: int(run_factor_levels[rid][f]) for f in f_ids}
            tpl = tuple(lvls[f] for f in f_ids)
            if tpl not in seen_tuples:
                seen_tuples.add(tpl)
                chosen.append((rid, lvls, "screen_runner_up", run_means[rid]))

        return chosen

    def select_on_validation(
        self,
        *,
        candidates: Sequence[Tuple[int, Dict[str, int], str, float]],
        validation_scores_by_env: Mapping[str, Mapping[int, Sequence[float]]],
        group_ids: Optional[Sequence[str]] = None,
        maximize: bool = True,
        confirmation_scores: Optional[Sequence[float]] = None,
        confirmation_envelope: Optional[OperatingEnvelopeSpec] = None,
        stability_certificate: Optional[PromptStabilityCertificate] = None,
        request_envelope: Optional[OperatingEnvelopeSpec] = None,
    ) -> PromptSelectionReport:
        """Select the candidate maximizing simultaneous validation LCB across validation environments."""
        if not candidates:
            raise ValueError("candidates cannot be empty")
        if not validation_scores_by_env:
            raise ValueError("validation_scores_by_env cannot be empty")

        sign = 1.0 if maximize else -1.0
        env_ids = sorted(validation_scores_by_env.keys())
        first_rid = candidates[0][0]
        if first_rid not in validation_scores_by_env[env_ids[0]]:
            raise ValueError(
                f"Candidate run_id {first_rid} missing from validation environment {env_ids[0]!r}"
            )
        n_items = len(validation_scores_by_env[env_ids[0]][first_rid])
        if n_items == 0:
            raise ValueError("Validation score sequences cannot be empty")

        for e in env_ids:
            for rid, _, _, _ in candidates:
                if rid not in validation_scores_by_env[e]:
                    raise ValueError(
                        f"Candidate run_id {rid} missing from validation environment {e!r}"
                    )
                if len(validation_scores_by_env[e][rid]) != n_items:
                    raise ValueError(
                        f"Validation score length mismatch for env={e!r}, run_id={rid}: "
                        f"expected {n_items}, got {len(validation_scores_by_env[e][rid])}"
                    )

        if group_ids is None:
            g_lists = [np.array([i], dtype=int) for i in range(n_items)]
        else:
            if len(group_ids) != n_items:
                raise ValueError(
                    f"group_ids length ({len(group_ids)}) must match validation score length ({n_items})"
                )
            if any(
                g is None or (isinstance(g, float) and not math.isfinite(g))
                for g in group_ids
            ):
                raise ValueError("group_ids cannot contain None or non-finite values")
            buckets: Dict[str, List[int]] = {}
            for idx, g in enumerate(group_ids):
                buckets.setdefault(str(g), []).append(idx)
            g_lists = [np.array(buckets[k], dtype=int) for k in sorted(buckets)]

        conf_mean: Optional[float] = None
        has_conf = False
        if confirmation_scores is not None:
            conf_arr = np.asarray(list(confirmation_scores), dtype=float)
            if conf_arr.size == 0 or not np.all(np.isfinite(conf_arr)):
                raise ValueError(
                    "confirmation_scores must be a non-empty sequence of finite floats"
                )
            conf_mean = float(np.mean(conf_arr))
            has_conf = confirmation_envelope is not None

        rng = np.random.default_rng(self.seed)
        n_g = len(g_lists)
        boot_picks = [
            np.concatenate([g_lists[i] for i in rng.integers(0, n_g, size=n_g)])
            for _ in range(self.n_bootstrap)
        ]

        best_tuple: Optional[Tuple[float, float, int, Dict[str, int], str]] = None
        skipped_non_finite: List[int] = []
        for rid, lvls, rule, _scr in candidates:
            env_arrs = {
                e: sign
                * np.asarray(list(validation_scores_by_env[e][rid]), dtype=float)
                for e in env_ids
            }
            if not all(np.all(np.isfinite(arr)) for arr in env_arrs.values()):
                skipped_non_finite.append(int(rid))
                continue

            env_means = np.array(
                [float(np.mean(env_arrs[e])) for e in env_ids], dtype=float
            )
            worst_mean = float(np.min(env_means))

            boot_mat = np.zeros((self.n_bootstrap, len(env_ids)), dtype=float)
            for b, picks in enumerate(boot_picks):
                for e_i, e in enumerate(env_ids):
                    boot_mat[b, e_i] = float(np.mean(env_arrs[e][picks]))
            se_vec = np.std(boot_mat, axis=0, ddof=1)
            if np.all(se_vec < 1e-12):
                lcb = worst_mean
            else:
                se_safe = np.maximum(se_vec, 1e-12)
                t_min = np.min(
                    (boot_mat - env_means[None, :]) / se_safe[None, :], axis=1
                )
                q_low = float(np.percentile(t_min, 100.0 * self.alpha_validation))
                lcb = float(np.min(env_means + q_low * se_vec))

            if not (math.isfinite(lcb) and math.isfinite(worst_mean)):
                skipped_non_finite.append(int(rid))
                continue

            cand_key = (lcb, worst_mean, -int(rid), lvls, rule)
            if best_tuple is None or cand_key[:3] > best_tuple[:3]:
                best_tuple = (lcb, worst_mean, -int(rid), lvls, rule)

        if best_tuple is None:
            raise ValueError(
                "All candidates have non-finite validation scores; cannot select a winner."
            )

        win_lcb, win_worst, neg_rid, win_lvls, win_rule = best_tuple
        win_rid = -neg_rid
        reported_val_score = sign * win_worst

        notes = [
            f"Experimental opt-in two-stage selection (winner rule={win_rule}, validation LCB={sign * win_lcb:.4f}).",
            "Experimental opt-in selector; validate on untouched confirmation items before deployment.",
        ]
        if skipped_non_finite:
            notes.append(
                f"Skipped candidate run_id(s) with non-finite validation scores: {skipped_non_finite}."
            )

        if stability_certificate is not None:
            eff_env = request_envelope or confirmation_envelope
            cert_for_report = (
                stability_certificate
                if stability_certificate.experimental
                else stability_certificate.model_copy(update={"experimental": True})
            )
            val_res = cert_for_report.validate_request(
                eff_env, has_confirmation_validation=has_conf, strict=False
            )
            if val_res.mismatch_reasons:
                notes.append(
                    "Envelope validation diagnostics: "
                    + ", ".join(val_res.mismatch_reasons)
                )
            return PromptSelectionReport(
                strategy="experimental_two_stage",
                evidence_state=val_res.evidence_state,
                experimental=True,
                selected_factor_levels=dict(win_lvls),
                selected_run_id=win_rid,
                predicted_or_screen_score=reported_val_score,
                confirmation_score=conf_mean,
                can_display_passing_stability_badge=val_res.can_display_passing_stability_badge,
                stability_badge_label=val_res.badge_label,
                envelope=eff_env or cert_for_report.envelope,
                certificate=cert_for_report,
                notes=notes,
            )

        if has_conf:
            return PromptSelectionReport(
                strategy="experimental_two_stage",
                evidence_state=PromptEvidenceState.CONFIRMATION_VALIDATED,
                experimental=True,
                selected_factor_levels=dict(win_lvls),
                selected_run_id=win_rid,
                predicted_or_screen_score=reported_val_score,
                confirmation_score=conf_mean,
                can_display_passing_stability_badge=False,
                stability_badge_label="CONFIRMATION-VALIDATED ONLY (NO PERTURBATION CERTIFICATE)",
                envelope=confirmation_envelope,
                certificate=None,
                notes=notes,
            )

        return PromptSelectionReport(
            strategy="experimental_two_stage",
            evidence_state=PromptEvidenceState.PREDICTED,
            experimental=True,
            selected_factor_levels=dict(win_lvls),
            selected_run_id=win_rid,
            predicted_or_screen_score=reported_val_score,
            confirmation_score=conf_mean,
            can_display_passing_stability_badge=False,
            stability_badge_label="UNVERIFIED (NO CONFIRMATION OR STABILITY CERTIFICATE)",
            envelope=confirmation_envelope,
            certificate=None,
            notes=notes,
        )
