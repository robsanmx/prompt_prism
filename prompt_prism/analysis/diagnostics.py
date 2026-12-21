"""
PromptPrism Calibrated Attribution, Item-Sampling Noise-Floor, and Token-Pruning Diagnostics.

Thin public facade over ``contrasts``, ``equivalence``, ``coverage_gate``, and ``_stability``:
- Contrast-specific item-clustered t-tests (`df = N - 1`, exact zero-variance Rademacher guard)
  plus optional Rademacher sign-flip randomization checks and noise-floor RMS decomposition.
- Paired Two-One-Sided-Tests (TOST) and targeted non-inferiority using exact deterministic
  Gaffke (2005) / Vlassis-Thomas (2026) bounded-mean inference on `[0, 1]` scores and
  fail-closed Student/Welch `t`-tests on unbounded metrics.
- Coverage-gated unified 7-verdict decision matrix and cumulative multi-clause pruning budget.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Collection, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from ..core.schema import CoverageSpec, validate_schema_version
from ..core.verdicts import PRUNING_VERDICTS as _PRUNING_VERDICTS
from ..core.verdicts import PruningVerdict as PruningVerdict
from ..core.verdicts import normalize_verdict as normalize_verdict
from ..design.aliasing import AliasStructure
from ._stability import (
    build_perturbation_drop_frame,
    compute_stability_drop_stats,
    split_reference_environment,
)
from .contrasts import _benjamini_hochberg as _benjamini_hochberg
from .contrasts import _exact_unanimous_sign_flip_p as _exact_unanimous_sign_flip_p
from .contrasts import _exact_unpaired_separation_p as _exact_unpaired_separation_p
from .contrasts import _welch_satterthwaite_df as _welch_satterthwaite_df
from .contrasts import (
    adjust_optional_bh,
    check_design_orthogonality_and_aliasing,
    check_small_n_and_flip_warnings,
    compute_noise_floor,
    extract_primary_contrasts,
    prepare_attribution_dataframe,
)
from .coverage_gate import VALID_COVERAGE_SOURCES as VALID_COVERAGE_SOURCES
from .coverage_gate import _compute_targeted_stats as _compute_targeted_stats
from .coverage_gate import (
    _extract_coverage_from_column as _extract_coverage_from_column,
)
from .coverage_gate import _normalize_id_collection as _normalize_id_collection
from .coverage_gate import _parse_targets_factors_cell as _parse_targets_factors_cell
from .coverage_gate import (
    apply_baseline_and_ft_overlap_guard,
    decide_factor_verdict,
    evaluate_targeted_coverage_batch,
    resolve_coverage_map,
    unpack_coverage_spec,
)
from .equivalence import (
    PruningFactorSummary,
)
from .equivalence import _zero_var_ni_p as _zero_var_ni_p
from .equivalence import _zero_var_tost_p as _zero_var_tost_p
from .equivalence import (
    check_gaffke_feasibility_warnings,
    compute_primary_tost_p_values,
    resolve_bounded_unit_interval,
    resolve_tost_mode,
    select_pruning_factors_with_budget,
    validate_equivalence_parameters,
)

PRUNING_VERDICTS: frozenset[str] = _PRUNING_VERDICTS

_COMPAT_REEXPORTS: tuple[object, ...] = (
    PruningVerdict,
    VALID_COVERAGE_SOURCES,
    _exact_unanimous_sign_flip_p,
    _exact_unpaired_separation_p,
    _welch_satterthwaite_df,
    _zero_var_tost_p,
    _zero_var_ni_p,
    _normalize_id_collection,
    _parse_targets_factors_cell,
    _extract_coverage_from_column,
    _compute_targeted_stats,
)


class CalibratedFactorDiagnostic(BaseModel):
    """Per-factor calibrated item-clustered attribution and TOST token-pruning diagnostic."""

    factor_id: str
    factor_name: str | None = None
    mean_level_0: float
    mean_level_1: float
    effect_delta: float
    oriented_effect: float
    se_item_clustered: float
    t_statistic: float | None = None
    p_value_clustered: float
    q_value_bh: float
    p_value_sign_flip: float | None = None
    q_value_bh_sign_flip: float | None = None
    ci95_low: float
    ci95_high: float
    tost_p_value: float
    pruning_verdict: str  # KEEP | KEEP_TARGETED | REMOVE_HARMFUL | CONFLICT_REVIEW | UNTESTED | SAFE_TO_PRUNE | INCONCLUSIVE
    token_cost: int | None = None
    n_targeted: int | None = None
    delta_targeted: float | None = None
    oriented_effect_targeted: float | None = None
    se_targeted: float | None = None
    ci95_low_targeted: float | None = None
    ci95_high_targeted: float | None = None
    p_value_targeted: float | None = None
    q_value_bh_targeted: float | None = None
    p_value_sign_flip_targeted: float | None = None
    q_value_bh_sign_flip_targeted: float | None = None
    p_noninferiority_targeted: float | None = None
    coverage_source: str = "none"
    stability_drop_delta: float | None = None
    se_stability_drop: float | None = None
    p_value_stability_drop: float | None = None
    q_value_bh_stability_drop: float | None = None
    stability_verdict: str | None = None  # STABILIZING | FRAGILE | NEUTRAL | None
    aliased_2fi: list[str] | None = None

    @field_validator("pruning_verdict", mode="before")
    @classmethod
    def _normalize_pruning_verdict(cls, value: Any) -> str:
        return normalize_verdict(value).value


class NoiseFloorSummary(BaseModel):
    """Decomposition of observed main-effect RMS into item-sampling noise vs. repeatable signal."""

    n_items: int
    rms_observed: float
    rms_item_noise: float
    rms_signal_corrected: float
    noise_variance_share_pct: float
    small_sample_warning: bool


class CalibratedAttributionAudit(BaseModel):
    """Complete PromptPrism calibrated attribution and token-pruning audit report."""

    schema_version: str = "3.0.0"
    target_metric: str
    maximize: bool = True
    alpha: float = 0.05
    equivalence_margin: float = 0.01
    targeted_margin: float | None = None
    min_targeted_items: int | None = None
    baseline_only_full_set: bool = False
    inference_method: str = "item_clustered_contrast_t_test_with_bh_and_tost"
    n_items: int
    n_runs: int
    noise_floor: NoiseFloorSummary
    factors: list[CalibratedFactorDiagnostic] = Field(default_factory=list)
    estimated_prunable_tokens: int | None = None
    test_set_sha256: str | None = None
    coverage_source: str = "none"
    split: str | None = None
    evidence_tier: str = "predicted"
    judge_scored_fraction: float | None = None
    generator_model_id: str | None = None
    model_id: str | None = None
    bounded_unit_interval_inferred: bool = False
    f_t_overlap_count: int = 0
    f_t_overlap_fraction: float = 0.0
    design_orthogonality_max_corr: float | None = None
    design_condition_number: float | None = None
    design_resolution: int | None = None
    joint_pruning_upper_bound: float | None = None
    recommended_prune_factors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        validate_schema_version(value, (2, 3), "CalibratedAttributionAudit")
        return value

    def to_markdown(self) -> str:
        def _opt(val: float | None, spec: str) -> str:
            return format(val, spec) if val is not None else "-"

        has_cov = self.coverage_source != "none" or any(
            f.n_targeted is not None for f in self.factors
        )
        has_stab = any(f.stability_drop_delta is not None for f in self.factors)
        items_note = (
            " (baseline items only; targeted items evaluated separately)"
            if self.baseline_only_full_set
            else ""
        )
        ci_pct = (1.0 - self.alpha) * 100.0
        ci_str = (
            f"{int(round(ci_pct))}"
            if abs(ci_pct - round(ci_pct)) < 1e-9
            else f"{ci_pct:g}"
        )
        lines = [
            f"# PromptPrism Calibrated Attribution & Token-Pruning Audit (`{self.target_metric}`)",
            "",
            f"- **Optimization Direction:** `{'maximize' if self.maximize else 'minimize'}`",
            f"- **Primary Inference:** Contrast-specific item-clustered `t`-test + Benjamini-Hochberg FDR (`alpha={self.alpha}`)",
            f"- **Pruning Gate:** TOST practical equivalence (`|delta| < {self.equivalence_margin:.4f}`)",
        ]
        if has_cov and self.targeted_margin is not None:
            min_t = (
                f", `min_targeted_items={self.min_targeted_items}`"
                if self.min_targeted_items is not None
                else ""
            )
            lines.append(
                f"- **Targeted Coverage Gate:** One-sided non-inferiority (`oriented_delta_T < {self.targeted_margin:.4f}`{min_t}, source=`{self.coverage_source}`)"
            )
        nf = self.noise_floor
        lines.extend(
            [
                f"- **Paired Benchmark Items (`N`):** `{self.n_items}` across `{self.n_runs}` experimental runs{items_note}",
                f"- **Main-Effect Noise Floor:** `RMS_obs={nf.rms_observed:.4f}`, `RMS_noise={nf.rms_item_noise:.4f}`, "
                f"`RMS_signal_corr={nf.rms_signal_corrected:.4f}` (item noise accounts for **{nf.noise_variance_share_pct:.1f}%** of observed variance)",
            ]
        )
        if self.estimated_prunable_tokens is not None:
            lines.append(
                f"- **Estimated Safe Token Savings (`SAFE_TO_PRUNE`):** `{self.estimated_prunable_tokens}` tokens/prompt"
            )
        if self.test_set_sha256:
            lines.append(f"- **Frozen Test Set SHA-256:** `{self.test_set_sha256}`")
        if self.judge_scored_fraction is not None:
            lines.append(
                f"- **LLM-Judge Scored Share:** `{self.judge_scored_fraction * 100.0:.1f}%`"
            )
        lines.extend(f"- **Warning:** {w}" for w in self.warnings)

        cov_hdr = " Covered N | Δ targeted | q (T) | NI p (T) |" if has_cov else ""
        cov_sep = ":---:|:---:|:---:|:---:|" if has_cov else ""
        stab_hdr = " Δ Drop | Stab. Verdict |" if has_stab else ""
        stab_sep = ":---:|:---|" if has_stab else ""
        lines.extend(
            [
                "",
                f"| Factor | Lvl 0 | Lvl 1 | Δ (L1-L0) | SE (Clust.) | {ci_str}% Interval | p (Clust.) | q (BH) | p (Flip) | TOST p |{cov_hdr}{stab_hdr} Verdict | Tokens |",
                f"|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|{cov_sep}{stab_sep}:---|:---:|",
            ]
        )
        for f in self.factors:
            label = f.factor_name or f.factor_id
            tok = str(f.token_cost) if f.token_cost is not None else "-"
            cov_c = (
                f" {f.n_targeted if f.n_targeted is not None else 0} | {_opt(f.delta_targeted, '+.4f')} | "
                f"{_opt(f.q_value_bh_targeted, '.4g')} | {_opt(f.p_noninferiority_targeted, '.4g')} |"
                if has_cov
                else ""
            )
            stab_c = (
                f" {_opt(f.stability_drop_delta, '+.4f')} | {f'`{f.stability_verdict}`' if f.stability_verdict else '-'} |"
                if has_stab
                else ""
            )
            lines.append(
                f"| **{label}** | {f.mean_level_0:.4f} | {f.mean_level_1:.4f} | {f.effect_delta:+.4f} | "
                f"{f.se_item_clustered:.4f} | [{f.ci95_low:+.4f}, {f.ci95_high:+.4f}] | "
                f"{f.p_value_clustered:.4g} | {f.q_value_bh:.4g} | {_opt(f.p_value_sign_flip, '.4g')} | "
                f"{f.tost_p_value:.4g} |{cov_c}{stab_c} `{f.pruning_verdict}` | {tok} |"
            )

        is_conf = (
            self.split is not None and self.split.strip().lower() == "confirmation"
        ) or "confirmation" in self.evidence_tier.lower()
        tier_detail = (
            "confirmation-split diagnostic on evaluated confirmation items; do not iteratively "
            "tune or prune further on this split — issue a hashed `OperatingEnvelopeSpec` "
            "certificate before claiming perturbation stability"
            if is_conf
            else "attribution diagnostic on evaluated items only; validate any pruned or selected "
            "prompt on untouched confirmation items and issue a hashed `OperatingEnvelopeSpec` "
            "certificate before claiming perturbation stability"
        )
        lines.extend(
            ["", f"> **Evidence Tier:** `{self.evidence_tier}` ({tier_detail})."]
        )
        return "\n".join(lines)


def run_calibrated_attribution_audit(
    data: pd.DataFrame,
    factor_cols: Sequence[str],
    target_col: str,
    *,
    sample_col: str = "sample_id",
    alpha: float = 0.05,
    maximize: bool = True,
    equivalence_margin: float = 0.01,
    token_costs: Mapping[str, int] | None = None,
    n_sign_flip: int = 2000,
    seed: int = 42,
    coverage: Mapping[str, Collection[str]] | None = None,
    coverage_spec: CoverageSpec | None = None,
    baseline_sample_ids: Collection[str] | None = None,
    min_targeted_items: int = 40,
    targeted_margin: float | None = None,
    coverage_source: str | None = None,
    test_set_sha256: str | None = None,
    judge_scored_fraction: float | None = None,
    generator_model_id: str | None = None,
    model_id: str | None = None,
    env_col: str | None = None,
    ref_env: str = "ref",
    factor_name_map: Mapping[str, str] | None = None,
    bounded_unit_interval: bool | None = False,
    split: str | None = None,
    tost_method: Literal["auto", "gaffke", "student_t"] = "auto",
    overlap_policy: Literal["warn", "exclude_targeted", "error"] = "error",
    alias_structure: AliasStructure | None = None,
    design_resolution: int | None = None,
    strict_orthogonality: bool = True,
    require_sign_flip_small_n: bool = True,
    small_n_threshold: int = 100,
    max_cumulative_pruning_loss: float | Literal["auto"] | None = "auto",
) -> CalibratedAttributionAudit:
    """Run PromptPrism calibrated item-clustered attribution, noise-floor, TOST pruning, and coverage-gate audit."""
    if not factor_cols:
        raise ValueError("factor_cols cannot be empty")
    if target_col not in data.columns:
        raise ValueError(f"target_col {target_col!r} not found in dataframe")
    if min_targeted_items < 1:
        raise ValueError(f"min_targeted_items must be >= 1, got {min_targeted_items}")
    if overlap_policy not in ("warn", "exclude_targeted", "error"):
        raise ValueError(
            f"overlap_policy must be one of ('warn', 'exclude_targeted', 'error'), got {overlap_policy!r}"
        )
    if small_n_threshold < 1:
        raise ValueError(f"small_n_threshold must be >= 1, got {small_n_threshold}")
    if design_resolution is not None and design_resolution < 1:
        raise ValueError(f"design_resolution must be >= 1, got {design_resolution}")
    eff_max_loss = validate_equivalence_parameters(
        alpha=alpha,
        equivalence_margin=equivalence_margin,
        targeted_margin=targeted_margin,
        tost_method=tost_method,
        max_cumulative_pruning_loss=max_cumulative_pruning_loss,
    )

    fcols = [str(c) for c in factor_cols]
    cov_cfg = unpack_coverage_spec(
        fcols,
        coverage=coverage,
        coverage_spec=coverage_spec,
        baseline_sample_ids=baseline_sample_ids,
        coverage_source=coverage_source,
        test_set_sha256=test_set_sha256,
        judge_scored_fraction=judge_scored_fraction,
        generator_model_id=generator_model_id,
        split=split,
        factor_name_map=factor_name_map,
    )
    df, has_sample_col, warnings_list = prepare_attribution_dataframe(
        data, fcols, target_col, sample_col
    )
    cov_res = resolve_coverage_map(
        df,
        fcols,
        cov_cfg,
        equivalence_margin=equivalence_margin,
        targeted_margin=targeted_margin,
        min_targeted_items=min_targeted_items,
        model_id=model_id,
    )
    warnings_list.extend(cov_res.warnings)

    df_all_envs: pd.DataFrame | None = None
    has_pert_envs = False
    if env_col is not None:
        df, df_all_envs, has_pert_envs, env_w = split_reference_environment(
            df, env_col, ref_env
        )
        warnings_list.extend(env_w)

    overlap_res = apply_baseline_and_ft_overlap_guard(
        df,
        baseline_id_set=cov_res.baseline_id_set,
        has_coverage=cov_res.has_coverage,
        coverage_map=cov_res.coverage_map,
        overlap_policy=overlap_policy,
    )
    df_full = overlap_res.df_full
    warnings_list.extend(overlap_res.warnings)

    pert_drop_df: pd.DataFrame | None = None
    if df_all_envs is not None and has_pert_envs and env_col is not None:
        pert_drop_df, pert_w = build_perturbation_drop_frame(
            df_all_envs,
            df_full,
            fcols,
            target_col,
            env_col=env_col,
            ref_env=ref_env,
            maximize=maximize,
            baseline_only_full_set=overlap_res.baseline_only_full_set,
            has_explicit_baseline=cov_res.baseline_id_set is not None,
        )
        warnings_list.extend(pert_w)

    is_bounded_unit, bounded_inferred, bound_w = resolve_bounded_unit_interval(
        df, target_col, bounded_unit_interval
    )
    warnings_list.extend(bound_w)

    design_res = check_design_orthogonality_and_aliasing(
        df_full,
        fcols,
        alias_structure=alias_structure,
        design_resolution=design_resolution,
        strict_orthogonality=strict_orthogonality,
    )
    warnings_list.extend(design_res.warnings)

    use_gaffke, tost_mode_w = resolve_tost_mode(is_bounded_unit, tost_method)
    warnings_list.extend(tost_mode_w)

    sign, rng = (1.0 if maximize else -1.0), np.random.default_rng(seed)
    primary = extract_primary_contrasts(
        df_full,
        fcols,
        target_col,
        resolved_factor_names=cov_cfg.resolved_factor_names,
        sign=sign,
        alpha=alpha,
        n_sign_flip=n_sign_flip,
        rng=rng,
        has_sample_col=has_sample_col,
        sample_col=sample_col,
    )
    warnings_list.extend(primary.warnings)

    tost_p_values, used_gaffke_f = compute_primary_tost_p_values(
        [
            (e.effect_delta, e.se_item_clustered, e.df_t, e.c_vec)
            for e in primary.entries
        ],
        equivalence_margin,
        use_gaffke_paired=use_gaffke,
        seed=seed,
    )
    targeted_batch = evaluate_targeted_coverage_batch(
        df,
        fcols,
        target_col,
        cov_res,
        sign=sign,
        alpha=alpha,
        min_targeted_items=min_targeted_items,
        small_n_threshold=small_n_threshold,
        n_sign_flip=n_sign_flip,
        rng=rng,
        is_bounded_unit=is_bounded_unit,
        use_gaffke_paired=use_gaffke,
        seed=seed,
    )
    used_gaffke_any = used_gaffke_f or targeted_batch.used_gaffke

    q_vals = _benjamini_hochberg([e.p_value_clustered for e in primary.entries])
    q_vals_flip = adjust_optional_bh([e.p_value_sign_flip for e in primary.entries])
    small_n_warn, n_w = check_small_n_and_flip_warnings(
        primary.n_items_min,
        len(fcols),
        alpha=alpha,
        n_sign_flip=n_sign_flip,
        small_n_threshold=small_n_threshold,
        has_small_n_targeted=targeted_batch.has_small_n_targeted,
    )
    warnings_list.extend(n_w)
    if use_gaffke:
        warnings_list.extend(
            check_gaffke_feasibility_warnings(
                primary.n_items_min,
                alpha,
                equivalence_margin,
                has_coverage=cov_res.has_coverage,
                targeted_margin=cov_res.targeted_margin,
                min_targeted_items=min_targeted_items,
            )
        )

    noise_summary = NoiseFloorSummary(
        **asdict(
            compute_noise_floor(primary.entries, primary.n_items_min, small_n_warn)
        )
    )
    if pert_drop_df is not None:
        stab_list, stab_w = compute_stability_drop_stats(
            pert_drop_df, fcols, alpha=alpha, equivalence_margin=equivalence_margin
        )
        warnings_list.extend(stab_w)
    else:
        stab_list = [None for _ in fcols]

    factor_diags: list[CalibratedFactorDiagnostic] = []
    has_any_token_cost = bool(token_costs)
    for entry, p_tost, q_bh, q_flip, t_stats, q_t, q_t_flip, s_entry in zip(
        primary.entries,
        tost_p_values,
        q_vals,
        q_vals_flip,
        targeted_batch.stats_list,
        targeted_batch.q_values,
        targeted_batch.q_values_flip,
        stab_list,
    ):
        fid = entry.factor_id
        t_cost = int(token_costs[fid]) if (token_costs and fid in token_costs) else None
        verdict, v_w = decide_factor_verdict(
            entry,
            tost_p_value=p_tost,
            q_bh=q_bh,
            q_bh_flip=q_flip,
            targeted_stats=t_stats,
            q_bh_targeted=q_t,
            q_bh_targeted_flip=q_t_flip,
            stability=s_entry,
            has_coverage=cov_res.has_coverage,
            alpha=alpha,
            min_targeted_items=min_targeted_items,
            targeted_margin=cov_res.targeted_margin,
            require_sign_flip_small_n=require_sign_flip_small_n,
            small_n_threshold=small_n_threshold,
        )
        warnings_list.extend(v_w)
        factor_diags.append(
            CalibratedFactorDiagnostic(
                **entry.to_diagnostic_fields(),
                tost_p_value=p_tost,
                q_value_bh=q_bh,
                q_value_bh_sign_flip=q_flip,
                pruning_verdict=verdict,
                token_cost=t_cost,
                q_value_bh_targeted=q_t,
                q_value_bh_sign_flip_targeted=q_t_flip,
                coverage_source=cov_res.coverage_source,
                aliased_2fi=design_res.aliased_2fi_map.get(fid),
                **(t_stats or {}),
                **(s_entry.to_fields() if s_entry else {}),
            )
        )

    factor_diags.sort(
        key=lambda d: (
            d.q_value_bh,
            d.p_value_clustered,
            -abs(d.effect_delta),
            d.factor_id,
        )
    )

    pruning_sel = select_pruning_factors_with_budget(
        [
            PruningFactorSummary(
                d.factor_id,
                d.oriented_effect,
                d.se_item_clustered,
                d.pruning_verdict,
                d.token_cost,
            )
            for d in factor_diags
        ],
        {e.factor_id: e.paired_series for e in primary.entries},
        {e.factor_id: e.df_t for e in primary.entries},
        df_full,
        fcols,
        sign=sign,
        alpha=alpha,
        seed=seed,
        use_gaffke_paired=use_gaffke,
        bounded_unit_interval=bounded_unit_interval,
        max_cumulative_loss=eff_max_loss,
        has_any_token_cost=has_any_token_cost,
    )
    warnings_list.extend(pruning_sel.warnings)

    diag_by_fid = {d.factor_id: d for d in factor_diags}
    prunable_tokens = sum(
        int(diag_by_fid[fid].token_cost or 0)
        for fid in pruning_sel.recommended_prune_factors
        if diag_by_fid[fid].token_cost is not None
    )
    eff_method = (
        "item_clustered_contrast_t_test_with_bh_and_gaffke_tost"
        if used_gaffke_any
        else "item_clustered_contrast_t_test_with_bh_and_tost"
    )

    return CalibratedAttributionAudit(
        target_metric=target_col,
        maximize=maximize,
        alpha=alpha,
        equivalence_margin=equivalence_margin,
        targeted_margin=cov_res.targeted_margin,
        min_targeted_items=cov_res.min_targeted_items,
        baseline_only_full_set=overlap_res.baseline_only_full_set,
        inference_method=eff_method,
        n_items=primary.n_items_min,
        n_runs=design_res.n_runs,
        noise_floor=noise_summary,
        factors=factor_diags,
        estimated_prunable_tokens=prunable_tokens if has_any_token_cost else None,
        test_set_sha256=cov_cfg.test_set_sha256,
        coverage_source=cov_res.coverage_source,
        split=cov_cfg.split,
        evidence_tier=cov_res.evidence_tier,
        judge_scored_fraction=cov_cfg.judge_scored_fraction,
        generator_model_id=cov_cfg.generator_model_id,
        model_id=model_id,
        bounded_unit_interval_inferred=bounded_inferred,
        f_t_overlap_count=overlap_res.f_t_overlap_count,
        f_t_overlap_fraction=overlap_res.f_t_overlap_fraction,
        design_orthogonality_max_corr=design_res.orthogonality_max_corr,
        design_condition_number=design_res.condition_number,
        design_resolution=design_res.design_resolution,
        joint_pruning_upper_bound=pruning_sel.joint_pruning_upper_bound,
        recommended_prune_factors=pruning_sel.recommended_prune_factors,
        warnings=warnings_list,
    )
