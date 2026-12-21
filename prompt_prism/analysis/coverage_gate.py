"""
Coverage-map normalization and validation, F/T overlap guard, targeted contrast
statistics, and the unified 7-verdict decision matrix with symmetric stability
conflict escalation.
"""

from __future__ import annotations

import ast
import json
import math
from dataclasses import dataclass
from typing import Any, Collection, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ..core.schema import CoverageSpec, validate_schema_version
from ..core.verdicts import PruningVerdict
from ._stability import StabilityDropEntry
from .contrasts import (
    PrimaryContrastEntry,
    _exact_unanimous_sign_flip_p,
    adjust_optional_bh,
    rademacher_sign_flip_p,
)
from .equivalence import compute_targeted_ni_p

VALID_COVERAGE_SOURCES: tuple[str, ...] = ("synthetic", "human", "log", "mixed", "none")


def _normalize_id_collection(
    values: Collection[Any] | None, *, param_name: str
) -> set[str]:
    """Normalize a collection of sample IDs into a set of strings, rejecting bare str/bytes."""
    if values is None:
        return set()
    if isinstance(values, (str, bytes)):
        raise TypeError(
            f"{param_name} must be a collection of sample IDs, not a bare {type(values).__name__}: {values!r}"
        )
    return {str(v) for v in values}


def _parse_targets_factors_cell(val: Any) -> list[str]:
    """Parse one cell of a `targets_factors` column into a list of factor IDs/names."""
    if val is None:
        return []
    if isinstance(val, (list, tuple, set, np.ndarray)):
        return [str(x).strip() for x in val if x is not None and str(x).strip()]
    try:
        if pd.isna(val):
            return []
    except (TypeError, ValueError):
        pass
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "[]"}:
        return []
    if s.startswith("["):
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(s)
                if isinstance(parsed, (list, tuple, set)):
                    return [
                        str(x).strip()
                        for x in parsed
                        if x is not None and str(x).strip()
                    ]
            except Exception:
                continue
    sep = ";" if ";" in s else ","
    return [part.strip() for part in s.split(sep) if part.strip()]


def _extract_coverage_from_column(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    col_name: str = "targets_factors",
) -> tuple[dict[str, set[str]], set[str]]:
    """Build factor_id -> set(sample_ids) map from a `targets_factors` dataframe column."""
    factor_set = {str(f) for f in factor_cols}
    cov_map: dict[str, set[str]] = {str(f): set() for f in factor_cols}
    unknown_tags: set[str] = set()
    for item_id, raw_val in zip(df["_prism_item_id"], df[col_name]):
        for tag in _parse_targets_factors_cell(raw_val):
            if tag in factor_set:
                cov_map[tag].add(str(item_id))
            else:
                unknown_tags.add(tag)
    return cov_map, unknown_tags


@dataclass(frozen=True)
class UnpackedCoverageConfig:
    """Resolved coverage kwargs after merging optional ``CoverageSpec`` defaults."""

    coverage_arg: Mapping[str, Collection[str]] | None
    baseline_arg: Collection[str] | None
    cov_source_arg: str | None
    test_set_sha256: str | None
    judge_scored_fraction: float | None
    generator_model_id: str | None
    split: str | None
    resolved_factor_names: dict[str, str]


def unpack_coverage_spec(
    factor_cols: Sequence[str],
    *,
    coverage: Mapping[str, Collection[str]] | None,
    coverage_spec: CoverageSpec | None,
    baseline_sample_ids: Collection[str] | None,
    coverage_source: str | None,
    test_set_sha256: str | None,
    judge_scored_fraction: float | None,
    generator_model_id: str | None,
    split: str | None,
    factor_name_map: Mapping[str, str] | None,
) -> UnpackedCoverageConfig:
    """Merge ``CoverageSpec`` defaults (explicit kwargs take precedence) and validate metadata."""
    resolved_names: dict[str, str] = {}
    if coverage_spec is not None:
        if not isinstance(coverage_spec, CoverageSpec):
            raise TypeError(
                f"coverage_spec must be a CoverageSpec instance, got {type(coverage_spec).__name__}"
            )
        validate_schema_version(
            coverage_spec.schema_version, expected_major=1, artifact_name="CoverageSpec"
        )
        resolved_names.update(
            {str(k): str(v) for k, v in coverage_spec.factor_id_to_name.items()}
        )
        if coverage is None:
            factor_col_set = set(factor_cols)
            alias_to_col: dict[str, str] = {col: col for col in factor_cols}
            for fid_s, fname_s in resolved_names.items():
                if fid_s in factor_col_set and fname_s not in factor_col_set:
                    alias_to_col[fname_s] = fid_s
                elif fname_s in factor_col_set and fid_s not in factor_col_set:
                    alias_to_col[fid_s] = fname_s
            mapped_spec_cov: dict[str, set[str]] = {}
            for raw_k, sids in coverage_spec.coverage_sets().items():
                mapped_spec_cov.setdefault(
                    alias_to_col.get(str(raw_k), str(raw_k)), set()
                ).update(sids)
            coverage = mapped_spec_cov
        if baseline_sample_ids is None:
            baseline_sample_ids = coverage_spec.baseline_sample_ids
        if coverage_source is None:
            coverage_source = coverage_spec.source
        if test_set_sha256 is None:
            test_set_sha256 = coverage_spec.test_set_sha256
        if judge_scored_fraction is None:
            judge_scored_fraction = coverage_spec.judge_scored_fraction
        if generator_model_id is None:
            generator_model_id = coverage_spec.generator_model_id
        if split is None:
            split = coverage_spec.split

    if factor_name_map is not None:
        resolved_names.update({str(k): str(v) for k, v in factor_name_map.items()})

    if coverage_source is not None and coverage_source not in VALID_COVERAGE_SOURCES:
        raise ValueError(
            f"coverage_source must be one of {VALID_COVERAGE_SOURCES}, got {coverage_source!r}"
        )
    if judge_scored_fraction is not None and (
        not math.isfinite(judge_scored_fraction)
        or not (0.0 <= judge_scored_fraction <= 1.0)
    ):
        raise ValueError(
            f"judge_scored_fraction must lie in [0.0, 1.0], got {judge_scored_fraction}"
        )

    return UnpackedCoverageConfig(
        coverage,
        baseline_sample_ids,
        coverage_source,
        test_set_sha256,
        judge_scored_fraction,
        generator_model_id,
        split,
        resolved_names,
    )


@dataclass(frozen=True)
class ResolvedCoverage:
    """Normalized factor coverage map, targeted gate settings, and provenance warnings."""

    coverage_map: dict[str, set[str]] | None
    has_coverage: bool
    coverage_source: str
    targeted_margin: float | None
    min_targeted_items: int | None
    evidence_tier: str
    baseline_id_set: set[str] | None
    warnings: list[str]


def resolve_coverage_map(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    cov_cfg: UnpackedCoverageConfig,
    *,
    equivalence_margin: float,
    targeted_margin: float | None,
    min_targeted_items: int,
    model_id: str | None,
) -> ResolvedCoverage:
    """Resolve factor coverage map from explicit map or ``targets_factors`` column."""
    warnings_list: list[str] = []
    factor_list = list(factor_cols)
    factor_col_set = set(factor_list)
    coverage_map: dict[str, set[str]] | None = None

    if cov_cfg.coverage_arg is not None:
        normalized_cov = {str(k): v for k, v in cov_cfg.coverage_arg.items()}
        raw_cov_keys = set(normalized_cov.keys())
        unmatched_keys = sorted(raw_cov_keys - factor_col_set)
        if raw_cov_keys and not (raw_cov_keys & factor_col_set):
            raise ValueError(
                f"Coverage map keys {sorted(raw_cov_keys)} do not match any factor_cols "
                f"{factor_list}. Check factor ID vs. factor name consistency."
            )
        if unmatched_keys:
            warnings_list.append(
                f"Coverage map contains keys not in factor_cols (ignored): {unmatched_keys}."
            )
        coverage_map = {
            fid: _normalize_id_collection(
                normalized_cov.get(fid), param_name=f"coverage[{fid!r}]"
            )
            for fid in factor_list
        }
    elif "targets_factors" in df.columns:
        coverage_map, unknown_tags = _extract_coverage_from_column(
            df, factor_list, col_name="targets_factors"
        )
        if unknown_tags:
            warnings_list.append(
                f"Column 'targets_factors' contains tags not in factor_cols (ignored): {sorted(unknown_tags)}."
            )

    has_coverage = coverage_map is not None
    eff_source = (
        cov_cfg.cov_source_arg
        if cov_cfg.cov_source_arg is not None
        else ("human" if has_coverage else "none")
    )
    eff_t_margin: float | None = (
        float(targeted_margin)
        if targeted_margin is not None
        else (max(2.0 * equivalence_margin, 0.08) if has_coverage else None)
    )
    evidence_tier = (
        "predicted (synthetic tests)"
        if eff_source in {"synthetic", "mixed"}
        else "predicted"
    )
    if not has_coverage:
        warnings_list.append(
            "No coverage map provided: SAFE_TO_PRUNE does not imply the clause was exercised."
        )
    if (
        cov_cfg.generator_model_id
        and model_id
        and cov_cfg.generator_model_id.strip().lower() == model_id.strip().lower()
    ):
        warnings_list.append(
            f"Generator model ({cov_cfg.generator_model_id!r}) equals model under test ({model_id!r}): "
            "synthetic checks may share model-specific blind spots."
        )
    baseline_id_set = (
        _normalize_id_collection(cov_cfg.baseline_arg, param_name="baseline_sample_ids")
        if cov_cfg.baseline_arg is not None
        else None
    )
    return ResolvedCoverage(
        coverage_map,
        has_coverage,
        eff_source,
        eff_t_margin,
        min_targeted_items if has_coverage else None,
        evidence_tier,
        baseline_id_set,
        warnings_list,
    )


@dataclass(frozen=True)
class OverlapGuardResult:
    """Filtered primary-estimand DataFrame and F/T overlap diagnostics."""

    df_full: pd.DataFrame
    baseline_only_full_set: bool
    f_t_overlap_count: int
    f_t_overlap_fraction: float
    warnings: list[str]


def apply_baseline_and_ft_overlap_guard(
    df: pd.DataFrame,
    *,
    baseline_id_set: set[str] | None,
    has_coverage: bool,
    coverage_map: Mapping[str, set[str]] | None,
    overlap_policy: Literal["warn", "exclude_targeted", "error"],
) -> OverlapGuardResult:
    """Isolate primary estimand ``F`` and enforce the configured ``F``/``T`` overlap policy."""
    warnings_list: list[str] = []
    if baseline_id_set is not None:
        df_full = df[df["_prism_item_id"].isin(baseline_id_set)]
        if df_full.empty:
            raise ValueError("baseline_sample_ids matched no rows in dataframe")
        baseline_only_full_set = True
    else:
        df_full = df
        baseline_only_full_set = False

    f_t_overlap_count = 0
    f_t_overlap_fraction = 0.0
    if has_coverage and coverage_map is not None:
        all_targeted_ids: set[str] = (
            set().union(*coverage_map.values()) if coverage_map else set()
        )
        f_item_ids = set(df_full["_prism_item_id"].unique().tolist())
        overlap_ids = f_item_ids & all_targeted_ids
        if overlap_ids:
            if overlap_policy == "error":
                raise ValueError(
                    f"F/T sample overlap detected ({len(overlap_ids)} of {len(f_item_ids)} "
                    "primary F item(s) also appear in targeted coverage T). Pass disjoint "
                    "baseline_sample_ids or overlap_policy='exclude_targeted' (or 'warn' to allow)."
                )
            if overlap_policy == "exclude_targeted":
                df_full = df_full[~df_full["_prism_item_id"].isin(all_targeted_ids)]
                if df_full.empty:
                    raise ValueError(
                        "overlap_policy='exclude_targeted' removed all primary F rows because "
                        "every item appeared in targeted coverage T; supply disjoint baseline items."
                    )
                baseline_only_full_set = True
            else:
                f_t_overlap_count = len(overlap_ids)
                f_t_overlap_fraction = (
                    float(f_t_overlap_count) / float(len(f_item_ids))
                    if f_item_ids
                    else 0.0
                )
                warnings_list.append(
                    f"F/T overlap detected: {f_t_overlap_count}/{len(f_item_ids)} "
                    f"({f_t_overlap_fraction * 100.0:.1f}%) primary F item(s) also appear in "
                    "targeted coverage T, which can distort baseline effect estimates and induce "
                    "F/T test correlation. Pass baseline_sample_ids or overlap_policy='exclude_targeted'."
                )

    return OverlapGuardResult(
        df_full,
        baseline_only_full_set,
        f_t_overlap_count,
        f_t_overlap_fraction,
        warnings_list,
    )


_EMPTY_TARGETED_KEYS: tuple[str, ...] = (
    "delta_targeted",
    "oriented_effect_targeted",
    "se_targeted",
    "ci95_low_targeted",
    "ci95_high_targeted",
    "p_value_targeted",
    "p_value_sign_flip_targeted",
    "p_noninferiority_targeted",
)


def _compute_targeted_stats(
    df: pd.DataFrame,
    fid: str,
    target_col: str,
    covered_ids: set[str],
    *,
    sign: float,
    alpha: float,
    targeted_margin: float,
    n_sign_flip: int,
    rng: np.random.Generator,
    bounded_unit_interval: bool,
    use_gaffke: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute item-clustered targeted contrast stats and one-sided non-inferiority test on covered items."""
    del bounded_unit_interval
    empty_res: dict[str, Any] = dict.fromkeys(_EMPTY_TARGETED_KEYS, None)
    empty_res["n_targeted"] = 0
    sub = df[df["_prism_item_id"].isin(covered_ids)] if covered_ids else df.iloc[0:0]
    if sub.empty:
        return empty_res
    piv = sub.pivot_table(
        index="_prism_item_id", columns=fid, values=target_col, aggfunc="mean"
    )
    if 0 not in piv.columns or 1 not in piv.columns:
        return empty_res
    paired = piv[[0, 1]].dropna()
    n_t = int(len(paired))
    if n_t == 0:
        return empty_res

    c_vec = (paired[1] - paired[0]).to_numpy(dtype=float)
    delta_t, oriented_t = float(np.mean(c_vec)), float(sign * float(np.mean(c_vec)))
    if n_t < 2:
        return {
            **empty_res,
            "n_targeted": n_t,
            "delta_targeted": delta_t,
            "oriented_effect_targeted": oriented_t,
        }

    se_t, df_t = float(np.std(c_vec, ddof=1) / np.sqrt(n_t)), n_t - 1
    p_ni_t = compute_targeted_ni_p(
        oriented_t,
        se_t,
        df_t,
        targeted_margin,
        oriented_c_vec=sign * c_vec,
        use_gaffke=use_gaffke,
        seed=seed,
    )
    if se_t <= 1e-12:
        ci_low_t, ci_high_t = delta_t, delta_t
        p_t = 1.0 if abs(delta_t) <= 1e-12 else _exact_unanimous_sign_flip_p(n_t)
        p_flip_t: float | None = p_t if n_sign_flip > 0 else None
    else:
        p_t = float(2.0 * stats.t.sf(abs(delta_t / se_t), df=df_t))
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_t))
        ci_low_t, ci_high_t = float(delta_t - t_crit * se_t), float(
            delta_t + t_crit * se_t
        )
        p_flip_t = rademacher_sign_flip_p(c_vec, delta_t, n_sign_flip, rng)

    return {
        "n_targeted": n_t,
        "delta_targeted": delta_t,
        "oriented_effect_targeted": oriented_t,
        "se_targeted": se_t,
        "ci95_low_targeted": ci_low_t,
        "ci95_high_targeted": ci_high_t,
        "p_value_targeted": p_t,
        "p_value_sign_flip_targeted": p_flip_t,
        "p_noninferiority_targeted": p_ni_t,
    }


@dataclass(frozen=True)
class TargetedBatchResult:
    """Batch targeted contrast statistics and BH-adjusted q-values across all factors."""

    stats_list: list[dict[str, Any] | None]
    q_values: list[float | None]
    q_values_flip: list[float | None]
    used_gaffke: bool
    has_small_n_targeted: bool


def evaluate_targeted_coverage_batch(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    target_col: str,
    cov_resolved: ResolvedCoverage,
    *,
    sign: float,
    alpha: float,
    min_targeted_items: int,
    small_n_threshold: int,
    n_sign_flip: int,
    rng: np.random.Generator,
    is_bounded_unit: bool,
    use_gaffke_paired: bool,
    seed: int,
) -> TargetedBatchResult:
    """Compute targeted contrast stats across all factors and apply separate BH adjustment."""
    cov_map, t_margin = cov_resolved.coverage_map, cov_resolved.targeted_margin
    if cov_resolved.has_coverage and cov_map is not None and t_margin is not None:
        stats_list: list[dict[str, Any] | None] = [
            _compute_targeted_stats(
                df,
                fid,
                target_col,
                cov_map.get(fid, set()),
                sign=sign,
                alpha=alpha,
                targeted_margin=t_margin,
                n_sign_flip=n_sign_flip,
                rng=rng,
                bounded_unit_interval=is_bounded_unit,
                use_gaffke=use_gaffke_paired,
                seed=seed,
            )
            for fid in factor_cols
        ]
    else:
        stats_list = [None for _ in factor_cols]
    used_gaffke = use_gaffke_paired and any(
        ts is not None and ts["p_noninferiority_targeted"] is not None
        for ts in stats_list
    )

    t_elig = [
        ts is not None
        and ts["p_value_targeted"] is not None
        and int(ts["n_targeted"]) >= min_targeted_items
        for ts in stats_list
    ]
    q_t = adjust_optional_bh(
        [ts["p_value_targeted"] if ts else None for ts in stats_list], eligible=t_elig
    )
    q_t_flip = adjust_optional_bh(
        [ts["p_value_sign_flip_targeted"] if ts else None for ts in stats_list],
        eligible=t_elig,
    )
    has_small_n = any(
        ts is not None
        and min_targeted_items <= int(ts["n_targeted"]) < small_n_threshold
        for ts in stats_list
    )
    return TargetedBatchResult(stats_list, q_t, q_t_flip, used_gaffke, has_small_n)


def decide_factor_verdict(
    entry: PrimaryContrastEntry,
    *,
    tost_p_value: float,
    q_bh: float,
    q_bh_flip: float | None,
    targeted_stats: Mapping[str, Any] | None,
    q_bh_targeted: float | None,
    q_bh_targeted_flip: float | None,
    stability: StabilityDropEntry | None,
    has_coverage: bool,
    alpha: float,
    min_targeted_items: int,
    targeted_margin: float | None,
    require_sign_flip_small_n: bool,
    small_n_threshold: int,
) -> tuple[str, list[str]]:
    """Evaluate the unified 7-verdict decision matrix with symmetric stability conflict escalation."""

    def _sig(q: float | None, q_flip: float | None, n_obs: int | None) -> bool:
        if q is None:
            return False
        if (
            require_sign_flip_small_n
            and n_obs is not None
            and n_obs < small_n_threshold
            and q_flip is not None
        ):
            return max(q, q_flip) < alpha
        return q < alpha

    warnings_list: list[str] = []

    def _conflict(msg: str | None = None) -> str:
        if msg is not None:
            warnings_list.append(msg)
        return PruningVerdict.CONFLICT_REVIEW.value

    ts = targeted_stats or {}
    fid, oriented = entry.factor_id, entry.oriented_effect
    n_t: int | None = ts.get("n_targeted")
    oriented_t: float | None = ts.get("oriented_effect_targeted")
    p_ni_t: float | None = ts.get("p_noninferiority_targeted")
    stab_v = stability.stability_verdict if stability is not None else None

    f_sig = _sig(q_bh, q_bh_flip, entry.n_eff)
    f_helps, f_hurts = f_sig and oriented > 0.0, f_sig and oriented < 0.0
    t_sig = _sig(q_bh_targeted, q_bh_targeted_flip, n_t)
    t_helps = t_sig and oriented_t is not None and oriented_t > 0.0
    t_hurts = t_sig and oriented_t is not None and oriented_t < 0.0

    if f_helps and t_hurts:
        verdict = _conflict()
    elif f_helps and stab_v == "FRAGILE":
        verdict = _conflict(
            f"Factor {fid!r} helps clean accuracy but significantly increases perturbation drops; routed to CONFLICT_REVIEW."
        )
    elif f_helps:
        verdict = PruningVerdict.KEEP.value
    elif f_hurts and has_coverage and (n_t is None or n_t < min_targeted_items):
        verdict = _conflict(
            f"Factor {fid!r} hurts primary metric but has insufficient targeted coverage "
            f"(n_targeted={n_t or 0} < {min_targeted_items}); routed to CONFLICT_REVIEW instead of REMOVE_HARMFUL."
        )
    elif f_hurts and t_helps:
        verdict = _conflict()
    elif f_hurts and stab_v == "STABILIZING":
        verdict = _conflict(
            f"Factor {fid!r} hurts clean accuracy but significantly stabilizes perturbation drops; routed to CONFLICT_REVIEW."
        )
    elif (
        f_hurts and has_coverage and not t_hurts and (p_ni_t is None or p_ni_t >= alpha)
    ):
        p_ni_str = f"{p_ni_t:.4g}" if p_ni_t is not None else "None"
        eff_t_margin = float(targeted_margin) if targeted_margin is not None else 0.0
        verdict = _conflict(
            f"Factor {fid!r} hurts primary metric but targeted non-inferiority did not pass "
            f"(p_noninferiority_targeted={p_ni_str} >= {alpha}); cannot rule out targeted benefit >= "
            f"{eff_t_margin:.4f}, routed to CONFLICT_REVIEW instead of REMOVE_HARMFUL."
        )
    elif f_hurts:
        verdict = PruningVerdict.REMOVE_HARMFUL.value
    elif has_coverage and (n_t is None or n_t == 0):
        verdict = PruningVerdict.UNTESTED.value
    elif has_coverage and n_t is not None and n_t < min_targeted_items:
        verdict = PruningVerdict.INCONCLUSIVE.value
    elif t_helps and stab_v == "FRAGILE":
        verdict = _conflict(
            f"Factor {fid!r} helps targeted items but significantly increases perturbation drops; routed to CONFLICT_REVIEW."
        )
    elif t_helps:
        verdict = PruningVerdict.KEEP_TARGETED.value
    elif t_hurts and stab_v == "STABILIZING":
        verdict = _conflict(
            f"Factor {fid!r} hurts targeted items but significantly stabilizes perturbation drops; routed to CONFLICT_REVIEW."
        )
    elif t_hurts:
        verdict = PruningVerdict.REMOVE_HARMFUL.value
    elif stab_v == "STABILIZING":
        verdict = PruningVerdict.KEEP.value
    elif tost_p_value < alpha and (
        not has_coverage or (p_ni_t is not None and p_ni_t < alpha)
    ):
        verdict = PruningVerdict.SAFE_TO_PRUNE.value
    else:
        verdict = PruningVerdict.INCONCLUSIVE.value

    if stability is not None and stab_v == "FRAGILE":
        warnings_list.append(
            f"Factor {fid!r} significantly increases perturbation drop "
            f"(delta_drop={stability.stability_drop_delta:+.4f}, q={stability.q_value_bh_stability_drop:.4g}): "
            "flagged FRAGILE."
        )

    return verdict, warnings_list
