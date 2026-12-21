"""
Equivalence (TOST), targeted non-inferiority (NI), bounded-mean Gaffke/Student-t
dispatch, and cumulative multi-clause pruning budget selection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from ._bounded_bounds import gaffke_p_upper, gaffke_ucb, min_bounded_items_for_margin


def _zero_var_tost_p(
    delta: float,
    margin: float,
    n: int,
    *,
    bounded_unit_interval: bool,
) -> float:
    """Exact finite-sample Clopper-Pearson TOST p-value under zero variance (`se <= 1e-12`).

    For bounded `[0, 1]` scores (paired contrasts in `[-1, +1]`), observing `n` identical
    contrasts equal to `delta` with `|delta| < margin` bounds the tail probability by
    `(1 - (margin - |delta|))^n`, so rejection at level `alpha` requires
    `1 - alpha^(1/n) < margin - |delta|`. For unbounded metrics or `n < 2`, fails closed to `1.0`.
    """
    if not bounded_unit_interval or n < 2:
        return 1.0
    slack = margin - abs(delta)
    if slack <= 0.0:
        return 1.0
    if slack >= 1.0:
        return 0.0
    return float((1.0 - slack) ** n)


def _zero_var_ni_p(
    oriented_delta: float,
    margin: float,
    n: int,
    *,
    bounded_unit_interval: bool,
) -> float:
    """Exact finite-sample Clopper-Pearson one-sided NI p-value under zero variance (`se <= 1e-12`).

    Tests `H0: oriented_delta >= margin` vs `H1: oriented_delta < margin` on bounded `[0, 1]`
    scores (oriented contrasts in `[-1, +1]`). Reduces to `(1 - (margin - oriented_delta))^n`
    for `oriented_delta >= 0` and scales conservatively by `1 - oriented_delta` when
    `oriented_delta < 0`. For unbounded metrics or `n < 2`, fails closed to `1.0`.
    """
    if not bounded_unit_interval or n < 2:
        return 1.0
    if oriented_delta >= margin:
        return 1.0
    denom = max(1.0, 1.0 - oriented_delta)
    slack = (margin - oriented_delta) / denom
    if slack <= 0.0:
        return 1.0
    if slack >= 1.0:
        return 0.0
    return float((1.0 - slack) ** n)


def validate_equivalence_parameters(
    *,
    alpha: float,
    equivalence_margin: float,
    targeted_margin: Optional[float],
    tost_method: Literal["auto", "gaffke", "student_t"],
    max_cumulative_pruning_loss: Optional[Union[float, Literal["auto"]]],
) -> Optional[float]:
    """Validate TOST/NI/budget parameters and resolve cumulative pruning loss."""
    if not math.isfinite(alpha) or not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must lie in (0, 0.5), got {alpha}")
    if not math.isfinite(equivalence_margin) or equivalence_margin <= 0.0:
        raise ValueError(f"equivalence_margin must be > 0, got {equivalence_margin}")
    if targeted_margin is not None and (
        not math.isfinite(targeted_margin) or targeted_margin <= 0.0
    ):
        raise ValueError(f"targeted_margin must be > 0, got {targeted_margin}")
    if tost_method not in ("auto", "gaffke", "student_t"):
        raise ValueError(
            f"tost_method must be one of ('auto', 'gaffke', 'student_t'), got {tost_method!r}"
        )
    if max_cumulative_pruning_loss is None:
        return None
    if max_cumulative_pruning_loss == "auto":
        return float(equivalence_margin)
    if isinstance(max_cumulative_pruning_loss, bool) or not isinstance(
        max_cumulative_pruning_loss, (int, float)
    ):
        raise ValueError(
            "max_cumulative_pruning_loss must be None, 'auto', or a finite float > 0, "
            f"got {max_cumulative_pruning_loss!r}"
        )
    eff_loss = float(max_cumulative_pruning_loss)
    if not math.isfinite(eff_loss) or eff_loss <= 0.0:
        raise ValueError(
            f"max_cumulative_pruning_loss must be a finite float > 0, got {max_cumulative_pruning_loss}"
        )
    return eff_loss


def resolve_bounded_unit_interval(
    df: pd.DataFrame,
    target_col: str,
    bounded_unit_interval: Optional[bool],
) -> Tuple[bool, bool, List[str]]:
    """Resolve explicit or auto-inferred ``[0, 1]`` score boundedness on reference rows."""
    warnings_list: List[str] = []
    ref_finite_targets = df[target_col].dropna().to_numpy(dtype=float)
    if ref_finite_targets.size == 0:
        raise ValueError(
            f"target_col {target_col!r} contains no finite numeric observations"
        )
    inferred = False
    if bounded_unit_interval is not None:
        is_bounded_unit = bool(bounded_unit_interval)
    else:
        is_bounded_unit = bool(
            float(np.min(ref_finite_targets)) >= 0.0
            and float(np.max(ref_finite_targets)) <= 1.0
        )
        if is_bounded_unit:
            inferred = True
            warnings_list.append(
                "Auto-inferred bounded_unit_interval=True from observed score range [0, 1]; "
                "pass bounded_unit_interval=True/False explicitly (or set Metric.bounded_unit_interval) "
                "to avoid misclassifying unbounded metrics whose sample happens to lie in [0, 1]."
            )
    return is_bounded_unit, inferred, warnings_list


def resolve_tost_mode(
    is_bounded_unit: bool,
    tost_method: Literal["auto", "gaffke", "student_t"],
) -> Tuple[bool, List[str]]:
    """Validate ``tost_method`` against boundedness and decide whether Gaffke is active."""
    warnings_list: List[str] = []
    if tost_method == "gaffke" and not is_bounded_unit:
        raise ValueError(
            "tost_method='gaffke' requires bounded [0, 1] scores "
            "(set bounded_unit_interval=True or ensure observed scores lie in [0, 1])."
        )
    use_gaffke_paired = bool(is_bounded_unit and tost_method in ("auto", "gaffke"))
    if tost_method == "student_t" and is_bounded_unit:
        warnings_list.append(
            "tost_method='student_t' requested on bounded [0, 1] scores: asymptotic "
            "Student-t TOST/NI can exceed nominal alpha on sparse binary flips "
            "(use tost_method='auto' or 'gaffke' for exact finite-sample calibration)."
        )
    return use_gaffke_paired, warnings_list


def compute_paired_tost_p(
    delta: float,
    se: float,
    df_t: float,
    equivalence_margin: float,
    *,
    c_vec: Optional[npt.NDArray[np.float64]],
    use_gaffke_paired: bool,
    seed: int,
) -> Tuple[float, bool]:
    """Dispatch paired TOST equivalence p-value across Gaffke and Student/Welch-t modes."""
    factor_use_gaffke = bool(use_gaffke_paired and c_vec is not None)
    if factor_use_gaffke and c_vec is not None:
        p_tost = max(
            gaffke_p_upper(c_vec, equivalence_margin, upper=1.0, seed=seed),
            gaffke_p_upper(-c_vec, equivalence_margin, upper=1.0, seed=seed),
        )
        return p_tost, True
    if se <= 1e-12:
        return 1.0, False
    t_lower = (delta + equivalence_margin) / se
    t_upper = (equivalence_margin - delta) / se
    p_lower = float(stats.t.sf(t_lower, df=df_t))
    p_upper = float(stats.t.sf(t_upper, df=df_t))
    return max(p_lower, p_upper), False


def compute_primary_tost_p_values(
    contrast_inputs: Sequence[
        Tuple[float, float, float, Optional[npt.NDArray[np.float64]]]
    ],
    equivalence_margin: float,
    *,
    use_gaffke_paired: bool,
    seed: int,
) -> Tuple[List[float], bool]:
    """Compute paired TOST p-values across all primary factors and track Gaffke usage."""
    p_values: List[float] = []
    used_gaffke_any = False
    for delta, se, df_t, c_vec in contrast_inputs:
        p_tost, used_gaffke = compute_paired_tost_p(
            delta,
            se,
            df_t,
            equivalence_margin,
            c_vec=c_vec,
            use_gaffke_paired=use_gaffke_paired,
            seed=seed,
        )
        used_gaffke_any = used_gaffke_any or used_gaffke
        p_values.append(p_tost)
    return p_values, used_gaffke_any


def compute_targeted_ni_p(
    oriented_delta: float,
    se: float,
    df_t: int,
    targeted_margin: float,
    *,
    oriented_c_vec: npt.NDArray[np.float64],
    use_gaffke: bool,
    seed: int,
) -> float:
    """Dispatch one-sided targeted non-inferiority p-value (Gaffke vs. Student-t)."""
    if use_gaffke:
        return gaffke_p_upper(
            oriented_c_vec,
            targeted_margin,
            upper=1.0,
            seed=seed,
        )
    if se <= 1e-12:
        return 1.0
    t_ni = (targeted_margin - oriented_delta) / se
    return float(stats.t.sf(t_ni, df=df_t))


def check_gaffke_feasibility_warnings(
    n_items_min: int,
    alpha: float,
    equivalence_margin: float,
    *,
    has_coverage: bool,
    targeted_margin: Optional[float],
    min_targeted_items: int,
) -> List[str]:
    """Emit sample-size feasibility warnings whenever Gaffke zero-flip rejection is impossible."""
    warnings_list: List[str] = []
    n_min_eq = min_bounded_items_for_margin(alpha, equivalence_margin)
    if n_items_min < n_min_eq:
        warnings_list.append(
            f"Bounded equivalence feasibility warning: paired item count "
            f"N={n_items_min} < N_min={n_min_eq} required for Gaffke bounded "
            f"TOST at alpha={alpha}, equivalence_margin={equivalence_margin:g}; "
            f"SAFE_TO_PRUNE is unattainable even at zero flips (collect "
            f"N>={n_min_eq} items or widen equivalence_margin)."
        )
    if has_coverage and targeted_margin is not None:
        n_min_t = min_bounded_items_for_margin(alpha, targeted_margin)
        if min_targeted_items < n_min_t:
            warnings_list.append(
                f"Bounded targeted non-inferiority feasibility warning: "
                f"min_targeted_items={min_targeted_items} < N_min={n_min_t} "
                f"required for Gaffke bounded NI at alpha={alpha}, "
                f"targeted_margin={targeted_margin:g}; clauses with "
                f"{min_targeted_items} <= n_targeted < {n_min_t} cannot pass "
                "SAFE_TO_PRUNE even at zero flips."
            )
    return warnings_list


@dataclass(frozen=True)
class PruningFactorSummary:
    """Minimal factor diagnostic view required for cumulative pruning selection."""

    factor_id: str
    oriented_effect: float
    se_item_clustered: float
    pruning_verdict: str
    token_cost: Optional[int]


@dataclass(frozen=True)
class PruningSelectionResult:
    """Cumulative multi-clause pruning selection and joint upper bound output."""

    recommended_prune_factors: List[str]
    joint_pruning_upper_bound: Optional[float]
    warnings: List[str]


def select_pruning_factors_with_budget(
    factor_summaries: Sequence[PruningFactorSummary],
    paired_contrasts_by_factor: Mapping[str, Optional[pd.Series]],
    df_t_by_factor: Mapping[str, float],
    df_full: pd.DataFrame,
    factor_cols: Sequence[str],
    *,
    sign: float,
    alpha: float,
    seed: int,
    use_gaffke_paired: bool,
    bounded_unit_interval: Optional[bool],
    max_cumulative_loss: Optional[float],
    has_any_token_cost: bool,
) -> PruningSelectionResult:
    """Compute joint pruning UCB, run greedy budget selection, and check corner coverage."""
    warnings_list: List[str] = []
    diag_by_fid = {d.factor_id: d for d in factor_summaries}
    safe_diags = [d for d in factor_summaries if d.pruning_verdict == "SAFE_TO_PRUNE"]

    if not safe_diags:
        return PruningSelectionResult(
            recommended_prune_factors=[],
            joint_pruning_upper_bound=None,
            warnings=warnings_list,
        )

    def _individual_pruning_ucb(fid: str) -> float:
        d_obj = diag_by_fid[fid]
        series = paired_contrasts_by_factor.get(fid)
        if use_gaffke_paired and series is not None:
            vec = sign * series.to_numpy(dtype=float)
            if bounded_unit_interval is None:
                vec = np.clip(vec, -1.0, 1.0)
            return float(gaffke_ucb(vec, alpha=alpha, upper=1.0, lower=-1.0, seed=seed))
        if d_obj.se_item_clustered <= 1e-12:
            return float(d_obj.oriented_effect)
        t_crit_1s = float(stats.t.ppf(1.0 - alpha, df=df_t_by_factor[fid]))
        return float(d_obj.oriented_effect + t_crit_1s * d_obj.se_item_clustered)

    def _joint_pruning_ucb_and_p(
        subset_fids: Sequence[str],
        threshold: Optional[float] = None,
    ) -> Tuple[float, Optional[float]]:
        if not subset_fids:
            return 0.0, (0.0 if threshold is not None else None)
        series_map: Dict[str, pd.Series] = {}
        all_paired = True
        for fid in subset_fids:
            s_obj = paired_contrasts_by_factor.get(fid)
            if s_obj is None:
                all_paired = False
                break
            series_map[fid] = sign * s_obj
        if all_paired:
            aligned_df = pd.DataFrame(series_map).dropna(axis=0, how="any")
            if len(aligned_df) >= 2:
                s_vec = aligned_df.sum(axis=1).to_numpy(dtype=float)
                upper_b = float(len(subset_fids))
                if use_gaffke_paired:
                    if bounded_unit_interval is None:
                        s_vec = np.clip(s_vec, -upper_b, upper_b)
                    ucb_val = float(
                        gaffke_ucb(
                            s_vec,
                            alpha=alpha,
                            upper=upper_b,
                            lower=-upper_b,
                            seed=seed,
                        )
                    )
                    p_val = (
                        float(
                            gaffke_p_upper(s_vec, threshold, upper=upper_b, seed=seed)
                        )
                        if threshold is not None
                        else None
                    )
                    return ucb_val, p_val
                mean_s = float(np.mean(s_vec))
                se_s = float(np.std(s_vec, ddof=1) / np.sqrt(len(s_vec)))
                df_s = float(len(s_vec) - 1)
                if se_s <= 1e-12:
                    return mean_s, (1.0 if threshold is not None else None)
                t_crit_1s = float(stats.t.ppf(1.0 - alpha, df=df_s))
                ucb_val = float(mean_s + t_crit_1s * se_s)
                p_val = (
                    float(stats.t.sf((threshold - mean_s) / se_s, df=df_s))
                    if threshold is not None
                    else None
                )
                return ucb_val, p_val

        sum_ucb = float(sum(_individual_pruning_ucb(fid) for fid in subset_fids))
        p_fb = (0.0 if sum_ucb < threshold else 1.0) if threshold is not None else None
        return sum_ucb, p_fb

    recommended_prune_factors: List[str] = []
    joint_pruning_upper_bound: Optional[float] = None

    if max_cumulative_loss is None:
        recommended_prune_factors = [d.factor_id for d in safe_diags]
        joint_pruning_upper_bound, _ = _joint_pruning_ucb_and_p(
            recommended_prune_factors
        )
    else:
        ind_ucbs = {
            d.factor_id: _individual_pruning_ucb(d.factor_id) for d in safe_diags
        }
        if has_any_token_cost:
            ordered_safe_fids = sorted(
                [d.factor_id for d in safe_diags],
                key=lambda fid: (
                    -(
                        float(diag_by_fid[fid].token_cost or 0)
                        / max(1e-4, ind_ucbs[fid])
                    ),
                    ind_ucbs[fid],
                    fid,
                ),
            )
        else:
            ordered_safe_fids = sorted(
                [d.factor_id for d in safe_diags],
                key=lambda fid: (ind_ucbs[fid], fid),
            )

        for fid in ordered_safe_fids:
            trial_subset = recommended_prune_factors + [fid]
            _trial_ucb, trial_p = _joint_pruning_ucb_and_p(
                trial_subset, threshold=max_cumulative_loss
            )
            if trial_p is not None and trial_p < alpha:
                recommended_prune_factors.append(fid)

        if recommended_prune_factors:
            joint_pruning_upper_bound, _ = _joint_pruning_ucb_and_p(
                recommended_prune_factors
            )
        else:
            joint_pruning_upper_bound = 0.0

        held_back = [
            fid
            for fid in ordered_safe_fids
            if fid not in set(recommended_prune_factors)
        ]
        if held_back:
            full_ucb, _ = _joint_pruning_ucb_and_p(ordered_safe_fids)
            warnings_list.append(
                f"Cumulative pruning budget (max_cumulative_pruning_loss="
                f"{max_cumulative_loss:.4f}) held back {len(held_back)} "
                f"individually SAFE_TO_PRUNE factor(s): {held_back} "
                f"(unconstrained joint UCB={full_ucb:.4f}, selected="
                f"{recommended_prune_factors}, joint_pruning_upper_bound="
                f"{joint_pruning_upper_bound:.4f})."
            )

    if recommended_prune_factors:
        prune_or_remove = set(recommended_prune_factors) | {
            d.factor_id
            for d in factor_summaries
            if d.pruning_verdict == "REMOVE_HARMFUL"
        }
        factor_list = list(factor_cols)
        recommended_corner = tuple(
            0 if fid in prune_or_remove else 1 for fid in factor_list
        )
        observed_corners = {
            tuple(int(v) for v in row_vals)
            for row_vals in df_full[factor_list]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        }
        if recommended_corner not in observed_corners:
            corner_map = dict(zip(factor_list, recommended_corner))
            warnings_list.append(
                f"Recommended pruned corner {corner_map} was unobserved in the "
                "screening design matrix X; confirm the composed pruned prompt on "
                "untouched items before deployment to guard against simultaneous "
                "multi-factor pruning collapse."
            )

    return PruningSelectionResult(
        recommended_prune_factors=recommended_prune_factors,
        joint_pruning_upper_bound=joint_pruning_upper_bound,
        warnings=warnings_list,
    )
