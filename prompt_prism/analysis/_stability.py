"""
Perturbation-environment stability-drop contrast extraction and BH-adjusted
STABILIZING / FRAGILE / NEUTRAL attribution for calibrated diagnostics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .contrasts import _paired_two_sided_p, adjust_optional_bh


def split_reference_environment(
    df: pd.DataFrame,
    env_col: str,
    ref_env: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, bool, List[str]]:
    """Validate ``env_col``, drop NaN env rows, and separate reference vs. all environments."""
    warnings_list: List[str] = []
    if env_col not in df.columns:
        raise ValueError(f"env_col {env_col!r} not found in dataframe")
    env_na_mask = df[env_col].isna()
    if env_na_mask.any():
        n_env_na = int(env_na_mask.sum())
        df = df.loc[~env_na_mask].copy()
        warnings_list.append(
            f"Dropped {n_env_na} row(s) with missing (NaN) values in env_col {env_col!r}."
        )
    if df.empty:
        raise ValueError(
            f"env_col {env_col!r} has no non-null observations after dropping NaN rows"
        )
    env_series = df[env_col].astype(str)
    ref_mask = env_series == str(ref_env)
    if not ref_mask.any():
        raise ValueError(
            f"ref_env {ref_env!r} not found in column {env_col!r}; "
            f"available={sorted(env_series.unique().tolist())}"
        )
    pert_mask = ~ref_mask
    df_all_envs = df.copy()
    df_all_envs["_prism_env_id"] = env_series
    df_ref = df.loc[ref_mask].copy()
    has_pert_envs = bool(pert_mask.any())
    if not has_pert_envs:
        warnings_list.append(
            f"Column {env_col!r} contains only reference environment {ref_env!r} rows "
            "(no perturbation environments found); stability-drop attribution skipped."
        )
    return df_ref, df_all_envs, has_pert_envs, warnings_list


def build_perturbation_drop_frame(
    df_all_envs: pd.DataFrame,
    df_full: pd.DataFrame,
    factor_cols: Sequence[str],
    target_col: str,
    *,
    env_col: str,
    ref_env: str,
    maximize: bool,
    baseline_only_full_set: bool,
    has_explicit_baseline: bool,
) -> Tuple[Optional[pd.DataFrame], List[str]]:
    """Pair reference and perturbation environment scores into oriented stability drops."""
    warnings_list: List[str] = []
    f_scope_ids = (
        set(df_full["_prism_item_id"].unique().tolist())
        if baseline_only_full_set
        else None
    )
    df_env_scope = (
        df_all_envs[df_all_envs["_prism_item_id"].isin(f_scope_ids)]
        if f_scope_ids is not None
        else df_all_envs
    )
    scope_ref_mask = df_env_scope["_prism_env_id"] == str(ref_env)
    scope_pert_mask = ~scope_ref_mask
    if not (scope_ref_mask.any() and scope_pert_mask.any()):
        if has_explicit_baseline:
            warnings_list.append(
                f"No paired perturbation rows found within baseline_sample_ids for env_col {env_col!r}; "
                "stability-drop attribution skipped."
            )
        return None, warnings_list

    sign_s = 1.0 if maximize else -1.0
    factor_list = list(factor_cols)
    key_cols = (
        ["run_id", "_prism_item_id"] + factor_list
        if "run_id" in df_env_scope.columns
        else ["_prism_item_id"] + factor_list
    )
    ref_agg = (
        df_env_scope.loc[scope_ref_mask]
        .groupby(key_cols, as_index=False)[[target_col]]
        .mean()
        .rename(columns={target_col: "_ref_score"})
    )
    pert_agg = (
        df_env_scope.loc[scope_pert_mask]
        .groupby(key_cols + ["_prism_env_id"], as_index=False)[[target_col]]
        .mean()
        .rename(columns={target_col: "_pert_score"})
    )
    merged_env = pd.merge(ref_agg, pert_agg, on=key_cols, how="inner").dropna(
        subset=["_ref_score", "_pert_score"]
    )
    if merged_env.empty:
        return None, warnings_list
    merged_env["_stab_drop"] = sign_s * (
        merged_env["_ref_score"] - merged_env["_pert_score"]
    )
    return merged_env, warnings_list


@dataclass(frozen=True)
class StabilityDropEntry:
    """Per-factor BH-adjusted perturbation stability-drop attribution summary."""

    stability_drop_delta: float
    se_stability_drop: float
    p_value_stability_drop: float
    q_value_bh_stability_drop: float
    stability_verdict: str

    def to_fields(self) -> Dict[str, Any]:
        return asdict(self)


def compute_stability_drop_stats(
    pert_drop_df: pd.DataFrame,
    factor_cols: Sequence[str],
    *,
    alpha: float,
    equivalence_margin: float,
) -> Tuple[List[Optional[StabilityDropEntry]], List[str]]:
    """Compute per-environment-balanced paired stability-drop contrasts and BH verdicts."""
    warnings_list: List[str] = []
    all_pert_envs = sorted(pert_drop_df["_prism_env_id"].unique().tolist())
    raw_entries: List[Optional[Tuple[float, float, float]]] = []
    per_env_stats_by_factor: List[Dict[str, Tuple[float, float, int]]] = []
    unbalanced_env_records: List[str] = []
    partial_env_items_dropped = 0
    disjoint_env_factors: List[str] = []

    for fid in factor_cols:
        per_env_contrasts: Dict[str, pd.Series] = {}
        env_stats_for_fid: Dict[str, Tuple[float, float, int]] = {}
        unbalanced_envs_for_fid: List[str] = []

        for env_name in all_pert_envs:
            env_sub = pert_drop_df[pert_drop_df["_prism_env_id"] == env_name]
            piv_e = env_sub.pivot_table(
                index="_prism_item_id",
                columns=fid,
                values="_stab_drop",
                aggfunc="mean",
            )
            if 0 not in piv_e.columns or 1 not in piv_e.columns:
                unbalanced_envs_for_fid.append(str(env_name))
                continue
            paired_e = piv_e[[0, 1]].dropna()
            n_e = int(len(paired_e))
            if n_e < 2:
                unbalanced_envs_for_fid.append(str(env_name))
                continue
            c_e = paired_e[1] - paired_e[0]
            per_env_contrasts[str(env_name)] = c_e
            c_e_arr = c_e.to_numpy(dtype=float)
            d_e = float(np.mean(c_e_arr))
            se_e = float(np.std(c_e_arr, ddof=1) / np.sqrt(n_e))
            env_stats_for_fid[str(env_name)] = (
                d_e,
                _paired_two_sided_p(d_e, se_e, n_e),
                n_e,
            )

        per_env_stats_by_factor.append(env_stats_for_fid)
        if unbalanced_envs_for_fid:
            unbalanced_env_records.append(f"{fid}:{unbalanced_envs_for_fid}")
        if not per_env_contrasts:
            raw_entries.append(None)
            continue

        env_contrast_df = pd.DataFrame(per_env_contrasts)
        complete_env_df = env_contrast_df.dropna(axis=0, how="any")
        if len(complete_env_df) < len(env_contrast_df):
            partial_env_items_dropped += int(
                len(env_contrast_df) - len(complete_env_df)
            )
        if len(complete_env_df) >= 2:
            c_s = complete_env_df.mean(axis=1).to_numpy(dtype=float)
        else:
            avail_means = env_contrast_df.mean(axis=1).dropna()
            if len(avail_means) < 2:
                raw_entries.append(None)
                continue
            disjoint_env_factors.append(fid)
            c_s = avail_means.to_numpy(dtype=float)

        n_s = int(len(c_s))
        d_s = float(np.mean(c_s))
        se_s = float(np.std(c_s, ddof=1) / np.sqrt(n_s))
        raw_entries.append((d_s, se_s, _paired_two_sided_p(d_s, se_s, n_s)))

    if unbalanced_env_records:
        warnings_list.append(
            "Excluded perturbation environment(s) lacking balanced level 0/level 1 coverage "
            f"from stability-drop pooling: {', '.join(unbalanced_env_records)}."
        )
    if partial_env_items_dropped > 0 and not disjoint_env_factors:
        warnings_list.append(
            f"Excluded {partial_env_items_dropped} item-factor cell(s) with incomplete "
            "cross-environment coverage so stability-drop contrasts stay balanced across environments."
        )
    if disjoint_env_factors:
        warnings_list.append(
            f"Perturbation environments cover disjoint item subsets for factor(s) {disjoint_env_factors}; "
            "stability drops averaged over available level-balanced environments per item."
        )

    q_vals_s = adjust_optional_bh(
        [r[2] if r is not None else None for r in raw_entries]
    )
    results: List[Optional[StabilityDropEntry]] = [None for _ in factor_cols]
    for idx, (raw_item, q_s) in enumerate(zip(raw_entries, q_vals_s)):
        if raw_item is None or q_s is None:
            continue
        d_s, se_s, p_s = raw_item
        if q_s < alpha and d_s < 0.0:
            s_verdict = "STABILIZING"
        elif q_s < alpha and d_s > 0.0:
            s_verdict = "FRAGILE"
        else:
            s_verdict = "NEUTRAL"
        results[idx] = StabilityDropEntry(
            stability_drop_delta=d_s,
            se_stability_drop=se_s,
            p_value_stability_drop=p_s,
            q_value_bh_stability_drop=q_s,
            stability_verdict=s_verdict,
        )
        env_stats_for_fid = per_env_stats_by_factor[idx]
        if len(env_stats_for_fid) >= 2 and s_verdict != "FRAGILE":
            adverse_envs = [
                (env_name, d_e, p_e, n_e)
                for env_name, (d_e, p_e, n_e) in env_stats_for_fid.items()
                if d_e >= equivalence_margin and d_e > 0.0 and p_e < alpha
            ]
            if adverse_envs:
                worst_env, worst_d, worst_p, worst_n = max(
                    adverse_envs, key=lambda item: item[1]
                )
                warnings_list.append(
                    f"Exploratory per-environment stability warning for factor {factor_cols[idx]!r}: "
                    f"environment {worst_env!r} shows an adverse perturbation drop "
                    f"(delta_drop={worst_d:+.4f}, p={worst_p:.4g}, n={worst_n}) masked by "
                    f"the cross-environment mean (delta_drop={d_s:+.4f}, "
                    f"verdict={s_verdict})."
                )

    return results, warnings_list
