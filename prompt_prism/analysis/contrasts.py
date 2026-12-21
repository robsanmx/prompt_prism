"""
Contrast extraction, input sanitization, design orthogonality/aliasing verification,
BH-FDR, Rademacher sign-flip randomization, Welch fallback, and noise-floor
decomposition for calibrated attribution audits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from ..design.aliasing import AliasStructure


def _benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    arr = np.asarray(p_values, dtype=float)
    m = int(arr.size)
    if m == 0:
        return []
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            f"Benjamini-Hochberg requires finite p-values (no NaN/inf), got {list(p_values)!r}"
        )
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError(
            f"Benjamini-Hochberg p-values must lie in [0.0, 1.0], got {list(p_values)!r}"
        )
    order = np.argsort(arr)
    ranked = arr[order]
    q_sorted = np.empty(m, dtype=float)
    running_min = 1.0
    for idx in range(m - 1, -1, -1):
        val = float(ranked[idx]) * m / (idx + 1)
        running_min = min(running_min, val)
        q_sorted[idx] = min(1.0, max(0.0, running_min))
    q_out = np.empty(m, dtype=float)
    for pos, orig_idx in enumerate(order):
        q_out[int(orig_idx)] = q_sorted[pos]
    return [float(x) for x in q_out]


def adjust_optional_bh(
    p_values: Sequence[Optional[float]],
    eligible: Optional[Sequence[bool]] = None,
) -> List[Optional[float]]:
    """Apply Benjamini-Hochberg across non-None eligible p-values, preserving indices."""
    out: List[Optional[float]] = [None for _ in p_values]
    valid_pairs: List[Tuple[int, float]] = [
        (idx, float(p_val))
        for idx, p_val in enumerate(p_values)
        if p_val is not None and (eligible is None or eligible[idx])
    ]
    if valid_pairs:
        adjusted = _benjamini_hochberg([p_val for _, p_val in valid_pairs])
        for (idx, _), q_val in zip(valid_pairs, adjusted):
            out[idx] = q_val
    return out


def _exact_unanimous_sign_flip_p(n_eff: int) -> float:
    """Exact two-sided Rademacher sign-flip p-value when all n_eff paired contrasts are identical and non-zero."""
    if n_eff <= 1:
        return 1.0
    if n_eff > 1000:
        return 0.0
    return float(min(1.0, math.ldexp(1.0, 1 - n_eff)))


def _exact_unpaired_separation_p(n0: int, n1: int) -> float:
    """Exact two-sided permutation p-value for completely separated constant unpaired groups."""
    if n0 <= 0 or n1 <= 0:
        return 1.0
    n_total = n0 + n1
    if n_total <= 1000:
        return float(min(1.0, 2.0 / math.comb(n_total, n0)))
    log_comb = math.lgamma(n_total + 1) - math.lgamma(n0 + 1) - math.lgamma(n1 + 1)
    if log_comb > 700.0:
        return 0.0
    return float(min(1.0, 2.0 * math.exp(-log_comb)))


def _welch_satterthwaite_df(v0: float, n0: int, v1: float, n1: int) -> float:
    """Compute Welch-Satterthwaite effective degrees of freedom for unequal-variance two-sample t-tests."""
    total_v = v0 + v1
    if total_v <= 0.0:
        return float(max(1, n0 + n1 - 2))
    denom = 0.0
    if n0 > 1 and v0 > 0.0:
        denom += (v0 * v0) / float(n0 - 1)
    if n1 > 1 and v1 > 0.0:
        denom += (v1 * v1) / float(n1 - 1)
    if denom <= 0.0:
        return float(max(1, n0 + n1 - 2))
    return float(max(1.0, (total_v * total_v) / denom))


def rademacher_sign_flip_p(
    c_vec: npt.NDArray[np.float64],
    observed_delta: float,
    n_sign_flip: int,
    rng: np.random.Generator,
) -> Optional[float]:
    """Two-sided Monte Carlo Rademacher sign-flip randomization p-value for paired contrasts."""
    if n_sign_flip <= 0:
        return None
    n_obs = int(len(c_vec))
    signs = rng.choice((-1.0, 1.0), size=(n_sign_flip, n_obs))
    perm_means = (signs @ c_vec) / float(n_obs)
    tol = 1e-12 * max(1.0, abs(observed_delta))
    return float(
        (1.0 + np.sum(np.abs(perm_means) >= abs(observed_delta) - tol))
        / (n_sign_flip + 1.0)
    )


def _paired_two_sided_p(delta: float, se: float, n_eff: int) -> float:
    """Two-sided paired item-clustered p-value with exact zero-variance Rademacher guard."""
    if se <= 1e-12:
        return 1.0 if abs(delta) <= 1e-12 else _exact_unanimous_sign_flip_p(n_eff)
    return float(2.0 * stats.t.sf(abs(delta / se), df=n_eff - 1))


def prepare_attribution_dataframe(
    data: pd.DataFrame,
    factor_cols: Sequence[str],
    target_col: str,
    sample_col: str,
) -> Tuple[pd.DataFrame, bool, List[str]]:
    """Copy and sanitize sample IDs, binary factor encodings, and numeric target scores."""
    df = data.copy()
    warnings_list: List[str] = []

    has_sample_col = sample_col in df.columns
    if has_sample_col:
        sample_na_mask = df[sample_col].isna()
        if sample_na_mask.any():
            n_sample_na = int(sample_na_mask.sum())
            df = df.loc[~sample_na_mask].copy()
            warnings_list.append(
                f"Dropped {n_sample_na} row(s) with missing (NaN) values in sample_col {sample_col!r}."
            )
        df["_prism_item_id"] = df[sample_col].astype(str)
    else:
        warnings_list.append(
            f"Column {sample_col!r} not found; treating each row as an independent unpaired observation "
            "(item-clustered pairing unavailable)."
        )
        df["_prism_item_id"] = [f"row_{i}" for i in range(len(df))]

    for col in factor_cols:
        if col not in df.columns:
            raise ValueError(f"Factor column {col!r} not found in dataframe")

    na_factor_cols = [col for col in factor_cols if df[col].isna().any()]
    if na_factor_cols:
        na_factor_mask = df[na_factor_cols].isna().any(axis=1)
        n_dropped_factors = int(na_factor_mask.sum())
        df = df.loc[~na_factor_mask].copy()
        warnings_list.append(
            f"Dropped {n_dropped_factors} row(s) with missing (NaN) values in factor column(s) {na_factor_cols}."
        )

    for col in factor_cols:
        if df[col].empty:
            raise ValueError(
                f"Factor column {col!r} has no non-null observations after dropping NaN rows"
            )
        try:
            num_col = pd.to_numeric(df[col], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Factor column {col!r} must be binary ({{0, 1}} or {{-1, +1}}), got non-numeric values"
            ) from exc
        col_arr = num_col.to_numpy(dtype=float)
        if not np.all(np.isfinite(col_arr)):
            raise ValueError(
                f"Factor column {col!r} must be binary ({{0, 1}} or {{-1, +1}}), got non-finite values"
            )
        vals = set(num_col.unique().tolist())
        is_zero_one = vals.issubset({0, 1, 0.0, 1.0})
        is_neg_pos = vals.issubset({-1, 1, -1.0, 1.0})
        if not (is_zero_one or is_neg_pos):
            raise ValueError(
                f"Factor column {col!r} must be binary ({{0, 1}} or {{-1, +1}}), got {sorted(vals)}"
            )
        if is_neg_pos and (-1 in vals or -1.0 in vals):
            df[col] = (num_col.astype(float) > 0).astype(int)
        else:
            df[col] = num_col.astype(int)

    try:
        target_numeric = pd.to_numeric(df[target_col], errors="raise").astype(float)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"target_col {target_col!r} must contain numeric values"
        ) from exc
    inf_mask = np.isinf(target_numeric.to_numpy(dtype=float))
    if inf_mask.any():
        n_inf = int(np.sum(inf_mask))
        target_numeric = target_numeric.mask(inf_mask, np.nan)
        warnings_list.append(
            f"Excluded {n_inf} non-finite (inf/-inf) value(s) in target column {target_col!r}."
        )
    df[target_col] = target_numeric
    if target_numeric.dropna().to_numpy(dtype=float).size == 0:
        raise ValueError(
            f"target_col {target_col!r} contains no finite numeric observations"
        )
    return df, has_sample_col, warnings_list


@dataclass(frozen=True)
class DesignCheckResult:
    """Verified design matrix orthogonality, balance, aliasing, and run-count metadata."""

    n_runs: int
    orthogonality_max_corr: float
    condition_number: float
    design_resolution: Optional[int]
    aliased_2fi_map: Dict[str, Optional[List[str]]]
    warnings: List[str]


def check_design_orthogonality_and_aliasing(
    df_full: pd.DataFrame,
    factor_cols: Sequence[str],
    *,
    alias_structure: Optional[AliasStructure],
    design_resolution: Optional[int],
    strict_orthogonality: bool,
) -> DesignCheckResult:
    """Verify Gram-matrix orthogonality, factor balance, and Resolution <= III aliasing."""
    warnings_list: List[str] = []
    factor_list = list(factor_cols)
    if "run_id" in df_full.columns:
        design_rows = df_full[["run_id"] + factor_list].drop_duplicates()[factor_list]
    elif "arm_id" in df_full.columns:
        design_rows = df_full[["arm_id"] + factor_list].drop_duplicates()[factor_list]
    else:
        design_rows = df_full[factor_list]

    x_design = 2.0 * design_rows.to_numpy(dtype=float) - 1.0
    n_design_rows = int(x_design.shape[0])
    k_factors = len(factor_list)
    gram_mat = (x_design.T @ x_design) / float(max(1, n_design_rows))
    if k_factors > 1:
        off_diag = np.abs(gram_mat - np.diag(np.diag(gram_mat)))
        max_corr = float(np.max(off_diag))
    else:
        max_corr = 0.0
    cond_raw = float(np.linalg.cond(gram_mat))
    cond_num = cond_raw if math.isfinite(cond_raw) else 1e16
    col_means = np.mean(x_design, axis=0)
    max_balance = float(np.max(np.abs(col_means)))

    if max_corr > 1e-9 or max_balance > 1e-9:
        confounded_pairs = [
            f"({factor_list[a]}, {factor_list[b]}): r={gram_mat[a, b]:+.3f}"
            for a in range(k_factors)
            for b in range(a + 1, k_factors)
            if abs(float(gram_mat[a, b])) > 1e-9
        ]
        imbalanced_cols = [
            f"{factor_list[j]} (mean={col_means[j]:+.3f})"
            for j in range(k_factors)
            if abs(float(col_means[j])) > 1e-9
        ]
        detail_parts: List[str] = []
        if confounded_pairs:
            detail_parts.append(
                "confounded pairs=[" + ", ".join(confounded_pairs[:10]) + "]"
            )
        if imbalanced_cols:
            detail_parts.append(
                "imbalanced columns=[" + ", ".join(imbalanced_cols[:10]) + "]"
            )
        ortho_msg = (
            f"Non-orthogonal or imbalanced design matrix detected "
            f"(max_corr={max_corr:.4f}, "
            f"cond(G)={cond_num:.2f}, max_balance={max_balance:.4f}; "
            + "; ".join(detail_parts)
            + "): marginal factor contrasts may leak effects across correlated factors."
        )
        if strict_orthogonality:
            raise ValueError(ortho_msg)
        warnings_list.append(ortho_msg)

    eff_resolution: Optional[int] = (
        int(design_resolution)
        if design_resolution is not None
        else (int(alias_structure.resolution) if alias_structure is not None else None)
    )
    aliased_2fi_map: Dict[str, Optional[List[str]]] = (
        {
            fid: alias_structure.get_aliases_for_term(fid, max_order=2)
            for fid in factor_list
        }
        if alias_structure is not None
        else {fid: None for fid in factor_list}
    )
    aliased_main_summary = [
        f"{fid}={'+'.join(aliases)}"
        for fid, aliases in aliased_2fi_map.items()
        if aliases
    ]
    if (eff_resolution is not None and eff_resolution <= 3) or aliased_main_summary:
        res_label = (
            f"Resolution {eff_resolution}" if eff_resolution is not None else "Aliased"
        )
        alias_detail = (
            f" Aliased main effects: {', '.join(aliased_main_summary[:10])}."
            if aliased_main_summary
            else ""
        )
        warnings_list.append(
            f"{res_label} screening design: main effects are confounded with 2-factor "
            f"interactions.{alias_detail} Treat attribution verdicts as screening candidates "
            "and confirm with a Resolution >= IV/V or fold-over design before deployment."
        )

    n_runs = (
        int(df_full["run_id"].nunique())
        if "run_id" in df_full.columns
        else int(df_full[factor_list].drop_duplicates().shape[0])
    )
    return DesignCheckResult(
        n_runs=n_runs,
        orthogonality_max_corr=max_corr,
        condition_number=cond_num,
        design_resolution=eff_resolution,
        aliased_2fi_map=aliased_2fi_map,
        warnings=warnings_list,
    )


@dataclass
class PrimaryContrastEntry:
    """Item-clustered primary contrast summary for a single factor."""

    factor_id: str
    factor_name: Optional[str]
    mean_level_0: float
    mean_level_1: float
    effect_delta: float
    oriented_effect: float
    se_item_clustered: float
    t_statistic: Optional[float]
    p_value_clustered: float
    p_value_sign_flip: Optional[float]
    ci95_low: float
    ci95_high: float
    n_eff: int
    df_t: float
    c_vec: Optional[npt.NDArray[np.float64]]
    paired_series: Optional[pd.Series]

    def to_diagnostic_fields(self) -> Dict[str, Any]:
        return {
            "factor_id": self.factor_id,
            "factor_name": self.factor_name,
            "mean_level_0": self.mean_level_0,
            "mean_level_1": self.mean_level_1,
            "effect_delta": self.effect_delta,
            "oriented_effect": self.oriented_effect,
            "se_item_clustered": self.se_item_clustered,
            "t_statistic": self.t_statistic,
            "p_value_clustered": self.p_value_clustered,
            "p_value_sign_flip": self.p_value_sign_flip,
            "ci95_low": self.ci95_low,
            "ci95_high": self.ci95_high,
        }


@dataclass
class PrimaryContrastsResult:
    """Aggregated primary-estimand contrast extraction output across all factors."""

    entries: List[PrimaryContrastEntry]
    n_items_min: int
    warnings: List[str]


def extract_primary_contrasts(
    df_full: pd.DataFrame,
    factor_cols: Sequence[str],
    target_col: str,
    *,
    resolved_factor_names: Mapping[str, str],
    sign: float,
    alpha: float,
    n_sign_flip: int,
    rng: np.random.Generator,
    has_sample_col: bool,
    sample_col: str,
) -> PrimaryContrastsResult:
    """Extract paired item-clustered contrasts (with Welch fallback) and sign-flip p-values."""
    entries: List[PrimaryContrastEntry] = []
    warnings_list: List[str] = []
    imbalanced_factors: List[str] = []
    total_imbalanced_pairs = 0
    total_partial_items = 0
    unpaired_fallback_factors: List[str] = []

    df_full_valid = df_full[df_full[target_col].notna()]

    for fid in factor_cols:
        piv = df_full.pivot_table(
            index="_prism_item_id", columns=fid, values=target_col, aggfunc="mean"
        )
        if 0 not in piv.columns or 1 not in piv.columns:
            raise ValueError(
                f"Factor {fid!r} must contain both level 0 and level 1 observations"
            )

        paired = piv[[0, 1]].dropna()
        c_vec: Optional[npt.NDArray[np.float64]]
        paired_series: Optional[pd.Series]
        if len(paired) >= 2:
            counts = df_full_valid.pivot_table(
                index="_prism_item_id",
                columns=fid,
                values=target_col,
                aggfunc="count",
                fill_value=0,
            )
            n_unequal = int(
                (counts.loc[paired.index, 0] != counts.loc[paired.index, 1]).sum()
            )
            n_partial = int(len(counts) - len(paired))
            if n_unequal > 0 or n_partial > 0:
                imbalanced_factors.append(fid)
                total_imbalanced_pairs += n_unequal
                total_partial_items += n_partial

            paired_series = paired[1] - paired[0]
            c_vec = paired_series.to_numpy(dtype=float)
            mean_0 = float(paired[0].mean())
            mean_1 = float(paired[1].mean())
            n_eff = int(len(c_vec))
            delta = float(np.mean(c_vec))
            sd = float(np.std(c_vec, ddof=1))
            se = float(sd / np.sqrt(n_eff))
            df_t = float(n_eff - 1)
            n0_unpaired = 0
            n1_unpaired = 0
        else:
            unpaired_fallback_factors.append(fid)
            g0 = (
                df_full.loc[df_full[fid] == 0, target_col]
                .dropna()
                .to_numpy(dtype=float)
            )
            g1 = (
                df_full.loc[df_full[fid] == 1, target_col]
                .dropna()
                .to_numpy(dtype=float)
            )
            if g0.size == 0 or g1.size == 0:
                raise ValueError(
                    f"Factor {fid!r} must contain finite observations for both level 0 and level 1"
                )
            paired_series = None
            c_vec = None
            mean_0 = float(np.mean(g0))
            mean_1 = float(np.mean(g1))
            delta = mean_1 - mean_0
            n0_unpaired = int(g0.size)
            n1_unpaired = int(g1.size)
            n_eff = int(min(n0_unpaired, n1_unpaired))
            v0 = float(np.var(g0, ddof=1)) / n0_unpaired if n0_unpaired > 1 else 0.0
            v1 = float(np.var(g1, ddof=1)) / n1_unpaired if n1_unpaired > 1 else 0.0
            se = float(np.sqrt(v0 + v1))
            df_t = _welch_satterthwaite_df(v0, n0_unpaired, v1, n1_unpaired)

        if se <= 1e-12:
            ci_low = delta
            ci_high = delta
            if abs(delta) > 1e-12:
                t_stat: Optional[float] = None
                if c_vec is not None and len(c_vec) >= 2:
                    p_exact = _exact_unanimous_sign_flip_p(n_eff)
                    p_clust = p_exact
                    p_flip: Optional[float] = p_exact if n_sign_flip > 0 else None
                else:
                    p_clust = _exact_unpaired_separation_p(n0_unpaired, n1_unpaired)
                    p_flip = None
            else:
                t_stat = 0.0
                p_clust = 1.0
                p_flip = 1.0 if (c_vec is not None and n_sign_flip > 0) else None
        else:
            t_stat = float(delta / se)
            p_clust = float(2.0 * stats.t.sf(abs(t_stat), df=df_t))
            t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_t))
            ci_low = float(delta - t_crit * se)
            ci_high = float(delta + t_crit * se)
            p_flip = (
                rademacher_sign_flip_p(c_vec, delta, n_sign_flip, rng)
                if c_vec is not None
                else None
            )

        entries.append(
            PrimaryContrastEntry(
                factor_id=fid,
                factor_name=resolved_factor_names.get(fid),
                mean_level_0=mean_0,
                mean_level_1=mean_1,
                effect_delta=delta,
                oriented_effect=sign * delta,
                se_item_clustered=se,
                t_statistic=t_stat,
                p_value_clustered=p_clust,
                p_value_sign_flip=p_flip,
                ci95_low=ci_low,
                ci95_high=ci_high,
                n_eff=n_eff,
                df_t=df_t,
                c_vec=c_vec,
                paired_series=paired_series,
            )
        )

    if imbalanced_factors:
        warnings_list.append(
            f"Imbalanced per-item run counts across level 0 vs. level 1 detected for factor(s) "
            f"{imbalanced_factors} ({total_imbalanced_pairs} imbalanced paired item-factor cell(s), "
            f"{total_partial_items} partially observed item-factor cell(s)): missing/failed trials "
            "can break design orthogonality and leak active factor effects across contrasts."
        )
    if has_sample_col and unpaired_fallback_factors:
        warnings_list.append(
            f"Factor(s) {unpaired_fallback_factors} have fewer than 2 paired items despite "
            f"sample_col {sample_col!r} being present; falling back to unpaired Welch t-test "
            "(item-clustered pairing unavailable)."
        )

    n_items_min = int(min(e.n_eff for e in entries)) if entries else 0
    return PrimaryContrastsResult(
        entries=entries, n_items_min=n_items_min, warnings=warnings_list
    )


def check_small_n_and_flip_warnings(
    n_items_min: int,
    n_factors: int,
    *,
    alpha: float,
    n_sign_flip: int,
    small_n_threshold: int,
    has_small_n_targeted: bool,
) -> Tuple[bool, List[str]]:
    """Evaluate small-N discrete-skewness and low sign-flip resolution warnings."""
    warnings_list: List[str] = []
    small_n_warn = n_items_min < small_n_threshold
    if small_n_warn:
        suffix = (
            "verify p (Flip) randomization bounds or collect >=100 items."
            if n_sign_flip > 0
            else "re-run with n_sign_flip >= 1000 for randomization bounds or collect >=100 items."
        )
        warnings_list.append(
            f"Small paired item count (N={n_items_min} < {small_n_threshold}): asymptotic item-clustered t-tests can exhibit "
            f"mild discrete-skewness inflation; {suffix}"
        )
    min_rec_flips = int(math.ceil(10.0 * n_factors / alpha))
    if 0 < n_sign_flip < min_rec_flips and (small_n_warn or has_small_n_targeted):
        warnings_list.append(
            f"Low sign-flip resolution for BH-adjusted small-N gating: n_sign_flip={n_sign_flip} < "
            f"{min_rec_flips} (= ceil(10 * {n_factors} / {alpha:g})); "
            f"increase n_sign_flip >= {min_rec_flips} for finer BH randomization p-values."
        )
    return small_n_warn, warnings_list


@dataclass(frozen=True)
class NoiseFloorData:
    """Noise-floor variance decomposition components."""

    n_items: int
    rms_observed: float
    rms_item_noise: float
    rms_signal_corrected: float
    noise_variance_share_pct: float
    small_sample_warning: bool


def compute_noise_floor(
    entries: Sequence[PrimaryContrastEntry],
    n_items_min: int,
    small_n_warn: bool,
) -> NoiseFloorData:
    """Decompose observed main-effect RMS into expected item-sampling noise vs. signal."""
    obs_sq = [e.effect_delta**2 for e in entries]
    noise_var = [e.se_item_clustered**2 for e in entries]
    rms_obs_sq = float(np.mean(obs_sq))
    rms_noise_sq = float(np.mean(noise_var))
    rms_sig_sq = max(0.0, rms_obs_sq - rms_noise_sq)
    noise_share = (
        float(min(100.0, (rms_noise_sq / rms_obs_sq) * 100.0))
        if rms_obs_sq > 1e-15
        else 0.0
    )
    return NoiseFloorData(
        n_items=n_items_min,
        rms_observed=float(np.sqrt(rms_obs_sq)),
        rms_item_noise=float(np.sqrt(rms_noise_sq)),
        rms_signal_corrected=float(np.sqrt(rms_sig_sq)),
        noise_variance_share_pct=noise_share,
        small_sample_warning=small_n_warn,
    )
