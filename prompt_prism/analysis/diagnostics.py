"""
PromptPrism Calibrated Attribution, Item-Sampling Noise-Floor, and Token-Pruning Diagnostics.

Grounded in the 1,033-cube retrospective empirical-null calibration audit and 501,300-call
prospective Real-v4 study:
- Uses contrast-specific item-clustered t-tests (`df = N - 1`, exact-null zero-variance contrasts -> p = 1.0,
  unanimous non-zero zero-variance paired contrasts -> exact Rademacher p = 2^(1 - N))
  rather than pooled fixed-block RCBD ANOVA (which inflates global BH FDR to 18.4% under
  heterogeneous contrast variance).
- Adds optional Rademacher sign-flip randomization checks (recommended whenever N < 100).
- Decomposes observed main-effect RMS into expected item-sampling noise vs. noise-corrected signal.
- Uses paired Two-One-Sided-Tests (TOST) against an explicit practical equivalence margin —
  using exact deterministic Gaffke (2005) / Vlassis-Thomas (2026) bounded-mean inference on
  `[0, 1]` scores (reducing to Clopper-Pearson on binary flips) and Student/Welch `t`-tests
  with fail-closed zero-variance conservatism on unbounded metrics — so factors are marked
  `SAFE_TO_PRUNE` only when statistically negligible, separating true bloat from underpowered
  `INCONCLUSIVE` factors.
"""

from __future__ import annotations

import ast
import json
import math
from typing import (
    Any,
    Collection,
    Dict,
    FrozenSet,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from scipy import stats

from ..core.schema import CoverageSpec, validate_schema_version
from ..core.verdicts import PRUNING_VERDICTS as _PRUNING_VERDICTS
from ..core.verdicts import PruningVerdict as PruningVerdict
from ..core.verdicts import normalize_verdict as normalize_verdict
from ..design.aliasing import AliasStructure
from ._bounded_bounds import gaffke_p_upper, gaffke_ucb, min_bounded_items_for_margin

PRUNING_VERDICTS: FrozenSet[str] = _PRUNING_VERDICTS

VALID_COVERAGE_SOURCES: Tuple[str, ...] = (
    "synthetic",
    "human",
    "log",
    "mixed",
    "none",
)


class CalibratedFactorDiagnostic(BaseModel):
    """Per-factor calibrated item-clustered attribution and TOST token-pruning diagnostic."""

    factor_id: str
    factor_name: Optional[str] = None
    mean_level_0: float
    mean_level_1: float
    effect_delta: float
    oriented_effect: float
    se_item_clustered: float
    t_statistic: Optional[float] = None
    p_value_clustered: float
    q_value_bh: float
    p_value_sign_flip: Optional[float] = None
    q_value_bh_sign_flip: Optional[float] = None
    ci95_low: float
    ci95_high: float
    tost_p_value: float
    pruning_verdict: str  # KEEP | KEEP_TARGETED | REMOVE_HARMFUL | CONFLICT_REVIEW | UNTESTED | SAFE_TO_PRUNE | INCONCLUSIVE
    token_cost: Optional[int] = None
    n_targeted: Optional[int] = None
    delta_targeted: Optional[float] = None
    oriented_effect_targeted: Optional[float] = None
    se_targeted: Optional[float] = None
    ci95_low_targeted: Optional[float] = None
    ci95_high_targeted: Optional[float] = None
    p_value_targeted: Optional[float] = None
    q_value_bh_targeted: Optional[float] = None
    p_value_sign_flip_targeted: Optional[float] = None
    q_value_bh_sign_flip_targeted: Optional[float] = None
    p_noninferiority_targeted: Optional[float] = None
    coverage_source: str = "none"
    stability_drop_delta: Optional[float] = None
    se_stability_drop: Optional[float] = None
    p_value_stability_drop: Optional[float] = None
    q_value_bh_stability_drop: Optional[float] = None
    stability_verdict: Optional[str] = None  # STABILIZING | FRAGILE | NEUTRAL | None
    aliased_2fi: Optional[List[str]] = None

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
    targeted_margin: Optional[float] = None
    min_targeted_items: Optional[int] = None
    baseline_only_full_set: bool = False
    inference_method: str = "item_clustered_contrast_t_test_with_bh_and_tost"
    n_items: int
    n_runs: int
    noise_floor: NoiseFloorSummary
    factors: List[CalibratedFactorDiagnostic] = Field(default_factory=list)
    estimated_prunable_tokens: Optional[int] = None
    test_set_sha256: Optional[str] = None
    coverage_source: str = "none"
    split: Optional[str] = None
    evidence_tier: str = "predicted"
    judge_scored_fraction: Optional[float] = None
    generator_model_id: Optional[str] = None
    model_id: Optional[str] = None
    bounded_unit_interval_inferred: bool = False
    f_t_overlap_count: int = 0
    f_t_overlap_fraction: float = 0.0
    design_orthogonality_max_corr: Optional[float] = None
    design_condition_number: Optional[float] = None
    design_resolution: Optional[int] = None
    joint_pruning_upper_bound: Optional[float] = None
    recommended_prune_factors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        validate_schema_version(value, (2, 3), "CalibratedAttributionAudit")
        return value

    def to_markdown(self) -> str:
        direction = "maximize" if self.maximize else "minimize"
        has_coverage_cols = self.coverage_source != "none" or any(
            f.n_targeted is not None for f in self.factors
        )
        has_stability_cols = any(
            f.stability_drop_delta is not None for f in self.factors
        )
        items_note = (
            " (baseline items only; targeted items evaluated separately)"
            if self.baseline_only_full_set
            else ""
        )
        ci_pct = (1.0 - self.alpha) * 100.0
        ci_pct_str = (
            f"{int(round(ci_pct))}"
            if abs(ci_pct - round(ci_pct)) < 1e-9
            else f"{ci_pct:g}"
        )
        ci_hdr = f"{ci_pct_str}% Interval"

        lines = [
            f"# PromptPrism Calibrated Attribution & Token-Pruning Audit (`{self.target_metric}`)",
            "",
            f"- **Optimization Direction:** `{direction}`",
            f"- **Primary Inference:** Contrast-specific item-clustered `t`-test + Benjamini-Hochberg FDR (`alpha={self.alpha}`)",
            f"- **Pruning Gate:** TOST practical equivalence (`|delta| < {self.equivalence_margin:.4f}`)",
        ]
        if has_coverage_cols and self.targeted_margin is not None:
            min_t_str = (
                f", `min_targeted_items={self.min_targeted_items}`"
                if self.min_targeted_items is not None
                else ""
            )
            lines.append(
                f"- **Targeted Coverage Gate:** One-sided non-inferiority (`oriented_delta_T < {self.targeted_margin:.4f}`{min_t_str}, source=`{self.coverage_source}`)"
            )
        lines.extend(
            [
                f"- **Paired Benchmark Items (`N`):** `{self.n_items}` across `{self.n_runs}` experimental runs{items_note}",
                f"- **Main-Effect Noise Floor:** `RMS_obs={self.noise_floor.rms_observed:.4f}`, "
                f"`RMS_noise={self.noise_floor.rms_item_noise:.4f}`, "
                f"`RMS_signal_corr={self.noise_floor.rms_signal_corrected:.4f}` "
                f"(item noise accounts for **{self.noise_floor.noise_variance_share_pct:.1f}%** of observed variance)",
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
        for w in self.warnings:
            lines.append(f"- **Warning:** {w}")

        extra_hdr = " Δ Drop | Stab. Verdict |" if has_stability_cols else ""
        extra_sep = ":---:|:---|" if has_stability_cols else ""
        if has_coverage_cols:
            lines.extend(
                [
                    "",
                    f"| Factor | Lvl 0 | Lvl 1 | Δ (L1-L0) | SE (Clust.) | {ci_hdr} | p (Clust.) | q (BH) | p (Flip) | TOST p | Covered N | Δ targeted | q (T) | NI p (T) |{extra_hdr} Verdict | Tokens |",
                    f"|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|{extra_sep}:---|:---:|",
                ]
            )
        else:
            lines.extend(
                [
                    "",
                    f"| Factor | Lvl 0 | Lvl 1 | Δ (L1-L0) | SE (Clust.) | {ci_hdr} | p (Clust.) | q (BH) | p (Flip) | TOST p |{extra_hdr} Verdict | Tokens |",
                    f"|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|{extra_sep}:---|:---:|",
                ]
            )

        for f in self.factors:
            display_label = f.factor_name if f.factor_name else f.factor_id
            flip_str = (
                f"{f.p_value_sign_flip:.4g}" if f.p_value_sign_flip is not None else "-"
            )
            tok_str = str(f.token_cost) if f.token_cost is not None else "-"
            stab_cells = ""
            if has_stability_cols:
                sd_str = (
                    f"{f.stability_drop_delta:+.4f}"
                    if f.stability_drop_delta is not None
                    else "-"
                )
                sv_str = f"`{f.stability_verdict}`" if f.stability_verdict else "-"
                stab_cells = f" {sd_str} | {sv_str} |"
            if has_coverage_cols:
                cov_n_str = str(f.n_targeted) if f.n_targeted is not None else "0"
                delta_t_str = (
                    f"{f.delta_targeted:+.4f}" if f.delta_targeted is not None else "-"
                )
                q_t_str = (
                    f"{f.q_value_bh_targeted:.4g}"
                    if f.q_value_bh_targeted is not None
                    else "-"
                )
                ni_t_str = (
                    f"{f.p_noninferiority_targeted:.4g}"
                    if f.p_noninferiority_targeted is not None
                    else "-"
                )
                lines.append(
                    f"| **{display_label}** | {f.mean_level_0:.4f} | {f.mean_level_1:.4f} | "
                    f"{f.effect_delta:+.4f} | {f.se_item_clustered:.4f} | "
                    f"[{f.ci95_low:+.4f}, {f.ci95_high:+.4f}] | "
                    f"{f.p_value_clustered:.4g} | {f.q_value_bh:.4g} | {flip_str} | "
                    f"{f.tost_p_value:.4g} | {cov_n_str} | {delta_t_str} | {q_t_str} | {ni_t_str} |{stab_cells} "
                    f"`{f.pruning_verdict}` | {tok_str} |"
                )
            else:
                lines.append(
                    f"| **{display_label}** | {f.mean_level_0:.4f} | {f.mean_level_1:.4f} | "
                    f"{f.effect_delta:+.4f} | {f.se_item_clustered:.4f} | "
                    f"[{f.ci95_low:+.4f}, {f.ci95_high:+.4f}] | "
                    f"{f.p_value_clustered:.4g} | {f.q_value_bh:.4g} | {flip_str} | "
                    f"{f.tost_p_value:.4g} |{stab_cells} `{f.pruning_verdict}` | {tok_str} |"
                )

        is_confirmation = (
            self.split is not None and self.split.strip().lower() == "confirmation"
        ) or "confirmation" in self.evidence_tier.lower()
        if is_confirmation:
            footer_note = (
                f"> **Evidence Tier:** `{self.evidence_tier}` (confirmation-split diagnostic on evaluated "
                "confirmation items; do not iteratively tune or prune further on this split — issue a "
                "hashed `OperatingEnvelopeSpec` certificate before claiming perturbation stability)."
            )
        else:
            footer_note = (
                f"> **Evidence Tier:** `{self.evidence_tier}` (attribution diagnostic on evaluated items only; "
                "validate any pruned or selected prompt on untouched confirmation items and issue a "
                "hashed `OperatingEnvelopeSpec` certificate before claiming perturbation stability)."
            )
        lines.extend(["", footer_note])
        return "\n".join(lines)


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
        val = ranked[idx] * m / (idx + 1)
        running_min = min(running_min, val)
        q_sorted[idx] = min(1.0, max(0.0, running_min))
    q_out = np.empty(m, dtype=float)
    for pos, orig_idx in enumerate(order):
        q_out[orig_idx] = q_sorted[pos]
    return [float(x) for x in q_out]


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


def _normalize_id_collection(
    values: Optional[Collection[Any]], *, param_name: str
) -> Set[str]:
    """Normalize a collection of sample IDs into a set of strings, rejecting bare str/bytes."""
    if values is None:
        return set()
    if isinstance(values, (str, bytes)):
        raise TypeError(
            f"{param_name} must be a collection of sample IDs, not a bare {type(values).__name__}: {values!r}"
        )
    return {str(v) for v in values}


def _parse_targets_factors_cell(val: Any) -> List[str]:
    """Parse one cell of a `targets_factors` column into a list of factor IDs/names."""
    if val is None:
        return []
    if isinstance(val, (list, tuple, set, np.ndarray)):
        out: List[str] = []
        for item in val:
            if item is None:
                continue
            s = str(item).strip()
            if s:
                out.append(s)
        return out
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
) -> Tuple[Dict[str, Set[str]], Set[str]]:
    """Build factor_id -> set(sample_ids) map from a `targets_factors` dataframe column."""
    factor_set = {str(f) for f in factor_cols}
    cov_map: Dict[str, Set[str]] = {str(f): set() for f in factor_cols}
    unknown_tags: Set[str] = set()

    for item_id, raw_val in zip(df["_prism_item_id"], df[col_name]):
        tags = _parse_targets_factors_cell(raw_val)
        for tag in tags:
            if tag in factor_set:
                cov_map[tag].add(str(item_id))
            else:
                unknown_tags.add(tag)

    return cov_map, unknown_tags


def _compute_targeted_stats(
    df: pd.DataFrame,
    fid: str,
    target_col: str,
    covered_ids: Set[str],
    *,
    sign: float,
    alpha: float,
    targeted_margin: float,
    n_sign_flip: int,
    rng: np.random.Generator,
    bounded_unit_interval: bool,
    use_gaffke: bool = False,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compute item-clustered targeted contrast stats and one-sided non-inferiority test on covered items."""
    empty_res: Dict[str, Any] = {
        "n_targeted": 0,
        "delta_targeted": None,
        "oriented_effect_targeted": None,
        "se_targeted": None,
        "ci95_low_targeted": None,
        "ci95_high_targeted": None,
        "p_value_targeted": None,
        "p_value_sign_flip_targeted": None,
        "p_noninferiority_targeted": None,
    }
    if not covered_ids:
        return empty_res

    sub = df[df["_prism_item_id"].isin(covered_ids)]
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
    delta_t = float(np.mean(c_vec))
    oriented_t = float(sign * delta_t)

    if n_t < 2:
        return {
            **empty_res,
            "n_targeted": n_t,
            "delta_targeted": delta_t,
            "oriented_effect_targeted": oriented_t,
        }

    sd_t = float(np.std(c_vec, ddof=1))
    se_t = float(sd_t / np.sqrt(n_t))
    df_t = n_t - 1

    if se_t <= 1e-12:
        ci_low_t = delta_t
        ci_high_t = delta_t
        if abs(delta_t) <= 1e-12:
            p_t = 1.0
            p_flip_t = 1.0 if n_sign_flip > 0 else None
        else:
            p_exact = _exact_unanimous_sign_flip_p(n_t)
            p_t = p_exact
            p_flip_t = p_exact if n_sign_flip > 0 else None
        if use_gaffke:
            p_ni_t = gaffke_p_upper(
                sign * c_vec,
                targeted_margin,
                upper=1.0,
                seed=seed,
            )
        else:
            # Unbounded or explicit student_t zero-variance fails closed to 1.0
            p_ni_t = 1.0
    else:
        t_stat_t = float(delta_t / se_t)
        p_t = float(2.0 * stats.t.sf(abs(t_stat_t), df=df_t))
        t_crit_t = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_t))
        ci_low_t = float(delta_t - t_crit_t * se_t)
        ci_high_t = float(delta_t + t_crit_t * se_t)

        # One-sided non-inferiority of removing clause at level alpha:
        # H0: oriented_t >= targeted_margin (removing loses >= margin)
        # H1: oriented_t < targeted_margin (removing loses < margin)
        if use_gaffke:
            p_ni_t = gaffke_p_upper(
                sign * c_vec,
                targeted_margin,
                upper=1.0,
                seed=seed,
            )
        else:
            t_ni_t = (targeted_margin - oriented_t) / se_t
            p_ni_t = float(stats.t.sf(t_ni_t, df=df_t))

        if n_sign_flip > 0:
            signs = rng.choice((-1.0, 1.0), size=(n_sign_flip, n_t))
            perm_means = (signs @ c_vec) / float(n_t)
            tol_t = 1e-12 * max(1.0, abs(delta_t))
            p_flip_t = float(
                (1.0 + np.sum(np.abs(perm_means) >= abs(delta_t) - tol_t))
                / (n_sign_flip + 1.0)
            )
        else:
            p_flip_t = None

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


def run_calibrated_attribution_audit(
    data: pd.DataFrame,
    factor_cols: Sequence[str],
    target_col: str,
    *,
    sample_col: str = "sample_id",
    alpha: float = 0.05,
    maximize: bool = True,
    equivalence_margin: float = 0.01,
    token_costs: Optional[Mapping[str, int]] = None,
    n_sign_flip: int = 2000,
    seed: int = 42,
    coverage: Optional[Mapping[str, Collection[str]]] = None,
    coverage_spec: Optional[CoverageSpec] = None,
    baseline_sample_ids: Optional[Collection[str]] = None,
    min_targeted_items: int = 40,
    targeted_margin: Optional[float] = None,
    coverage_source: Optional[str] = None,
    test_set_sha256: Optional[str] = None,
    judge_scored_fraction: Optional[float] = None,
    generator_model_id: Optional[str] = None,
    model_id: Optional[str] = None,
    env_col: Optional[str] = None,
    ref_env: str = "ref",
    factor_name_map: Optional[Mapping[str, str]] = None,
    bounded_unit_interval: Optional[bool] = False,
    split: Optional[str] = None,
    tost_method: Literal["auto", "gaffke", "student_t"] = "auto",
    overlap_policy: Literal["warn", "exclude_targeted", "error"] = "error",
    alias_structure: Optional[AliasStructure] = None,
    design_resolution: Optional[int] = None,
    strict_orthogonality: bool = True,
    require_sign_flip_small_n: bool = True,
    small_n_threshold: int = 100,
    max_cumulative_pruning_loss: Optional[Union[float, Literal["auto"]]] = "auto",
) -> CalibratedAttributionAudit:
    """Run PromptPrism calibrated item-clustered attribution, noise-floor, TOST pruning, and coverage-gate audit."""
    if not factor_cols:
        raise ValueError("factor_cols cannot be empty")
    if target_col not in data.columns:
        raise ValueError(f"target_col {target_col!r} not found in dataframe")
    if not math.isfinite(alpha) or not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must lie in (0, 0.5), got {alpha}")
    if not math.isfinite(equivalence_margin) or equivalence_margin <= 0.0:
        raise ValueError(f"equivalence_margin must be > 0, got {equivalence_margin}")
    if min_targeted_items < 1:
        raise ValueError(f"min_targeted_items must be >= 1, got {min_targeted_items}")
    if targeted_margin is not None and (
        not math.isfinite(targeted_margin) or targeted_margin <= 0.0
    ):
        raise ValueError(f"targeted_margin must be > 0, got {targeted_margin}")
    if tost_method not in ("auto", "gaffke", "student_t"):
        raise ValueError(
            f"tost_method must be one of ('auto', 'gaffke', 'student_t'), got {tost_method!r}"
        )
    if overlap_policy not in ("warn", "exclude_targeted", "error"):
        raise ValueError(
            f"overlap_policy must be one of ('warn', 'exclude_targeted', 'error'), got {overlap_policy!r}"
        )
    if small_n_threshold < 1:
        raise ValueError(f"small_n_threshold must be >= 1, got {small_n_threshold}")
    if design_resolution is not None and design_resolution < 1:
        raise ValueError(f"design_resolution must be >= 1, got {design_resolution}")
    eff_max_cumulative_loss: Optional[float]
    if max_cumulative_pruning_loss is None:
        eff_max_cumulative_loss = None
    elif max_cumulative_pruning_loss == "auto":
        eff_max_cumulative_loss = float(equivalence_margin)
    elif isinstance(max_cumulative_pruning_loss, bool) or not isinstance(
        max_cumulative_pruning_loss, (int, float)
    ):
        raise ValueError(
            "max_cumulative_pruning_loss must be None, 'auto', or a finite float > 0, "
            f"got {max_cumulative_pruning_loss!r}"
        )
    else:
        eff_max_cumulative_loss = float(max_cumulative_pruning_loss)
        if not math.isfinite(eff_max_cumulative_loss) or eff_max_cumulative_loss <= 0.0:
            raise ValueError(
                f"max_cumulative_pruning_loss must be a finite float > 0, got {max_cumulative_pruning_loss}"
            )

    factor_cols_str = [str(c) for c in factor_cols]
    factor_col_set = set(factor_cols_str)

    # Unpack optional CoverageSpec defaults (explicit kwargs take precedence)
    eff_coverage_arg = coverage
    eff_baseline_arg = baseline_sample_ids
    eff_cov_source_arg = coverage_source
    eff_test_set_sha = test_set_sha256
    eff_judge_frac = judge_scored_fraction
    eff_gen_model = generator_model_id
    eff_split = split
    resolved_factor_names: Dict[str, str] = {}

    if coverage_spec is not None:
        if not isinstance(coverage_spec, CoverageSpec):
            raise TypeError(
                f"coverage_spec must be a CoverageSpec instance, got {type(coverage_spec).__name__}"
            )
        validate_schema_version(
            coverage_spec.schema_version,
            expected_major=1,
            artifact_name="CoverageSpec",
        )
        if coverage_spec.factor_id_to_name:
            for fid, fname in coverage_spec.factor_id_to_name.items():
                resolved_factor_names[str(fid)] = str(fname)
        if eff_coverage_arg is None:
            alias_to_col: Dict[str, str] = {col: col for col in factor_cols_str}
            for fid, fname in coverage_spec.factor_id_to_name.items():
                fid_s, fname_s = str(fid), str(fname)
                if fid_s in factor_col_set and fname_s not in factor_col_set:
                    alias_to_col[fname_s] = fid_s
                elif fname_s in factor_col_set and fid_s not in factor_col_set:
                    alias_to_col[fid_s] = fname_s
            mapped_spec_cov: Dict[str, Set[str]] = {}
            for raw_k, sids in coverage_spec.coverage_sets().items():
                target_k = alias_to_col.get(str(raw_k), str(raw_k))
                mapped_spec_cov.setdefault(target_k, set()).update(sids)
            eff_coverage_arg = mapped_spec_cov
        if eff_baseline_arg is None and coverage_spec.baseline_sample_ids is not None:
            eff_baseline_arg = coverage_spec.baseline_sample_ids
        if eff_cov_source_arg is None and coverage_spec.source is not None:
            eff_cov_source_arg = coverage_spec.source
        if eff_test_set_sha is None and coverage_spec.test_set_sha256 is not None:
            eff_test_set_sha = coverage_spec.test_set_sha256
        if eff_judge_frac is None and coverage_spec.judge_scored_fraction is not None:
            eff_judge_frac = coverage_spec.judge_scored_fraction
        if eff_gen_model is None and coverage_spec.generator_model_id is not None:
            eff_gen_model = coverage_spec.generator_model_id
        if eff_split is None and coverage_spec.split is not None:
            eff_split = coverage_spec.split

    if factor_name_map is not None:
        for fid, fname in factor_name_map.items():
            resolved_factor_names[str(fid)] = str(fname)

    if (
        eff_cov_source_arg is not None
        and eff_cov_source_arg not in VALID_COVERAGE_SOURCES
    ):
        raise ValueError(
            f"coverage_source must be one of {VALID_COVERAGE_SOURCES}, got {eff_cov_source_arg!r}"
        )
    if eff_judge_frac is not None and (
        not math.isfinite(eff_judge_frac) or not (0.0 <= eff_judge_frac <= 1.0)
    ):
        raise ValueError(
            f"judge_scored_fraction must lie in [0.0, 1.0], got {eff_judge_frac}"
        )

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

    for col in factor_cols_str:
        if col not in df.columns:
            raise ValueError(f"Factor column {col!r} not found in dataframe")

    na_factor_cols = [col for col in factor_cols_str if df[col].isna().any()]
    if na_factor_cols:
        na_factor_mask = df[na_factor_cols].isna().any(axis=1)
        n_dropped_factors = int(na_factor_mask.sum())
        df = df.loc[~na_factor_mask].copy()
        warnings_list.append(
            f"Dropped {n_dropped_factors} row(s) with missing (NaN) values in factor column(s) {na_factor_cols}."
        )

    for col in factor_cols_str:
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

    # Filter non-finite (inf/-inf) values in target_col before any statistics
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
    finite_targets = target_numeric.dropna().to_numpy(dtype=float)
    if finite_targets.size == 0:
        raise ValueError(
            f"target_col {target_col!r} contains no finite numeric observations"
        )

    # Resolve coverage map from explicit argument, CoverageSpec, or dataframe `targets_factors` column
    coverage_map: Optional[Dict[str, Set[str]]] = None
    if eff_coverage_arg is not None:
        normalized_cov = {str(k): v for k, v in eff_coverage_arg.items()}
        raw_cov_keys = set(normalized_cov.keys())
        matched_keys = raw_cov_keys & factor_col_set
        unmatched_keys = sorted(raw_cov_keys - factor_col_set)
        if raw_cov_keys and not matched_keys:
            raise ValueError(
                f"Coverage map keys {sorted(raw_cov_keys)} do not match any factor_cols "
                f"{factor_cols_str}. Check factor ID vs. factor name consistency."
            )
        if unmatched_keys:
            warnings_list.append(
                f"Coverage map contains keys not in factor_cols (ignored): {unmatched_keys}."
            )
        coverage_map = {
            fid: _normalize_id_collection(
                normalized_cov.get(fid), param_name=f"coverage[{fid!r}]"
            )
            for fid in factor_cols_str
        }
    elif "targets_factors" in df.columns:
        coverage_map, unknown_tags = _extract_coverage_from_column(
            df, factor_cols_str, col_name="targets_factors"
        )
        if unknown_tags:
            warnings_list.append(
                f"Column 'targets_factors' contains tags not in factor_cols (ignored): {sorted(unknown_tags)}."
            )

    has_coverage = coverage_map is not None
    eff_coverage_source = (
        eff_cov_source_arg
        if eff_cov_source_arg is not None
        else ("human" if has_coverage else "none")
    )
    eff_targeted_margin: Optional[float] = (
        float(targeted_margin)
        if targeted_margin is not None
        else (max(2.0 * equivalence_margin, 0.08) if has_coverage else None)
    )
    eff_min_targeted: Optional[int] = min_targeted_items if has_coverage else None
    evidence_tier = (
        "predicted (synthetic tests)"
        if eff_coverage_source in {"synthetic", "mixed"}
        else "predicted"
    )

    if not has_coverage:
        warnings_list.append(
            "No coverage map provided: SAFE_TO_PRUNE does not imply the clause was exercised."
        )

    if (
        eff_gen_model
        and model_id
        and eff_gen_model.strip().lower() == model_id.strip().lower()
    ):
        warnings_list.append(
            f"Generator model ({eff_gen_model!r}) equals model under test ({model_id!r}): "
            "synthetic checks may share model-specific blind spots."
        )

    baseline_id_set: Optional[Set[str]] = None
    if eff_baseline_arg is not None:
        baseline_id_set = _normalize_id_collection(
            eff_baseline_arg, param_name="baseline_sample_ids"
        )

    # Optional stability-aware perturbation decomposition when `env_col` is supplied
    df_all_envs: Optional[pd.DataFrame] = None
    has_pert_envs = False
    if env_col is not None:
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
        df = df.loc[ref_mask].copy()
        if not pert_mask.any():
            warnings_list.append(
                f"Column {env_col!r} contains only reference environment {ref_env!r} rows "
                "(no perturbation environments found); stability-drop attribution skipped."
            )
        else:
            has_pert_envs = True

    # Separate baseline-only primary estimand F when baseline_sample_ids is provided
    if baseline_id_set is not None:
        df_full = df[df["_prism_item_id"].isin(baseline_id_set)]
        if df_full.empty:
            raise ValueError("baseline_sample_ids matched no rows in dataframe")
        baseline_only_full_set = True
    else:
        df_full = df
        baseline_only_full_set = False

    # F/T overlap guard when coverage map is present
    f_t_overlap_count = 0
    f_t_overlap_fraction = 0.0
    if has_coverage and coverage_map is not None:
        all_targeted_ids: Set[str] = (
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
                f_t_overlap_count = 0
                f_t_overlap_fraction = 0.0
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

    pert_drop_df: Optional[pd.DataFrame] = None
    if df_all_envs is not None and has_pert_envs:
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
        if scope_ref_mask.any() and scope_pert_mask.any():
            sign_s = 1.0 if maximize else -1.0
            key_cols = (
                ["run_id", "_prism_item_id"] + factor_cols_str
                if "run_id" in df_env_scope.columns
                else ["_prism_item_id"] + factor_cols_str
            )
            ref_agg = (
                df_env_scope.loc[scope_ref_mask]
                .groupby(key_cols, as_index=False)[target_col]
                .mean()
                .rename(columns={target_col: "_ref_score"})
            )
            pert_agg = (
                df_env_scope.loc[scope_pert_mask]
                .groupby(key_cols + ["_prism_env_id"], as_index=False)[target_col]
                .mean()
                .rename(columns={target_col: "_pert_score"})
            )
            merged_env = pd.merge(ref_agg, pert_agg, on=key_cols, how="inner")
            merged_env = merged_env.dropna(subset=["_ref_score", "_pert_score"])
            if not merged_env.empty:
                merged_env["_stab_drop"] = sign_s * (
                    merged_env["_ref_score"] - merged_env["_pert_score"]
                )
                pert_drop_df = merged_env
        elif baseline_id_set is not None:
            warnings_list.append(
                f"No paired perturbation rows found within baseline_sample_ids for env_col {env_col!r}; "
                "stability-drop attribution skipped."
            )

    ref_finite_targets = df[target_col].dropna().to_numpy(dtype=float)
    if ref_finite_targets.size == 0:
        raise ValueError(
            f"target_col {target_col!r} contains no finite numeric observations"
        )
    bounded_unit_interval_inferred = False
    if bounded_unit_interval is not None:
        is_bounded_unit = bool(bounded_unit_interval)
    else:
        is_bounded_unit = bool(
            float(np.min(ref_finite_targets)) >= 0.0
            and float(np.max(ref_finite_targets)) <= 1.0
        )
        if is_bounded_unit:
            bounded_unit_interval_inferred = True
            warnings_list.append(
                "Auto-inferred bounded_unit_interval=True from observed score range [0, 1]; "
                "pass bounded_unit_interval=True/False explicitly (or set Metric.bounded_unit_interval) "
                "to avoid misclassifying unbounded metrics whose sample happens to lie in [0, 1]."
            )

    # Design orthogonality, balance & aliasing verification
    if "run_id" in df_full.columns:
        design_rows = df_full[["run_id"] + factor_cols_str].drop_duplicates()[
            factor_cols_str
        ]
    elif "arm_id" in df_full.columns:
        design_rows = df_full[["arm_id"] + factor_cols_str].drop_duplicates()[
            factor_cols_str
        ]
    else:
        design_rows = df_full[factor_cols_str]
    x_design = 2.0 * design_rows.to_numpy(dtype=float) - 1.0
    n_design_rows = int(x_design.shape[0])
    k_factors = len(factor_cols_str)
    gram_mat = (x_design.T @ x_design) / float(max(1, n_design_rows))
    if k_factors > 1:
        off_diag = np.abs(gram_mat - np.diag(np.diag(gram_mat)))
        design_orthogonality_max_corr = float(np.max(off_diag))
    else:
        design_orthogonality_max_corr = 0.0
    cond_raw = float(np.linalg.cond(gram_mat))
    design_condition_number = cond_raw if math.isfinite(cond_raw) else 1e16
    col_means = np.mean(x_design, axis=0)
    max_balance = float(np.max(np.abs(col_means)))

    if design_orthogonality_max_corr > 1e-9 or max_balance > 1e-9:
        confounded_pairs = [
            f"({factor_cols_str[a]}, {factor_cols_str[b]}): r={gram_mat[a, b]:+.3f}"
            for a in range(k_factors)
            for b in range(a + 1, k_factors)
            if abs(float(gram_mat[a, b])) > 1e-9
        ]
        imbalanced_cols = [
            f"{factor_cols_str[j]} (mean={col_means[j]:+.3f})"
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
            f"(max_corr={design_orthogonality_max_corr:.4f}, "
            f"cond(G)={design_condition_number:.2f}, max_balance={max_balance:.4f}; "
            + "; ".join(detail_parts)
            + "): marginal factor contrasts may leak effects across correlated factors."
        )
        if strict_orthogonality:
            raise ValueError(ortho_msg)
        warnings_list.append(ortho_msg)

    eff_design_resolution: Optional[int] = (
        int(design_resolution)
        if design_resolution is not None
        else (int(alias_structure.resolution) if alias_structure is not None else None)
    )
    aliased_2fi_map: Dict[str, Optional[List[str]]] = (
        {
            fid: alias_structure.get_aliases_for_term(fid, max_order=2)
            for fid in factor_cols_str
        }
        if alias_structure is not None
        else {fid: None for fid in factor_cols_str}
    )
    aliased_main_summary = [
        f"{fid}={'+'.join(aliases)}"
        for fid, aliases in aliased_2fi_map.items()
        if aliases
    ]
    if (
        eff_design_resolution is not None and eff_design_resolution <= 3
    ) or aliased_main_summary:
        res_label = (
            f"Resolution {eff_design_resolution}"
            if eff_design_resolution is not None
            else "Aliased"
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

    if tost_method == "gaffke" and not is_bounded_unit:
        raise ValueError(
            "tost_method='gaffke' requires bounded [0, 1] scores "
            "(set bounded_unit_interval=True or ensure observed scores lie in [0, 1])."
        )
    use_gaffke_paired = bool(is_bounded_unit and tost_method in ("auto", "gaffke"))
    used_gaffke_any = False
    if tost_method == "student_t" and is_bounded_unit:
        warnings_list.append(
            "tost_method='student_t' requested on bounded [0, 1] scores: asymptotic "
            "Student-t TOST/NI can exceed nominal alpha on sparse binary flips "
            "(use tost_method='auto' or 'gaffke' for exact finite-sample calibration)."
        )

    n_runs = (
        int(df_full["run_id"].nunique())
        if "run_id" in df_full.columns
        else int(df_full[factor_cols_str].drop_duplicates().shape[0])
    )

    sign = 1.0 if maximize else -1.0
    rng = np.random.default_rng(seed)

    raw_stats: List[Dict[str, Any]] = []
    n_items_per_factor: List[int] = []
    paired_contrasts_by_factor: Dict[str, Optional[pd.Series]] = {}
    df_t_by_factor: Dict[str, float] = {}
    obs_sq_list: List[float] = []
    noise_var_list: List[float] = []
    imbalanced_factors: List[str] = []
    total_imbalanced_pairs = 0
    total_partial_items = 0
    unpaired_fallback_factors: List[str] = []

    df_full_valid = df_full[df_full[target_col].notna()]

    for fid in factor_cols_str:
        # Compute paired per-item mean at level 1 minus level 0 on primary estimand F
        piv = df_full.pivot_table(
            index="_prism_item_id", columns=fid, values=target_col, aggfunc="mean"
        )
        if 0 in piv.columns and 1 in piv.columns:
            paired = piv[[0, 1]].dropna()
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
                paired_contrasts_by_factor[fid] = paired_series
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
                paired_contrasts_by_factor[fid] = None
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
        else:
            raise ValueError(
                f"Factor {fid!r} must contain both level 0 and level 1 observations"
            )

        n_items_per_factor.append(n_eff)
        df_t_by_factor[fid] = df_t
        obs_sq_list.append(delta**2)
        noise_var_list.append(se**2)

        # Zero-variance guard & TOST computation:
        # - Under Gaffke (bounded [0, 1] paired contrasts, tost_method in {'auto', 'gaffke'}):
        #   exact finite-sample Gaffke TOST across both se == 0 and se > 0.
        # - Otherwise (unbounded, unpaired fallback, or explicit tost_method='student_t'):
        #   Student/Welch-t TOST when se > 1e-12, failing closed to 1.0 when se <= 1e-12.
        # - Unanimous non-zero paired contrast (c_vec len >= 2, |delta| > 0, se == 0) -> exact Rademacher p = 2^(1 - n), t_statistic = None.
        # - Separated constant unpaired groups (|delta| > 0, se == 0) -> exact permutation p = min(1, 2 / C(n0+n1, n0)), t_statistic = None.
        factor_use_gaffke = use_gaffke_paired and c_vec is not None
        if factor_use_gaffke:
            used_gaffke_any = True

        if se <= 1e-12:
            ci_low = delta
            ci_high = delta
            if factor_use_gaffke and c_vec is not None:
                p_tost = max(
                    gaffke_p_upper(c_vec, equivalence_margin, upper=1.0, seed=seed),
                    gaffke_p_upper(-c_vec, equivalence_margin, upper=1.0, seed=seed),
                )
            else:
                p_tost = 1.0
            if abs(delta) > 1e-12:
                t_stat: Optional[float] = None
                if c_vec is not None and len(c_vec) >= 2:
                    p_exact = _exact_unanimous_sign_flip_p(n_eff)
                    p_clust = p_exact
                    p_flip = p_exact if n_sign_flip > 0 else None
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

            # TOST for H0: |delta| >= equivalence_margin vs H1: |delta| < equivalence_margin
            if factor_use_gaffke and c_vec is not None:
                p_tost = max(
                    gaffke_p_upper(c_vec, equivalence_margin, upper=1.0, seed=seed),
                    gaffke_p_upper(-c_vec, equivalence_margin, upper=1.0, seed=seed),
                )
            else:
                t_lower = (delta + equivalence_margin) / se
                t_upper = (equivalence_margin - delta) / se
                p_lower = float(stats.t.sf(t_lower, df=df_t))
                p_upper = float(stats.t.sf(t_upper, df=df_t))
                p_tost = max(p_lower, p_upper)

            if c_vec is not None and n_sign_flip > 0:
                signs = rng.choice((-1.0, 1.0), size=(n_sign_flip, len(c_vec)))
                perm_means = (signs @ c_vec) / float(len(c_vec))
                tol = 1e-12 * max(1.0, abs(delta))
                p_flip = float(
                    (1.0 + np.sum(np.abs(perm_means) >= abs(delta) - tol))
                    / (n_sign_flip + 1.0)
                )
            else:
                p_flip = None

        raw_stats.append(
            {
                "factor_id": fid,
                "factor_name": resolved_factor_names.get(fid),
                "mean_level_0": mean_0,
                "mean_level_1": mean_1,
                "effect_delta": delta,
                "oriented_effect": sign * delta,
                "se_item_clustered": se,
                "t_statistic": t_stat,
                "p_value_clustered": p_clust,
                "p_value_sign_flip": p_flip,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "tost_p_value": p_tost,
            }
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

    # Compute targeted stats after F loop so RNG sequence for F sign-flips is preserved
    targeted_stats_list: List[Optional[Dict[str, Any]]] = []
    if has_coverage and coverage_map is not None and eff_targeted_margin is not None:
        for fid in factor_cols_str:
            t_res = _compute_targeted_stats(
                df=df,
                fid=fid,
                target_col=target_col,
                covered_ids=coverage_map.get(fid, set()),
                sign=sign,
                alpha=alpha,
                targeted_margin=eff_targeted_margin,
                n_sign_flip=n_sign_flip,
                rng=rng,
                bounded_unit_interval=is_bounded_unit,
                use_gaffke=use_gaffke_paired,
                seed=seed,
            )
            if use_gaffke_paired and t_res["p_noninferiority_targeted"] is not None:
                used_gaffke_any = True
            targeted_stats_list.append(t_res)
    else:
        targeted_stats_list = [None for _ in factor_cols_str]

    q_vals = _benjamini_hochberg([r["p_value_clustered"] for r in raw_stats])

    q_vals_flip: List[Optional[float]] = [None for _ in raw_stats]
    valid_flip_f_indices = [
        idx for idx, r in enumerate(raw_stats) if r["p_value_sign_flip"] is not None
    ]
    if valid_flip_f_indices:
        bh_flip_f = _benjamini_hochberg(
            [float(raw_stats[idx]["p_value_sign_flip"]) for idx in valid_flip_f_indices]
        )
        for idx, q_f in zip(valid_flip_f_indices, bh_flip_f):
            q_vals_flip[idx] = q_f

    # Separate BH family across only sufficiently covered factors (n_targeted >= min_targeted_items)
    q_vals_t: List[Optional[float]] = [None for _ in raw_stats]
    q_vals_t_flip: List[Optional[float]] = [None for _ in raw_stats]
    valid_t_indices = [
        idx
        for idx, ts in enumerate(targeted_stats_list)
        if ts is not None
        and ts["p_value_targeted"] is not None
        and ts["n_targeted"] >= min_targeted_items
    ]
    if valid_t_indices:
        bh_t = _benjamini_hochberg(
            [float(targeted_stats_list[idx]["p_value_targeted"]) for idx in valid_t_indices]  # type: ignore[index]
        )
        for idx, q_t in zip(valid_t_indices, bh_t):
            q_vals_t[idx] = q_t

        valid_flip_t_indices = [
            idx
            for idx in valid_t_indices
            if targeted_stats_list[idx]["p_value_sign_flip_targeted"] is not None  # type: ignore[index]
        ]
        if valid_flip_t_indices:
            bh_t_flip = _benjamini_hochberg(
                [
                    float(targeted_stats_list[idx]["p_value_sign_flip_targeted"])  # type: ignore[index]
                    for idx in valid_flip_t_indices
                ]
            )
            for idx, q_tf in zip(valid_flip_t_indices, bh_t_flip):
                q_vals_t_flip[idx] = q_tf

    n_items_min = int(min(n_items_per_factor)) if n_items_per_factor else 0
    small_n_warn = n_items_min < small_n_threshold
    if small_n_warn:
        if n_sign_flip > 0:
            warnings_list.append(
                f"Small paired item count (N={n_items_min} < {small_n_threshold}): asymptotic item-clustered t-tests can exhibit "
                "mild discrete-skewness inflation; verify p (Flip) randomization bounds or collect >=100 items."
            )
        else:
            warnings_list.append(
                f"Small paired item count (N={n_items_min} < {small_n_threshold}): asymptotic item-clustered t-tests can exhibit "
                "mild discrete-skewness inflation; re-run with n_sign_flip >= 1000 for randomization bounds or collect >=100 items."
            )

    min_rec_flips = int(math.ceil(10.0 * len(factor_cols_str) / alpha))
    has_small_n_targeted = any(
        ts is not None
        and ts["n_targeted"] >= min_targeted_items
        and ts["n_targeted"] < small_n_threshold
        for ts in targeted_stats_list
    )
    if 0 < n_sign_flip < min_rec_flips and (small_n_warn or has_small_n_targeted):
        warnings_list.append(
            f"Low sign-flip resolution for BH-adjusted small-N gating: n_sign_flip={n_sign_flip} < "
            f"{min_rec_flips} (= ceil(10 * {len(factor_cols_str)} / {alpha:g})); "
            f"increase n_sign_flip >= {min_rec_flips} for finer BH randomization p-values."
        )

    if use_gaffke_paired:
        n_min_eq = min_bounded_items_for_margin(alpha, equivalence_margin)
        if n_items_min < n_min_eq:
            warnings_list.append(
                f"Bounded equivalence feasibility warning: paired item count "
                f"N={n_items_min} < N_min={n_min_eq} required for Gaffke bounded "
                f"TOST at alpha={alpha}, equivalence_margin={equivalence_margin:g}; "
                f"SAFE_TO_PRUNE is unattainable even at zero flips (collect "
                f"N>={n_min_eq} items or widen equivalence_margin)."
            )
        if has_coverage and eff_targeted_margin is not None:
            n_min_t = min_bounded_items_for_margin(alpha, eff_targeted_margin)
            if min_targeted_items < n_min_t:
                warnings_list.append(
                    f"Bounded targeted non-inferiority feasibility warning: "
                    f"min_targeted_items={min_targeted_items} < N_min={n_min_t} "
                    f"required for Gaffke bounded NI at alpha={alpha}, "
                    f"targeted_margin={eff_targeted_margin:g}; clauses with "
                    f"{min_targeted_items} <= n_targeted < {n_min_t} cannot pass "
                    "SAFE_TO_PRUNE even at zero flips."
                )

    rms_obs_sq = float(np.mean(obs_sq_list))
    rms_noise_sq = float(np.mean(noise_var_list))
    rms_sig_sq = max(0.0, rms_obs_sq - rms_noise_sq)
    noise_share = (
        float(min(100.0, (rms_noise_sq / rms_obs_sq) * 100.0))
        if rms_obs_sq > 1e-15
        else 0.0
    )

    noise_summary = NoiseFloorSummary(
        n_items=n_items_min,
        rms_observed=float(np.sqrt(rms_obs_sq)),
        rms_item_noise=float(np.sqrt(rms_noise_sq)),
        rms_signal_corrected=float(np.sqrt(rms_sig_sq)),
        noise_variance_share_pct=noise_share,
        small_sample_warning=small_n_warn,
    )

    # Optional stability-drop attribution aggregated per-environment first
    stab_stats_list: List[Optional[Dict[str, Any]]] = [None for _ in factor_cols_str]
    if pert_drop_df is not None:
        all_pert_envs = sorted(pert_drop_df["_prism_env_id"].unique().tolist())
        raw_stab: List[Optional[Dict[str, Any]]] = []
        per_env_stats_by_factor: List[Dict[str, Tuple[float, float, int]]] = []
        valid_stab_indices: List[int] = []
        unbalanced_env_records: List[str] = []
        partial_env_items_dropped = 0
        disjoint_env_factors: List[str] = []

        for idx, fid in enumerate(factor_cols_str):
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
                    unbalanced_envs_for_fid.append(env_name)
                    continue
                paired_e = piv_e[[0, 1]].dropna()
                n_e = int(len(paired_e))
                if n_e < 2:
                    unbalanced_envs_for_fid.append(env_name)
                    continue
                c_e = paired_e[1] - paired_e[0]
                per_env_contrasts[env_name] = c_e
                c_e_arr = c_e.to_numpy(dtype=float)
                d_e = float(np.mean(c_e_arr))
                se_e = float(np.std(c_e_arr, ddof=1) / np.sqrt(n_e))
                if se_e <= 1e-12:
                    p_e = (
                        1.0 if abs(d_e) <= 1e-12 else _exact_unanimous_sign_flip_p(n_e)
                    )
                else:
                    p_e = float(2.0 * stats.t.sf(abs(d_e / se_e), df=n_e - 1))
                env_stats_for_fid[env_name] = (d_e, p_e, n_e)

            per_env_stats_by_factor.append(env_stats_for_fid)
            if unbalanced_envs_for_fid:
                unbalanced_env_records.append(f"{fid}:{unbalanced_envs_for_fid}")

            if not per_env_contrasts:
                raw_stab.append(None)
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
                    raw_stab.append(None)
                    continue
                disjoint_env_factors.append(fid)
                c_s = avail_means.to_numpy(dtype=float)

            n_s = int(len(c_s))
            d_s = float(np.mean(c_s))
            se_s = float(np.std(c_s, ddof=1) / np.sqrt(n_s))
            if se_s <= 1e-12:
                p_s = 1.0 if abs(d_s) <= 1e-12 else _exact_unanimous_sign_flip_p(n_s)
            else:
                p_s = float(2.0 * stats.t.sf(abs(d_s / se_s), df=n_s - 1))
            raw_stab.append(
                {
                    "stability_drop_delta": d_s,
                    "se_stability_drop": se_s,
                    "p_value_stability_drop": p_s,
                }
            )
            valid_stab_indices.append(idx)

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

        if valid_stab_indices:
            bh_s = _benjamini_hochberg(
                [float(raw_stab[i]["p_value_stability_drop"]) for i in valid_stab_indices]  # type: ignore[index]
            )
            for idx, q_s in zip(valid_stab_indices, bh_s):
                entry = dict(raw_stab[idx])  # type: ignore[arg-type]
                entry["q_value_bh_stability_drop"] = q_s
                if q_s < alpha and entry["stability_drop_delta"] < 0.0:
                    entry["stability_verdict"] = "STABILIZING"
                elif q_s < alpha and entry["stability_drop_delta"] > 0.0:
                    entry["stability_verdict"] = "FRAGILE"
                else:
                    entry["stability_verdict"] = "NEUTRAL"
                stab_stats_list[idx] = entry

                env_stats_for_fid = per_env_stats_by_factor[idx]
                if (
                    len(env_stats_for_fid) >= 2
                    and entry["stability_verdict"] != "FRAGILE"
                ):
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
                            f"Exploratory per-environment stability warning for factor {factor_cols_str[idx]!r}: "
                            f"environment {worst_env!r} shows an adverse perturbation drop "
                            f"(delta_drop={worst_d:+.4f}, p={worst_p:.4g}, n={worst_n}) masked by "
                            f"the cross-environment mean (delta_drop={entry['stability_drop_delta']:+.4f}, "
                            f"verdict={entry['stability_verdict']})."
                        )

    factor_diags: List[CalibratedFactorDiagnostic] = []
    has_any_token_cost = token_costs is not None and len(token_costs) > 0

    for row, n_eff_f, q_bh, q_bh_flip, t_stats, q_bh_t, q_bh_t_flip, s_stats in zip(
        raw_stats,
        n_items_per_factor,
        q_vals,
        q_vals_flip,
        targeted_stats_list,
        q_vals_t,
        q_vals_t_flip,
        stab_stats_list,
    ):
        fid = row["factor_id"]
        oriented = row["oriented_effect"]
        t_cost = int(token_costs[fid]) if (token_costs and fid in token_costs) else None

        n_t: Optional[int] = t_stats["n_targeted"] if t_stats is not None else None
        oriented_t: Optional[float] = (
            t_stats["oriented_effect_targeted"] if t_stats is not None else None
        )
        p_ni_t: Optional[float] = (
            t_stats["p_noninferiority_targeted"] if t_stats is not None else None
        )
        stab_verdict = s_stats["stability_verdict"] if s_stats is not None else None

        use_flip_f = (
            require_sign_flip_small_n
            and n_eff_f < small_n_threshold
            and q_bh_flip is not None
        )
        f_sig = (
            (max(q_bh, q_bh_flip) < alpha)
            if (use_flip_f and q_bh_flip is not None)
            else (q_bh < alpha)
        )
        f_helps = f_sig and oriented > 0.0
        f_hurts = f_sig and oriented < 0.0

        use_flip_t = (
            require_sign_flip_small_n
            and n_t is not None
            and n_t < small_n_threshold
            and q_bh_t_flip is not None
        )
        t_sig = q_bh_t is not None and (
            (max(q_bh_t, q_bh_t_flip) < alpha)
            if (use_flip_t and q_bh_t_flip is not None)
            else (q_bh_t < alpha)
        )
        t_helps = t_sig and oriented_t is not None and oriented_t > 0.0
        t_hurts = t_sig and oriented_t is not None and oriented_t < 0.0

        # Coverage- and stability-aware verdict truth table (unified 7-verdict taxonomy)
        if f_helps and t_hurts:
            verdict = PruningVerdict.CONFLICT_REVIEW.value
        elif f_helps and stab_verdict == "FRAGILE":
            verdict = PruningVerdict.CONFLICT_REVIEW.value
            warnings_list.append(
                f"Factor {fid!r} helps clean accuracy but significantly increases perturbation drops; routed to CONFLICT_REVIEW."
            )
        elif f_helps:
            verdict = PruningVerdict.KEEP.value
        elif f_hurts and has_coverage and (n_t is None or n_t < min_targeted_items):
            verdict = PruningVerdict.CONFLICT_REVIEW.value
            warnings_list.append(
                f"Factor {fid!r} hurts primary metric but has insufficient targeted coverage "
                f"(n_targeted={n_t or 0} < {min_targeted_items}); routed to CONFLICT_REVIEW instead of REMOVE_HARMFUL."
            )
        elif f_hurts and t_helps:
            verdict = PruningVerdict.CONFLICT_REVIEW.value
        elif f_hurts and stab_verdict == "STABILIZING":
            verdict = PruningVerdict.CONFLICT_REVIEW.value
            warnings_list.append(
                f"Factor {fid!r} hurts clean accuracy but significantly stabilizes perturbation drops; routed to CONFLICT_REVIEW."
            )
        elif (
            f_hurts
            and has_coverage
            and not t_hurts
            and (p_ni_t is None or p_ni_t >= alpha)
        ):
            verdict = PruningVerdict.CONFLICT_REVIEW.value
            p_ni_str = f"{p_ni_t:.4g}" if p_ni_t is not None else "None"
            warnings_list.append(
                f"Factor {fid!r} hurts primary metric but targeted non-inferiority did not pass "
                f"(p_noninferiority_targeted={p_ni_str} >= {alpha}); cannot rule out targeted benefit >= "
                f"{eff_targeted_margin:.4f}, routed to CONFLICT_REVIEW instead of REMOVE_HARMFUL."
            )
        elif f_hurts:
            verdict = PruningVerdict.REMOVE_HARMFUL.value
        elif has_coverage and (n_t is None or n_t == 0):
            verdict = PruningVerdict.UNTESTED.value
        elif has_coverage and n_t is not None and n_t < min_targeted_items:
            verdict = PruningVerdict.INCONCLUSIVE.value
        elif t_helps and stab_verdict == "FRAGILE":
            verdict = PruningVerdict.CONFLICT_REVIEW.value
            warnings_list.append(
                f"Factor {fid!r} helps targeted items but significantly increases perturbation drops; routed to CONFLICT_REVIEW."
            )
        elif t_helps:
            verdict = PruningVerdict.KEEP_TARGETED.value
        elif t_hurts and stab_verdict == "STABILIZING":
            verdict = PruningVerdict.CONFLICT_REVIEW.value
            warnings_list.append(
                f"Factor {fid!r} hurts targeted items but significantly stabilizes perturbation drops; routed to CONFLICT_REVIEW."
            )
        elif t_hurts:
            verdict = PruningVerdict.REMOVE_HARMFUL.value
        elif stab_verdict == "STABILIZING":
            verdict = PruningVerdict.KEEP.value
        elif row["tost_p_value"] < alpha and (
            not has_coverage or (p_ni_t is not None and p_ni_t < alpha)
        ):
            verdict = PruningVerdict.SAFE_TO_PRUNE.value
        else:
            verdict = PruningVerdict.INCONCLUSIVE.value

        if stab_verdict == "FRAGILE":
            warnings_list.append(
                f"Factor {fid!r} significantly increases perturbation drop "
                f"(delta_drop={s_stats['stability_drop_delta']:+.4f}, q={s_stats['q_value_bh_stability_drop']:.4g}): "
                "flagged FRAGILE."
            )

        t_fields = t_stats if t_stats is not None else {}
        s_fields = s_stats if s_stats is not None else {}
        factor_diags.append(
            CalibratedFactorDiagnostic(
                **row,
                q_value_bh=q_bh,
                q_value_bh_sign_flip=q_bh_flip,
                pruning_verdict=verdict,
                token_cost=t_cost,
                q_value_bh_targeted=q_bh_t,
                q_value_bh_sign_flip_targeted=q_bh_t_flip,
                coverage_source=eff_coverage_source,
                aliased_2fi=aliased_2fi_map.get(fid),
                **t_fields,
                **s_fields,
            )
        )

    # Rank by BH q-value, then raw p-value, then |effect_delta| descending, then factor_id
    factor_diags.sort(
        key=lambda d: (
            d.q_value_bh,
            d.p_value_clustered,
            -abs(d.effect_delta),
            d.factor_id,
        )
    )

    # Cumulative multi-clause pruning upper bound & optional greedy pruning budget
    diag_by_fid = {d.factor_id: d for d in factor_diags}
    safe_diags = [d for d in factor_diags if d.pruning_verdict == "SAFE_TO_PRUNE"]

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

        # Conservative fallback when paired item overlap is unavailable
        sum_ucb = float(sum(_individual_pruning_ucb(fid) for fid in subset_fids))
        p_fb = (0.0 if sum_ucb < threshold else 1.0) if threshold is not None else None
        return sum_ucb, p_fb

    recommended_prune_factors: List[str] = []
    joint_pruning_upper_bound: Optional[float] = None
    if safe_diags:
        if eff_max_cumulative_loss is None:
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
                    trial_subset, threshold=eff_max_cumulative_loss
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
                    f"{eff_max_cumulative_loss:.4f}) held back {len(held_back)} "
                    f"individually SAFE_TO_PRUNE factor(s): {held_back} "
                    f"(unconstrained joint UCB={full_ucb:.4f}, selected="
                    f"{recommended_prune_factors}, joint_pruning_upper_bound="
                    f"{joint_pruning_upper_bound:.4f})."
                )

        if recommended_prune_factors:
            prune_or_remove = set(recommended_prune_factors) | {
                d.factor_id
                for d in factor_diags
                if d.pruning_verdict == "REMOVE_HARMFUL"
            }
            recommended_corner = tuple(
                0 if fid in prune_or_remove else 1 for fid in factor_cols_str
            )
            observed_corners = {
                tuple(int(v) for v in row_vals)
                for row_vals in df_full[factor_cols_str]
                .drop_duplicates()
                .itertuples(index=False, name=None)
            }
            if recommended_corner not in observed_corners:
                corner_map = dict(zip(factor_cols_str, recommended_corner))
                warnings_list.append(
                    f"Recommended pruned corner {corner_map} was unobserved in the "
                    "screening design matrix X; confirm the composed pruned prompt on "
                    "untouched items before deployment to guard against simultaneous "
                    "multi-factor pruning collapse."
                )

    prunable_tokens = 0
    for fid in recommended_prune_factors:
        tc = diag_by_fid[fid].token_cost
        if tc is not None:
            prunable_tokens += int(tc)

    eff_inference_method = (
        "item_clustered_contrast_t_test_with_bh_and_gaffke_tost"
        if used_gaffke_any
        else "item_clustered_contrast_t_test_with_bh_and_tost"
    )

    return CalibratedAttributionAudit(
        target_metric=target_col,
        maximize=maximize,
        alpha=alpha,
        equivalence_margin=equivalence_margin,
        targeted_margin=eff_targeted_margin,
        min_targeted_items=eff_min_targeted,
        baseline_only_full_set=baseline_only_full_set,
        inference_method=eff_inference_method,
        n_items=n_items_min,
        n_runs=n_runs,
        noise_floor=noise_summary,
        factors=factor_diags,
        estimated_prunable_tokens=prunable_tokens if has_any_token_cost else None,
        test_set_sha256=eff_test_set_sha,
        coverage_source=eff_coverage_source,
        split=eff_split,
        evidence_tier=evidence_tier,
        judge_scored_fraction=eff_judge_frac,
        generator_model_id=eff_gen_model,
        model_id=model_id,
        bounded_unit_interval_inferred=bounded_unit_interval_inferred,
        f_t_overlap_count=f_t_overlap_count,
        f_t_overlap_fraction=f_t_overlap_fraction,
        design_orthogonality_max_corr=design_orthogonality_max_corr,
        design_condition_number=design_condition_number,
        design_resolution=eff_design_resolution,
        joint_pruning_upper_bound=joint_pruning_upper_bound,
        recommended_prune_factors=recommended_prune_factors,
        warnings=warnings_list,
    )
