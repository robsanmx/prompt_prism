"""Archival Paper-1 RCBD ANOVA, OLS Regression, and Factor Effect Engine.

Retired from the public ``prompt_prism`` package in v3.0.0 and archived here solely
for Paper-1 research reproducibility under ``research/`` and ``tests/research/``.
Requires ``statsmodels`` (installed via ``pip install 'prompt-prism[research]'``).
"""

from __future__ import annotations

import itertools
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats

from prompt_prism.design.aliasing import AliasStructure


def _import_statsmodels() -> Tuple[Any, Any, Any]:
    """Lazily import optional research dependency ``statsmodels``."""
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
        from statsmodels.stats.multitest import multipletests
    except ImportError as exc:
        raise ImportError(
            "Archival research._legacy.ANOVAEngine requires 'statsmodels'. "
            "Install it with: pip install 'prompt-prism[research]'."
        ) from exc
    return sm, smf, multipletests


class ConfoundedModelError(ValueError):
    """Raised when interaction terms are perfectly collinear or aliased with main effects."""


class FactorEffect(BaseModel):
    """Estimated main effect for a single prompt factor."""

    factor_id: str
    factor_name: str
    mean_level_0: float
    mean_level_1: float
    effect_delta: float  # Level 1 Mean - Level 0 Mean
    relative_change_pct: float  # (effect_delta / baseline) * 100
    std_error: float = 0.0
    t_statistic: float = 0.0
    p_value: float = 1.0
    cohens_d: float = 0.0
    is_significant: bool = False
    aliased_with: List[str] = Field(default_factory=list)
    confounding_warning: str = ""
    action_recommendation: str = "KEEP_DEFAULT"  # 'ENABLE', 'DISABLE', 'OMIT_NEUTRAL'


class InteractionEffect(BaseModel):
    """Estimated 2-way interaction between two factors."""

    factor_1: str
    factor_2: str
    factor_1_name: str = ""
    factor_2_name: str = ""
    effect_delta: float
    is_synergistic: bool
    is_antagonistic: bool
    mean_00: float = 0.0
    mean_01: float = 0.0
    mean_10: float = 0.0
    mean_11: float = 0.0
    p_value: Optional[float] = None
    is_significant: bool = False
    aliased_with: List[str] = Field(default_factory=list)


class EffectAnalyzer:
    """Computes main effects, interaction effects, and effect sizes for archival DoE runs."""

    @staticmethod
    def resolve_action(delta: float, is_significant: bool, maximize: bool) -> str:
        """Map an effect delta onto ENABLE / DISABLE / OMIT_NEUTRAL."""
        if not is_significant:
            return "OMIT_NEUTRAL"
        is_booster = (delta > 0) if maximize else (delta < 0)
        return "ENABLE" if is_booster else "DISABLE"

    @classmethod
    def compute_main_effects(
        cls,
        df: pd.DataFrame,
        factor_cols: Sequence[str],
        target_col: str,
        factor_name_map: Optional[Dict[str, str]] = None,
        ols_model: Optional[Any] = None,
        col_to_safe: Optional[Dict[str, str]] = None,
        alias_structure: Optional[AliasStructure] = None,
        alpha: float = 0.05,
        maximize: bool = True,
    ) -> List[FactorEffect]:
        """Compute main effect estimates for all factors on the target metric."""
        factor_name_map = factor_name_map or {}
        col_to_safe = col_to_safe or {}
        effects: List[FactorEffect] = []

        overall_std = df[target_col].std()
        if np.isnan(overall_std) or overall_std == 0:
            overall_std = 1e-9

        ols_params = getattr(ols_model, "params", {}) if ols_model else {}
        ols_bse = getattr(ols_model, "bse", {}) if ols_model else {}
        ols_tvalues = getattr(ols_model, "tvalues", {}) if ols_model else {}
        ols_pvalues = getattr(ols_model, "pvalues", {}) if ols_model else {}
        has_ols_interactions = any(":" in str(k) for k in ols_params.keys())

        for fid in factor_cols:
            if fid not in df.columns:
                continue

            vals_0 = df[df[fid] == 0][target_col].dropna()
            vals_1 = df[df[fid] == 1][target_col].dropna()

            m0 = float(vals_0.mean()) if len(vals_0) > 0 else 0.0
            m1 = float(vals_1.mean()) if len(vals_1) > 0 else 0.0

            safe_name = col_to_safe.get(fid, fid)
            ols_term_key = None
            for key in ols_params.keys():
                if safe_name in key and ":" not in str(key):
                    ols_term_key = key
                    break

            if ols_model and ols_term_key and not has_ols_interactions:
                delta = float(ols_params[ols_term_key])
                se = float(ols_bse.get(ols_term_key, 0.0))
                t_stat = float(ols_tvalues.get(ols_term_key, 0.0))
                pval = float(ols_pvalues.get(ols_term_key, 1.0))
            elif (
                ols_model
                and has_ols_interactions
                and hasattr(ols_model, "mse_resid")
                and len(vals_0) > 0
                and len(vals_1) > 0
            ):
                delta = m1 - m0
                mse_res = float(getattr(ols_model, "mse_resid", 0.0))
                df_res = float(getattr(ols_model, "df_resid", 0.0))
                se = (
                    float(
                        np.sqrt(
                            max(0.0, mse_res) * (1.0 / len(vals_1) + 1.0 / len(vals_0))
                        )
                    )
                    if mse_res > 0
                    else 0.0
                )
                t_stat = float(delta / se) if se > 1e-12 else 0.0
                pval = (
                    float(2.0 * stats.t.sf(abs(t_stat), df=df_res))
                    if (se > 1e-12 and df_res > 0)
                    else 1.0
                )
            else:
                delta = m1 - m0
                if len(vals_0) > 1 and len(vals_1) > 1:
                    t_stat, pval = stats.ttest_ind(vals_1, vals_0, equal_var=True)
                    t_stat = float(t_stat) if not np.isnan(t_stat) else 0.0
                    pval = float(pval) if not np.isnan(pval) else 1.0
                    sp = np.sqrt(
                        (
                            (len(vals_1) - 1) * vals_1.var()
                            + (len(vals_0) - 1) * vals_0.var()
                        )
                        / (len(vals_1) + len(vals_0) - 2)
                    )
                    se = (
                        float(sp * np.sqrt(1 / len(vals_1) + 1 / len(vals_0)))
                        if sp > 0
                        else 0.0
                    )
                else:
                    se = 0.0
                    t_stat = 0.0
                    pval = 1.0

            rel_change = (delta / (m0 if abs(m0) > 1e-9 else 1.0)) * 100
            cohen_d = float(delta / overall_std) if overall_std > 0 else 0.0
            is_sig = bool(pval < alpha)

            aliases = (
                alias_structure.get_aliases_for_term(fid, max_order=3)
                if alias_structure
                else []
            )
            conf_warning = ""
            if alias_structure and alias_structure.resolution == 3 and aliases:
                conf_warning = (
                    f"Confounded with 2-factor interactions: {', '.join(aliases)}"
                )
            elif alias_structure and alias_structure.resolution == 4 and aliases:
                conf_warning = (
                    f"Confounded with 3-factor interactions: {', '.join(aliases)}"
                )

            action = cls.resolve_action(delta, is_sig, maximize)

            fname = factor_name_map.get(fid, fid)
            effects.append(
                FactorEffect(
                    factor_id=fid,
                    factor_name=fname,
                    mean_level_0=m0,
                    mean_level_1=m1,
                    effect_delta=delta,
                    relative_change_pct=rel_change,
                    std_error=se,
                    t_statistic=t_stat,
                    p_value=pval,
                    cohens_d=cohen_d,
                    is_significant=is_sig,
                    aliased_with=aliases,
                    confounding_warning=conf_warning,
                    action_recommendation=action,
                )
            )

        effects.sort(key=lambda e: abs(e.effect_delta), reverse=True)
        return effects

    @classmethod
    def compute_interaction_effects(
        cls,
        df: pd.DataFrame,
        factor_cols: Sequence[str],
        target_col: str,
        factor_name_map: Optional[Dict[str, str]] = None,
        ols_model: Optional[Any] = None,
        col_to_safe: Optional[Dict[str, str]] = None,
        alias_structure: Optional[AliasStructure] = None,
        alpha: float = 0.05,
    ) -> List[InteractionEffect]:
        """Compute 2-factor interaction effects."""
        factor_name_map = factor_name_map or {}
        col_to_safe = col_to_safe or {}
        interactions: List[InteractionEffect] = []

        ols_pvalues = getattr(ols_model, "pvalues", {}) if ols_model else {}

        for f1, f2 in itertools.combinations(factor_cols, 2):
            if f1 not in df.columns or f2 not in df.columns:
                continue

            grouped = df.groupby([f1, f2])[target_col].mean().to_dict()

            if (
                (0, 0) not in grouped
                or (0, 1) not in grouped
                or (1, 0) not in grouped
                or (1, 1) not in grouped
            ):
                interactions.append(
                    InteractionEffect(
                        factor_1=f1,
                        factor_2=f2,
                        factor_1_name=factor_name_map.get(f1, f1),
                        factor_2_name=factor_name_map.get(f2, f2),
                        effect_delta=float(np.nan),
                        is_synergistic=False,
                        is_antagonistic=False,
                        mean_00=float(grouped.get((0, 0), np.nan)),
                        mean_01=float(grouped.get((0, 1), np.nan)),
                        mean_10=float(grouped.get((1, 0), np.nan)),
                        mean_11=float(grouped.get((1, 1), np.nan)),
                        p_value=None,
                        is_significant=False,
                    )
                )
                continue

            m00 = float(grouped[(0, 0)])
            m01 = float(grouped[(0, 1)])
            m10 = float(grouped[(1, 0)])
            m11 = float(grouped[(1, 1)])

            interaction_delta = 0.5 * (m11 - m10 - m01 + m00)

            safe_1 = col_to_safe.get(f1, f1)
            safe_2 = col_to_safe.get(f2, f2)
            pval = None
            for key, p in ols_pvalues.items():
                if safe_1 in key and safe_2 in key:
                    pval = float(p)
                    break

            is_sig = bool(pval is not None and pval < alpha)
            aliases = (
                alias_structure.get_aliases_for_term(f1 + f2, max_order=2)
                if alias_structure
                else []
            )

            interactions.append(
                InteractionEffect(
                    factor_1=f1,
                    factor_2=f2,
                    factor_1_name=factor_name_map.get(f1, f1),
                    factor_2_name=factor_name_map.get(f2, f2),
                    effect_delta=interaction_delta,
                    is_synergistic=bool(interaction_delta > 0.01),
                    is_antagonistic=bool(interaction_delta < -0.01),
                    mean_00=m00,
                    mean_01=m01,
                    mean_10=m10,
                    mean_11=m11,
                    p_value=pval,
                    is_significant=is_sig,
                    aliased_with=aliases,
                )
            )

        interactions.sort(
            key=lambda e: (
                not np.isnan(e.effect_delta),
                abs(e.effect_delta) if not np.isnan(e.effect_delta) else -1,
            ),
            reverse=True,
        )
        return interactions


class ANOVARow(BaseModel):
    """Single row in the archival ANOVA table."""

    source: str
    factor_name: str = ""
    sum_sq: float
    df: float
    mean_sq: float
    f_statistic: Optional[float] = None
    p_value: Optional[float] = None
    p_value_bonferroni: Optional[float] = None
    p_value_fdr: Optional[float] = None
    partial_eta_sq: Optional[float] = None
    omega_sq: Optional[float] = None
    is_significant: bool = False


class ANOVAResult(BaseModel):
    """Complete archival ANOVA output containing the ANOVA table and factor rankings."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    target_metric: str
    formula: str
    anova_table: List[ANOVARow] = Field(default_factory=list)
    main_effects: List[FactorEffect] = Field(default_factory=list)
    interactions: List[InteractionEffect] = Field(default_factory=list)
    omitted_interactions: List[str] = Field(default_factory=list)
    r_squared: float = 0.0
    r_squared_adj: float = 0.0
    f_statistic: float = 0.0
    model_p_value: float = 1.0
    residual_df: float = 0.0
    residual_std_error: float = 0.0
    significant_positive_factors: List[str] = Field(default_factory=list)
    significant_negative_factors: List[str] = Field(default_factory=list)
    neutral_factors: List[str] = Field(default_factory=list)
    alpha: float = 0.05
    block_col: Optional[str] = None
    alias_structure: Optional[AliasStructure] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert ANOVA results table to pandas DataFrame."""
        records = []
        for r in self.anova_table:
            records.append(
                {
                    "Source": r.source,
                    "Factor Name": r.factor_name,
                    "Sum of Sq": r.sum_sq,
                    "DF": r.df,
                    "Mean Sq": r.mean_sq,
                    "F": r.f_statistic,
                    "PR(>F)": r.p_value,
                    "p (Bonferroni)": r.p_value_bonferroni,
                    "p (FDR)": r.p_value_fdr,
                    "Partial Eta^2": r.partial_eta_sq,
                    "Omega^2": r.omega_sq,
                    "Significant": r.is_significant,
                }
            )
        return pd.DataFrame(records)


class ANOVAEngine:
    """Archival Paper-1 RCBD/Factorial OLS ANOVA engine for research replay."""

    @classmethod
    def _adjust_p_values(
        cls, p_values: Sequence[float], method: str = "fdr_bh"
    ) -> List[float]:
        """Adjust p-values using statsmodels multipletests."""
        if not p_values:
            return []
        _, _, multipletests = _import_statsmodels()
        _, adj_p, _, _ = multipletests(p_values, method=method)
        return [float(p) for p in adj_p]

    @classmethod
    def run_anova(
        cls,
        data: pd.DataFrame,
        factor_cols: Sequence[str],
        target_col: str,
        block_col: Optional[str] = None,
        factor_name_map: Optional[Dict[str, str]] = None,
        alias_structure: Optional[AliasStructure] = None,
        include_interactions: bool = False,
        max_interaction_order: int = 2,
        ss_type: int = 2,
        alpha: float = 0.05,
        maximize: bool = True,
    ) -> ANOVAResult:
        """Run archival Paper-1 RCBD or Factorial OLS ANOVA."""
        sm, smf, _ = _import_statsmodels()
        factor_name_map = factor_name_map or {}
        included_cols = [c for c in factor_cols if c in data.columns] + [target_col]
        has_blocking = bool(
            block_col and block_col in data.columns and data[block_col].nunique() > 1
        )
        if has_blocking and block_col is not None and block_col not in included_cols:
            included_cols.append(block_col)

        clean_df = data[included_cols].dropna()

        valid_factors = [
            f
            for f in factor_cols
            if f in clean_df.columns and clean_df[f].nunique() > 1
        ]
        if not valid_factors:
            raise ValueError(
                f"No factors with multiple levels found in dataset columns: {factor_cols}"
            )

        col_to_safe = {f: f"__f_{i}_{f}__" for i, f in enumerate(valid_factors)}
        safe_to_col = {v: k for k, v in col_to_safe.items()}

        ols_df = clean_df.copy()
        ols_df.rename(columns=col_to_safe, inplace=True)
        safe_target = "__target_metric__"
        ols_df.rename(columns={target_col: safe_target}, inplace=True)

        terms: List[str] = []
        human_terms: List[str] = []

        if has_blocking and block_col:
            safe_block = "__block_var__"
            ols_df.rename(columns={block_col: safe_block}, inplace=True)
            terms.append(f"C({safe_block})")
            human_terms.append(f"C({block_col})")

        for f in valid_factors:
            terms.append(f"C({col_to_safe[f]})")
            human_terms.append(f"C({f})")

        if include_interactions and len(valid_factors) >= 2:
            for f1, f2 in itertools.combinations(valid_factors, 2):
                terms.append(f"C({col_to_safe[f1]}):C({col_to_safe[f2]})")
                human_terms.append(f"C({f1}):C({f2})")

        formula = f"{safe_target} ~ " + " + ".join(terms)
        human_formula = f"{target_col} ~ " + " + ".join(human_terms)

        try:
            ols_model = smf.ols(formula, data=ols_df).fit()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                anova_df = sm.stats.anova_lm(ols_model, typ=ss_type)
        except Exception as e:
            if include_interactions:
                fallback_terms = [f"C({col_to_safe[f]})" for f in valid_factors]
                fallback_human = [f"C({f})" for f in valid_factors]
                if has_blocking:
                    fallback_terms.insert(0, f"C({safe_block})")
                    fallback_human.insert(0, f"C({block_col})")

                fallback_formula = f"{safe_target} ~ " + " + ".join(fallback_terms)
                ols_model = smf.ols(fallback_formula, data=ols_df).fit()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    anova_df = sm.stats.anova_lm(ols_model, typ=ss_type)
                formula = fallback_formula
                human_formula = f"{target_col} ~ " + " + ".join(fallback_human)
            else:
                raise e

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            raw_r_sq = float(ols_model.rsquared)
            raw_r_sq_adj = float(ols_model.rsquared_adj)
            raw_f_stat = (
                float(ols_model.fvalue)
                if hasattr(ols_model, "fvalue")
                else float("nan")
            )
            raw_model_pval = (
                float(ols_model.f_pvalue)
                if hasattr(ols_model, "f_pvalue")
                else float("nan")
            )
            res_df = float(ols_model.df_resid)
            raw_mse_resid = (
                float(ols_model.mse_resid)
                if hasattr(ols_model, "mse_resid")
                else float("nan")
            )
            for _attr in ("params", "bse", "tvalues", "pvalues"):
                getattr(ols_model, _attr, None)

        r_sq = raw_r_sq if np.isfinite(raw_r_sq) else 0.0
        r_sq_adj = raw_r_sq_adj if np.isfinite(raw_r_sq_adj) else 0.0
        f_stat = raw_f_stat if np.isfinite(raw_f_stat) else 0.0
        model_pval = raw_model_pval if np.isfinite(raw_model_pval) else 1.0
        res_se = (
            float(np.sqrt(max(0.0, raw_mse_resid)))
            if np.isfinite(raw_mse_resid)
            else 0.0
        )

        main_effects = EffectAnalyzer.compute_main_effects(
            df=clean_df,
            factor_cols=factor_cols,
            target_col=target_col,
            factor_name_map=factor_name_map,
            ols_model=ols_model,
            col_to_safe=col_to_safe,
            alias_structure=alias_structure,
            alpha=alpha,
            maximize=maximize,
        )

        interactions = EffectAnalyzer.compute_interaction_effects(
            df=clean_df,
            factor_cols=factor_cols,
            target_col=target_col,
            factor_name_map=factor_name_map,
            ols_model=ols_model,
            col_to_safe=col_to_safe,
            alias_structure=alias_structure,
            alpha=alpha,
        )

        omitted_interactions = [
            f"{e.factor_1}:{e.factor_2}"
            for e in interactions
            if np.isnan(e.effect_delta)
        ]

        res_ss = (
            anova_df.loc["Residual", "sum_sq"] if "Residual" in anova_df.index else 1e-9
        )
        total_ss = anova_df["sum_sq"].sum()
        ms_resid = res_ss / res_df if res_df > 0 else 1e-9

        p_vals_list: List[Tuple[int, float]] = []
        row_objects: List[ANOVARow] = []

        for idx, row in anova_df.iterrows():
            source_raw = str(idx)
            for safe_name, orig_name in safe_to_col.items():
                source_raw = source_raw.replace(safe_name, orig_name)

            if has_blocking and "__block_var__" in source_raw:
                source_clean = f"Block ({block_col})"
            else:
                source_clean = source_raw.replace("C(", "").replace(")", "").strip()

            ss = float(row["sum_sq"])
            df_val = float(row["df"])
            ms = ss / df_val if df_val > 0 else 0.0
            raw_row_f = float(row["F"]) if "F" in row else float("nan")
            f_val = raw_row_f if np.isfinite(raw_row_f) else None
            raw_row_p = float(row["PR(>F)"]) if "PR(>F)" in row else float("nan")
            p_val = raw_row_p if np.isfinite(raw_row_p) else None

            partial_eta = (
                (ss / (ss + res_ss))
                if (ss + res_ss) > 0 and source_clean != "Residual"
                else None
            )
            omega_sq = (
                (ss - df_val * ms_resid) / (total_ss + ms_resid)
                if source_clean != "Residual" and (total_ss + ms_resid) > 0
                else None
            )
            if omega_sq is not None and omega_sq < 0:
                omega_sq = 0.0

            if (
                p_val is not None
                and source_clean != "Residual"
                and not source_clean.startswith("Block")
            ):
                p_vals_list.append((len(row_objects), p_val))

            fname = factor_name_map.get(source_clean, source_clean)
            row_objects.append(
                ANOVARow(
                    source=source_clean,
                    factor_name=fname,
                    sum_sq=ss,
                    df=df_val,
                    mean_sq=ms,
                    f_statistic=f_val,
                    p_value=p_val,
                    partial_eta_sq=partial_eta,
                    omega_sq=omega_sq,
                    is_significant=bool(p_val is not None and p_val < alpha),
                )
            )

        if p_vals_list:
            raw_p_values = [p for _, p in p_vals_list]
            fdr_p_values = cls._adjust_p_values(raw_p_values, method="fdr_bh")
            m_tests = len(raw_p_values)

            for i, (r_idx, p) in enumerate(p_vals_list):
                row_objects[r_idx].p_value_bonferroni = min(1.0, p * m_tests)
                row_objects[r_idx].p_value_fdr = fdr_p_values[i]
                row_objects[r_idx].is_significant = bool(fdr_p_values[i] < alpha)

        sig_pos = [
            e.factor_id
            for e in main_effects
            if e.is_significant and e.action_recommendation == "ENABLE"
        ]
        sig_neg = [
            e.factor_id
            for e in main_effects
            if e.is_significant and e.action_recommendation == "DISABLE"
        ]
        neutral = [e.factor_id for e in main_effects if not e.is_significant]

        grouped_cells = clean_df.groupby(valid_factors, dropna=True)[target_col].mean()
        cell_means: Dict[Tuple[int, ...], float] = {}
        for k_cell, val in grouped_cells.items():
            key_tuple = (
                tuple(int(x) for x in k_cell)
                if isinstance(k_cell, tuple)
                else (int(k_cell),)
            )
            cell_means[key_tuple] = float(val)

        factor_param_names: Dict[str, str] = {}
        for factor_id, safe_name in col_to_safe.items():
            candidates = [
                str(param_name)
                for param_name in ols_model.params.index
                if str(param_name).startswith(f"C({safe_name})[T.")
                and ":" not in str(param_name)
            ]
            if len(candidates) == 1:
                factor_param_names[factor_id] = candidates[0]

        return ANOVAResult(
            target_metric=target_col,
            formula=human_formula,
            anova_table=row_objects,
            main_effects=main_effects,
            interactions=interactions,
            omitted_interactions=omitted_interactions,
            r_squared=r_sq,
            r_squared_adj=r_sq_adj,
            f_statistic=f_stat,
            model_p_value=model_pval,
            residual_df=res_df,
            residual_std_error=res_se,
            significant_positive_factors=sig_pos,
            significant_negative_factors=sig_neg,
            neutral_factors=neutral,
            alpha=alpha,
            block_col=block_col if has_blocking else None,
            alias_structure=alias_structure,
            metadata={
                "num_observations": len(clean_df),
                "ss_type": ss_type,
                "ols_model": ols_model,
                "target_min": float(clean_df[target_col].min()),
                "target_max": float(clean_df[target_col].max()),
                "valid_factors": list(valid_factors),
                "cell_means": cell_means,
                "grand_mean": float(clean_df[target_col].mean()),
                "factor_param_names": factor_param_names,
                "maximize": maximize,
            },
        )
