"""Archival Paper-1 Optimal Prompt Configuration Finder.

Retired from the public ``prompt_prism`` package in v3.0.0 and archived here solely
for Paper-1 research reproducibility under ``research/`` and ``tests/research/``.
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from .anova import ANOVAResult, EffectAnalyzer, FactorEffect


class OptimalPromptRecommendation(BaseModel):
    """Container for optimal prompt factor settings and expected performance gain."""

    target_metric: str
    optimal_factor_levels: Dict[str, int]
    factor_names_map: Dict[str, str] = Field(default_factory=dict)
    predicted_optimal_score: float
    baseline_score: float
    expected_gain_absolute: float
    expected_gain_pct: float
    ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None
    significant_positive_drivers: List[FactorEffect] = Field(default_factory=list)
    harmful_negative_factors: List[FactorEffect] = Field(default_factory=list)
    neutral_factors: List[FactorEffect] = Field(default_factory=list)
    summary_markdown: str = ""
    resolution: int = 8
    strategy: str = "additive"
    screen_best_factor_levels: Dict[str, int] = Field(default_factory=dict)
    screen_best_score: Optional[float] = None
    interaction_2fi_factor_levels: Dict[str, int] = Field(default_factory=dict)
    interaction_2fi_predicted_score: Optional[float] = None


class OptimalPromptFinder:
    """Archival Paper-1 candidate prompt configuration finder from ANOVA results."""

    VALID_STRATEGIES = ("additive", "screen_best", "interaction_2fi", "auto")

    @classmethod
    def _compute_screen_best(
        cls,
        anova_result: ANOVAResult,
        factor_ids: Sequence[str],
        default_levels: Dict[str, int],
        maximize: bool = True,
    ) -> Tuple[Dict[str, int], Optional[float]]:
        """Find the best factor configuration directly observed in the experimental screen."""
        cell_means: Dict[Tuple[int, ...], float] = anova_result.metadata.get(
            "cell_means", {}
        )
        valid_factors: List[str] = anova_result.metadata.get(
            "valid_factors", list(factor_ids)
        )
        if not cell_means or not valid_factors:
            return dict(default_levels), None

        best_key, best_val = (
            max(cell_means.items(), key=lambda kv: kv[1])
            if maximize
            else min(cell_means.items(), key=lambda kv: kv[1])
        )
        levels = dict(default_levels)
        for f_name, lvl in zip(valid_factors, best_key):
            levels[f_name] = int(lvl)
        return levels, float(best_val)

    @classmethod
    def _compute_interaction_2fi_best(
        cls,
        anova_result: ANOVAResult,
        factor_ids: Sequence[str],
        default_levels: Dict[str, int],
        bound_low: float,
        bound_high: float,
        maximize: bool = True,
    ) -> Tuple[Dict[str, int], Optional[float]]:
        """Evaluate the 2-factor interaction response surface over {0, 1}^k."""
        if not factor_ids:
            return dict(default_levels), None

        valid_interactions = [
            inter
            for inter in anova_result.interactions
            if not np.isnan(inter.effect_delta)
        ]
        if not valid_interactions:
            return dict(default_levels), None

        grand_mean = anova_result.metadata.get("grand_mean")
        if grand_mean is None:
            all_means = [
                0.5 * (e.mean_level_0 + e.mean_level_1)
                for e in anova_result.main_effects
            ]
            grand_mean = float(np.mean(all_means)) if all_means else 0.5

        k = len(factor_ids)
        fid_to_idx = {fid: idx for idx, fid in enumerate(factor_ids)}

        beta_main = np.zeros(k, dtype=float)
        for eff in anova_result.main_effects:
            if eff.factor_id in fid_to_idx:
                beta_main[fid_to_idx[eff.factor_id]] = 0.5 * float(
                    eff.mean_level_1 - eff.mean_level_0
                )

        beta_inter = np.zeros((k, k), dtype=float)
        for inter in valid_interactions:
            if inter.factor_1 in fid_to_idx and inter.factor_2 in fid_to_idx:
                i = fid_to_idx[inter.factor_1]
                j = fid_to_idx[inter.factor_2]
                if i > j:
                    i, j = j, i
                beta_inter[i, j] = 0.5 * float(inter.effect_delta)

        if k <= 12:
            grid = np.array(list(itertools.product([0, 1], repeat=k)), dtype=int)
        else:
            candidates = [tuple(default_levels.get(f, 0) for f in factor_ids)]
            base = list(candidates[0])
            for idx in range(k):
                flipped = list(base)
                flipped[idx] = 1 - flipped[idx]
                candidates.append(tuple(flipped))
            grid = np.array(list(set(candidates)), dtype=int)

        Z = 2.0 * grid - 1.0
        lin_part = Z @ beta_main
        quad_part = np.sum((Z @ beta_inter) * Z, axis=1)
        preds = np.clip(float(grand_mean) + lin_part + quad_part, bound_low, bound_high)

        best_idx = int(np.argmax(preds) if maximize else np.argmin(preds))
        best_row = grid[best_idx]
        best_levels = {fid: int(best_row[i]) for i, fid in enumerate(factor_ids)}
        return best_levels, float(preds[best_idx])

    @classmethod
    def find_optimal_prompt(
        cls,
        anova_result: ANOVAResult,
        default_neutral_level: int = 0,
        factor_names_map: Optional[Dict[str, str]] = None,
        maximize: bool = True,
        strategy: str = "additive",
    ) -> OptimalPromptRecommendation:
        """Synthesize archival ANOVA and factor effect estimates into a prompt config."""
        if strategy not in cls.VALID_STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{strategy}'. Must be one of {cls.VALID_STRATEGIES}."
            )

        factor_names_map = factor_names_map or {}
        pos_drivers: List[FactorEffect] = []
        neg_factors: List[FactorEffect] = []
        neutral_factors: List[FactorEffect] = []

        additive_levels: Dict[str, int] = {}
        ordered_factor_ids: List[str] = []

        effects_maximize = anova_result.metadata.get("maximize", True)

        for effect in anova_result.main_effects:
            fid = effect.factor_id
            ordered_factor_ids.append(fid)
            fname = factor_names_map.get(fid, effect.factor_name or fid)
            effect.factor_name = fname

            if maximize == effects_maximize:
                action = effect.action_recommendation
            else:
                action = EffectAnalyzer.resolve_action(
                    effect.effect_delta, effect.is_significant, maximize
                )

            if action == "ENABLE":
                pos_drivers.append(effect)
                additive_levels[fid] = 1
            elif action == "DISABLE":
                neg_factors.append(effect)
                additive_levels[fid] = 0
            else:
                neutral_factors.append(effect)
                additive_levels[fid] = default_neutral_level

        target_min = anova_result.metadata.get("target_min")
        target_max = anova_result.metadata.get("target_max")
        if target_min is None or target_max is None:
            all_means = [e.mean_level_0 for e in anova_result.main_effects] + [
                e.mean_level_1 for e in anova_result.main_effects
            ]
            target_min = min(all_means) if all_means else 0.0
            target_max = max(all_means) if all_means else 1.0

        is_unit_interval = target_min >= 0.0 and target_max <= 1.0
        bound_low = 0.0 if is_unit_interval else float(target_min)
        bound_high = 1.0 if is_unit_interval else float(target_max)

        ols_model = anova_result.metadata.get("ols_model")
        res_resolution = (
            anova_result.alias_structure.resolution
            if anova_result.alias_structure
            else 8
        )

        if ols_model and hasattr(ols_model, "params"):
            params = dict(ols_model.params)
            intercept = float(params.get("Intercept", 0.0))
            predicted_baseline: Optional[float] = None
            model_data = getattr(getattr(ols_model, "model", None), "data", None)
            ols_frame = getattr(model_data, "frame", None)
            if (
                hasattr(ols_model, "predict")
                and isinstance(ols_frame, pd.DataFrame)
                and not ols_frame.empty
            ):
                try:
                    if "__block_var__" in ols_frame.columns:
                        block_levels = ols_frame["__block_var__"].dropna().unique()
                        n_pred = len(block_levels)
                    else:
                        block_levels = None
                        n_pred = 1
                    if n_pred > 0:
                        pred_dict: Dict[str, object] = {}
                        if block_levels is not None:
                            pred_dict["__block_var__"] = block_levels
                        for col in ols_frame.columns:
                            if col in ("__target_metric__", "__block_var__"):
                                continue
                            col_vals = ols_frame[col].dropna().unique()
                            if len(col_vals) == 0:
                                ref_lvl: object = 0
                            elif 0 in col_vals:
                                ref_lvl = 0
                            else:
                                ref_lvl = sorted(col_vals)[0]
                            pred_dict[col] = [ref_lvl] * n_pred
                        preds = np.asarray(
                            ols_model.predict(pd.DataFrame(pred_dict)), dtype=float
                        )
                        if preds.size > 0 and np.all(np.isfinite(preds)):
                            predicted_baseline = float(np.mean(preds))
                            intercept = predicted_baseline
                except Exception:
                    predicted_baseline = None

            factor_param_names: Dict[str, str] = anova_result.metadata.get(
                "factor_param_names", {}
            )

            opt_delta_sum = 0.0
            for effect in pos_drivers:
                param_name = factor_param_names.get(effect.factor_id)
                if param_name in params:
                    opt_delta_sum += float(params[param_name])
                else:
                    opt_delta_sum += float(effect.effect_delta)

            baseline_score = (
                float(np.clip(intercept, bound_low, bound_high))
                if (
                    predicted_baseline is not None
                    or intercept > 0
                    or not is_unit_interval
                )
                else float(
                    anova_result.main_effects[0].mean_level_0
                    if anova_result.main_effects
                    else 0.5
                )
            )
            pred_additive = float(
                np.clip(intercept + opt_delta_sum, bound_low, bound_high)
            )
            se_gain: Optional[float] = (
                float(np.sqrt(sum(e.std_error**2 for e in pos_drivers)))
                if pos_drivers
                else 0.0
            )
        else:
            m0_list = [e.mean_level_0 for e in anova_result.main_effects]
            baseline_score = (
                float(np.mean(m0_list))
                if m0_list
                else (0.5 if is_unit_interval else (bound_low + bound_high) / 2)
            )
            delta_sum = sum(e.effect_delta for e in pos_drivers)
            pred_additive = float(
                np.clip(baseline_score + delta_sum, bound_low, bound_high)
            )
            se_gain = None

        valid_factor_order = anova_result.metadata.get(
            "valid_factors", ordered_factor_ids
        )
        screen_best_levels, screen_best_score = cls._compute_screen_best(
            anova_result=anova_result,
            factor_ids=valid_factor_order,
            default_levels=additive_levels,
            maximize=maximize,
        )
        inter_2fi_levels, inter_2fi_score = cls._compute_interaction_2fi_best(
            anova_result=anova_result,
            factor_ids=valid_factor_order,
            default_levels=additive_levels,
            bound_low=bound_low,
            bound_high=bound_high,
            maximize=maximize,
        )

        resolved_strategy = strategy
        if strategy == "auto":
            max_main = max(
                (abs(e.effect_delta) for e in anova_result.main_effects), default=0.0
            )
            valid_inters = [
                i for i in anova_result.interactions if not np.isnan(i.effect_delta)
            ]
            max_inter = max((abs(i.effect_delta) for i in valid_inters), default=0.0)
            has_strong_epistasis = (max_inter > 0.25 * max_main) or any(
                i.is_significant for i in valid_inters
            )
            if (
                res_resolution >= 5
                and has_strong_epistasis
                and inter_2fi_score is not None
            ):
                resolved_strategy = "interaction_2fi"
            elif has_strong_epistasis and screen_best_score is not None:
                resolved_strategy = "screen_best"
            else:
                resolved_strategy = "additive"

        if resolved_strategy == "screen_best" and screen_best_score is not None:
            optimal_levels = dict(screen_best_levels)
            pred_optimal = float(screen_best_score)
        elif resolved_strategy == "interaction_2fi" and inter_2fi_score is not None:
            optimal_levels = dict(inter_2fi_levels)
            pred_optimal = float(inter_2fi_score)
        else:
            optimal_levels = dict(additive_levels)
            pred_optimal = float(pred_additive)

        expected_gain = (
            (pred_optimal - baseline_score)
            if maximize
            else (baseline_score - pred_optimal)
        )
        if se_gain is not None:
            ci_low: Optional[float] = expected_gain - 1.96 * se_gain
            ci_high: Optional[float] = expected_gain + 1.96 * se_gain
        else:
            ci_low = None
            ci_high = None

        gain_pct = (
            expected_gain / (baseline_score if abs(baseline_score) > 1e-9 else 1.0)
        ) * 100

        summary_md = cls.generate_summary_markdown(
            target_metric=anova_result.target_metric,
            pos_drivers=pos_drivers,
            neg_factors=neg_factors,
            neutral_factors=neutral_factors,
            optimal_levels=optimal_levels,
            baseline_score=baseline_score,
            pred_optimal=pred_optimal,
            expected_gain=expected_gain,
            gain_pct=gain_pct,
            ci_low=ci_low,
            ci_high=ci_high,
            resolution=res_resolution,
            alpha=anova_result.alpha,
            maximize=maximize,
            strategy=resolved_strategy,
            screen_best_levels=screen_best_levels,
            screen_best_score=screen_best_score,
            inter_2fi_levels=inter_2fi_levels,
            inter_2fi_score=inter_2fi_score,
        )

        return OptimalPromptRecommendation(
            target_metric=anova_result.target_metric,
            optimal_factor_levels=optimal_levels,
            factor_names_map=factor_names_map,
            predicted_optimal_score=pred_optimal,
            baseline_score=baseline_score,
            expected_gain_absolute=expected_gain,
            expected_gain_pct=gain_pct,
            ci_lower=ci_low,
            ci_upper=ci_high,
            significant_positive_drivers=pos_drivers,
            harmful_negative_factors=neg_factors,
            neutral_factors=neutral_factors,
            summary_markdown=summary_md,
            resolution=res_resolution,
            strategy=resolved_strategy,
            screen_best_factor_levels=screen_best_levels,
            screen_best_score=screen_best_score,
            interaction_2fi_factor_levels=inter_2fi_levels,
            interaction_2fi_predicted_score=inter_2fi_score,
        )

    @classmethod
    def generate_summary_markdown(
        cls,
        target_metric: str,
        pos_drivers: List[FactorEffect],
        neg_factors: List[FactorEffect],
        neutral_factors: List[FactorEffect],
        optimal_levels: Dict[str, int],
        baseline_score: float,
        pred_optimal: float,
        expected_gain: float,
        gain_pct: float,
        ci_low: Optional[float],
        ci_high: Optional[float],
        resolution: int,
        alpha: float,
        maximize: bool = True,
        strategy: str = "additive",
        screen_best_levels: Optional[Dict[str, int]] = None,
        screen_best_score: Optional[float] = None,
        inter_2fi_levels: Optional[Dict[str, int]] = None,
        inter_2fi_score: Optional[float] = None,
    ) -> str:
        """Format an archival optimization summary with resolution qualifications."""
        direction_label = " (maximize)" if maximize else " (minimize)"
        lines = [
            f"### Optimal Prompt Configuration for `{target_metric}`{direction_label}",
            "",
            f"- **Selection Strategy:** `{strategy}`",
            f"- **Selected Factor Levels:** `{optimal_levels}`",
            f"- **Predicted Optimal Performance:** `{pred_optimal:.4f}`",
            f"- **Baseline Performance:** `{baseline_score:.4f}`",
            f"- **Expected Gain:** `{expected_gain:+.4f}` (`{gain_pct:+.1f}%`)",
        ]

        if ci_low is not None and ci_high is not None:
            lines.append(
                f"- **95% Confidence Interval for Gain:** `[{ci_low:+.4f}, {ci_high:+.4f}]`"
            )

        if screen_best_score is not None and screen_best_levels:
            lines.append(
                f"- **Best Observed in Orthogonal Screen (`screen_best`):** `{screen_best_score:.4f}` at `{screen_best_levels}`"
            )
        if inter_2fi_score is not None and inter_2fi_levels:
            lines.append(
                f"- **2-Factor Interaction Surface Optimum (`interaction_2fi`):** `{inter_2fi_score:.4f}` at `{inter_2fi_levels}`"
            )

        lines.append("")
        if pos_drivers:
            lines.append("#### Exploratory Significant Boosters:")
            for d in pos_drivers:
                lines.append(
                    f"  - **{d.factor_name}** (`{d.factor_id}`): effect = {d.effect_delta:+.4f}, p = {d.p_value:.4g}"
                )
        if neg_factors:
            lines.append("#### Exploratory Harmful Factors:")
            for d in neg_factors:
                lines.append(
                    f"  - **{d.factor_name}** (`{d.factor_id}`): effect = {d.effect_delta:+.4f}, p = {d.p_value:.4g}"
                )
        if neutral_factors:
            lines.append("#### Exploratory Non-Significant Factors:")
            for d in neutral_factors:
                lines.append(
                    f"  - **{d.factor_name}** (`{d.factor_id}`): effect = {d.effect_delta:+.4f} (p = {d.p_value:.4g})"
                )

        return "\n".join(lines)
