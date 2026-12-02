"""
Diagnostic and Effect Visualizations (Main Effects, Pareto Chart, 2-Factor Interactions, ASCII Pareto).
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    from ..analysis.anova import ANOVAResult
    from ..analysis.diagnostics import CalibratedAttributionAudit

HAS_MATPLOTLIB: bool = importlib.util.find_spec("matplotlib") is not None

ENABLE_COLOR = "#2b8a3e"
DISABLE_COLOR = "#c92a2a"
CONFLICT_COLOR = "#e67700"

_ACTIVE_VERDICTS = frozenset(
    {"KEEP", "KEEP_TARGETED", "REMOVE_HARMFUL", "CONFLICT_REVIEW"}
)


def _load_matplotlib_oo() -> Optional[Tuple[Any, Any]]:
    """Lazily import OO matplotlib Figure and Agg canvas without touching global pyplot state."""
    if not HAS_MATPLOTLIB:
        return None
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError:
        return None
    return Figure, FigureCanvasAgg


def _is_calibrated_audit(result: Any) -> bool:
    """Detect whether ``result`` is a ``CalibratedAttributionAudit`` without eager imports."""
    return hasattr(result, "factors") and hasattr(result, "noise_floor")


def _action_color(action: str, neutral: str) -> str:
    """Map a legacy FactorEffect.action_recommendation onto its plot color.

    Both main-effects and Pareto plots share this mapping so they agree on direction.
    """
    if action == "ENABLE":
        return ENABLE_COLOR
    if action == "DISABLE":
        return DISABLE_COLOR
    return neutral


def _verdict_color(verdict: str, neutral: str) -> str:
    """Map a CalibratedFactorDiagnostic.pruning_verdict onto its plot color."""
    if verdict in ("KEEP", "KEEP_TARGETED"):
        return ENABLE_COLOR
    if verdict == "REMOVE_HARMFUL":
        return DISABLE_COLOR
    if verdict == "CONFLICT_REVIEW":
        return CONFLICT_COLOR
    return neutral


def _finite_float(val: Any) -> Optional[float]:
    """Return float(val) when finite, otherwise None."""
    if val is None:
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _extract_effect_rows(
    result: Union[CalibratedAttributionAudit, ANOVAResult],
    *,
    neutral_color: str,
) -> Tuple[str, float, float, bool, Optional[float], List[dict[str, Any]]]:
    """Normalize either a CalibratedAttributionAudit or legacy ANOVAResult for plotting."""
    if _is_calibrated_audit(result):
        rows: List[dict[str, Any]] = []
        for f in result.factors:  # type: ignore[union-attr]
            label = (
                f"{f.factor_name} ({f.factor_id})"
                if f.factor_name and f.factor_name != f.factor_id
                else f.factor_id
            )
            display_name = f.factor_name if f.factor_name else f.factor_id
            rows.append(
                {
                    "factor_id": f.factor_id,
                    "factor_name": display_name,
                    "label": label,
                    "mean_0": f.mean_level_0,
                    "mean_1": f.mean_level_1,
                    "delta": f.effect_delta,
                    "t_stat": f.t_statistic,
                    "color": _verdict_color(f.pruning_verdict, neutral=neutral_color),
                    "subtitle": (
                        f"{label}\nΔ={f.effect_delta:+.3f} "
                        f"(q={f.q_value_bh:.3g}, {f.pruning_verdict})"
                    ),
                    "is_highlighted": f.pruning_verdict in _ACTIVE_VERDICTS,
                    "badge": f" [{f.pruning_verdict}]",
                }
            )
        df_res = float(max(1, int(result.n_items) - 1))  # type: ignore[union-attr]
        eq_margin = float(result.equivalence_margin)  # type: ignore[union-attr]
        return (
            str(result.target_metric),
            float(result.alpha),
            df_res,
            True,
            eq_margin,
            rows,
        )

    if hasattr(result, "main_effects"):
        rows = []
        for e in result.main_effects:  # type: ignore[union-attr]
            label = f"{e.factor_name} ({e.factor_id})"
            rows.append(
                {
                    "factor_id": e.factor_id,
                    "factor_name": e.factor_name,
                    "label": label,
                    "mean_0": e.mean_level_0,
                    "mean_1": e.mean_level_1,
                    "delta": e.effect_delta,
                    "t_stat": e.t_statistic,
                    "color": _action_color(
                        e.action_recommendation, neutral=neutral_color
                    ),
                    "subtitle": (
                        f"{label}\nΔ={e.effect_delta:+.3f} (p={e.p_value:.3g})"
                    ),
                    "is_highlighted": bool(e.is_significant),
                    "badge": " [*** SIG ***]" if e.is_significant else "",
                }
            )
        raw_df = float(getattr(result, "residual_df", 0.0))
        df_res = raw_df if raw_df > 0 else 30.0
        return (
            str(result.target_metric),
            float(result.alpha),
            df_res,
            False,
            None,
            rows,
        )

    raise TypeError(
        "Expected a CalibratedAttributionAudit or ANOVAResult, "
        f"got {type(result).__name__}."
    )


def _save_figure(fig: Any, save_path: Union[str, Path]) -> None:
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), bbox_inches="tight", dpi=300)


def plot_main_effects(
    result: Union[CalibratedAttributionAudit, ANOVAResult],
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Optional[Any]:
    """Generate a Main Effects Plot showing response changes from Level 0 to Level 1 per factor.

    Accepts either a ``CalibratedAttributionAudit`` (recommended) or a legacy ``ANOVAResult``.
    Uses matplotlib's object-oriented ``Figure`` / ``FigureCanvasAgg`` API without touching
    global ``pyplot`` backend state.

    Returns:
        A ``matplotlib.figure.Figure`` instance, or ``None`` if matplotlib is unavailable
        or ``result`` contains no factors/effects.
    """
    mpl = _load_matplotlib_oo()
    if mpl is None:
        return None
    Figure, FigureCanvasAgg = mpl

    target_metric, _, _, _, _, rows_data = _extract_effect_rows(
        result, neutral_color="#495057"
    )
    if not rows_data:
        return None

    n_factors = len(rows_data)
    cols = min(4, n_factors)
    rows = int(np.ceil(n_factors / cols))
    fig_size = figsize if figsize is not None else (cols * 3.5, rows * 3.0)

    fig = Figure(figsize=fig_size)
    FigureCanvasAgg(fig)
    axes = fig.subplots(rows, cols, sharey=True, squeeze=False)
    overall_title = title or f"Main Effects Plot for {target_metric}"
    fig.suptitle(overall_title, fontsize=14, fontweight="bold", y=1.02)

    all_means = [
        v
        for item in rows_data
        for v in (_finite_float(item["mean_0"]), _finite_float(item["mean_1"]))
        if v is not None
    ]
    if all_means:
        y_min, y_max = min(all_means), max(all_means)
        y_pad = max(0.05, (y_max - y_min) * 0.15) if y_max != y_min else 0.1
    else:
        y_min, y_max, y_pad = 0.0, 1.0, 0.1

    for idx, item in enumerate(rows_data):
        r = idx // cols
        c = idx % cols
        ax = axes[r][c]

        x_vals = [0, 1]
        y_vals = [item["mean_0"], item["mean_1"]]

        ax.plot(
            x_vals,
            y_vals,
            marker="o",
            linewidth=2.5,
            markersize=8,
            color=item["color"],
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["0 (Off)", "1 (On)"], fontsize=9)
        ax.set_title(item["subtitle"], fontsize=10, fontweight="medium")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_ylim(y_min - y_pad, y_max + y_pad)

        if c == 0:
            ax.set_ylabel(target_metric, fontsize=10)

    for idx in range(n_factors, rows * cols):
        r = idx // cols
        c = idx % cols
        fig.delaxes(axes[r][c])

    fig.tight_layout()
    if save_path is not None:
        _save_figure(fig, save_path)
    return fig


def plot_pareto_effects(
    result: Union[CalibratedAttributionAudit, ANOVAResult],
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Optional[Any]:
    """Generate a Pareto Chart of factor effects with a significance or equivalence threshold line.

    Accepts either a ``CalibratedAttributionAudit`` (recommended) or a legacy ``ANOVAResult``.
    Plots ``|t-statistic|`` when all factors have finite t-statistics, and falls back to
    ``|effect_delta|`` when any factor has a ``None`` or non-finite (``NaN``/``inf``)
    t-statistic (for example, unanimous zero-variance contrasts).

    Returns:
        A ``matplotlib.figure.Figure`` instance, or ``None`` if matplotlib is unavailable
        or ``result`` contains no factors/effects.
    """
    mpl = _load_matplotlib_oo()
    if mpl is None:
        return None
    Figure, FigureCanvasAgg = mpl

    target_metric, alpha, df_res, is_audit, eq_margin, rows_data = _extract_effect_rows(
        result, neutral_color="#868e96"
    )
    if not rows_data:
        return None

    all_t_finite = all(_finite_float(item["t_stat"]) is not None for item in rows_data)
    fig_size = figsize if figsize is not None else (8.0, 5.0)
    fig = Figure(figsize=fig_size)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)

    if all_t_finite:
        sorted_rows = sorted(
            rows_data,
            key=lambda item: (
                abs(float(item["t_stat"])),
                abs(_finite_float(item["delta"]) or 0.0),
            ),
            reverse=False,
        )
        bar_vals = [abs(float(item["t_stat"])) for item in sorted_rows]
        x_label = "|Standardized Effect (t-value)|"
    else:
        sorted_rows = sorted(
            rows_data,
            key=lambda item: (
                abs(_finite_float(item["delta"]) or 0.0),
                abs(_finite_float(item["t_stat"]) or 0.0),
            ),
            reverse=False,
        )
        bar_vals = [abs(_finite_float(item["delta"]) or 0.0) for item in sorted_rows]
        x_label = "|Effect Δ| (non-finite or zero-variance t-statistic present)"

    names = [item["label"] for item in sorted_rows]
    colors = [item["color"] for item in sorted_rows]

    y_pos = np.arange(len(names))
    ax.barh(y_pos, bar_vals, color=colors, height=0.6, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlabel(x_label, fontsize=11, fontweight="medium")
    ax.set_title(
        title or f"Pareto Chart of Effects ({target_metric})",
        fontsize=13,
        fontweight="bold",
    )
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)

    if all_t_finite:
        from scipy import stats

        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_res))
        ax.axvline(
            t_crit,
            color="#d9480f",
            linestyle="--",
            linewidth=2,
            label=f"Significance (α={alpha}, t={t_crit:.2f})",
        )
        ax.legend(loc="lower right")
    elif is_audit and eq_margin is not None and math.isfinite(eq_margin):
        ax.axvline(
            eq_margin,
            color="#d9480f",
            linestyle="--",
            linewidth=2,
            label=f"Equivalence margin (|Δ|={eq_margin:.4g})",
        )
        ax.legend(loc="lower right")

    fig.tight_layout()
    if save_path is not None:
        _save_figure(fig, save_path)
    return fig


def plot_interaction_effects(
    anova_result: ANOVAResult,
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Optional[Any]:
    """Generate a 2-Factor Interaction Plot grid from a legacy ``ANOVAResult``.

    Non-finite (``NaN``/``inf``) interactions (e.g. from missing factorial cells) are
    filtered out before plotting.

    Returns:
        A ``matplotlib.figure.Figure`` instance, or ``None`` if matplotlib is unavailable
        or no finite 2-factor interactions are present.
    """
    mpl = _load_matplotlib_oo()
    if mpl is None:
        return None
    Figure, FigureCanvasAgg = mpl

    valid_interactions = [
        inter
        for inter in anova_result.interactions
        if all(
            _finite_float(v) is not None
            for v in (
                inter.effect_delta,
                inter.mean_00,
                inter.mean_01,
                inter.mean_10,
                inter.mean_11,
            )
        )
    ]
    if not valid_interactions:
        return None

    top_int = valid_interactions[:6]
    n_int = len(top_int)
    cols = min(3, n_int)
    rows = int(np.ceil(n_int / cols))
    fig_size = figsize if figsize is not None else (cols * 4.0, rows * 3.2)

    fig = Figure(figsize=fig_size)
    FigureCanvasAgg(fig)
    axes = fig.subplots(rows, cols, sharey=True, squeeze=False)
    fig.suptitle(
        title or f"2-Factor Interaction Plots ({anova_result.target_metric})",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    for idx, inter in enumerate(top_int):
        r = idx // cols
        c = idx % cols
        ax = axes[r][c]

        f1, f2 = inter.factor_1, inter.factor_2
        y_f2_0 = [inter.mean_00, inter.mean_10]
        y_f2_1 = [inter.mean_01, inter.mean_11]

        ax.plot(
            [0, 1], y_f2_0, marker="o", linewidth=2, label=f"{f2}=0", color="#1c7ed6"
        )
        ax.plot(
            [0, 1],
            y_f2_1,
            marker="s",
            linewidth=2,
            linestyle="--",
            label=f"{f2}=1",
            color="#f76707",
        )

        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"{f1}=0", f"{f1}=1"], fontsize=9)
        ax.set_title(f"{f1} × {f2}\n(Δ={inter.effect_delta:+.3f})", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8, loc="best")

        if c == 0:
            ax.set_ylabel(anova_result.target_metric, fontsize=10)

    for idx in range(n_int, rows * cols):
        r = idx // cols
        c = idx % cols
        fig.delaxes(axes[r][c])

    fig.tight_layout()
    if save_path is not None:
        _save_figure(fig, save_path)
    return fig


def _format_t_cell(t_val: Any) -> str:
    """Format a t-statistic value cleanly for ASCII output, guarding None/NaN/inf."""
    if t_val is None:
        return f"{'N/A':>7}"
    try:
        fval = float(t_val)
    except (TypeError, ValueError):
        return f"{'N/A':>7}"
    if math.isnan(fval):
        return f"{'NaN':>7}"
    if math.isinf(fval):
        return f"{'inf':>7}"
    return f"{abs(fval):>7.2f}"


def generate_ascii_pareto(
    result: Union[CalibratedAttributionAudit, ANOVAResult],
    max_width: int = 40,
) -> str:
    """Generate an ASCII Pareto chart for terminal or text summary display.

    Accepts either a ``CalibratedAttributionAudit`` (recommended) or a legacy ``ANOVAResult``.
    Safely guards ``None``, ``NaN``, and ``inf`` t-statistics by scaling bars on
    ``|effect_delta|`` when any t-statistic is non-finite.
    """
    target_metric, _, _, _, _, rows_data = _extract_effect_rows(
        result, neutral_color="#868e96"
    )
    if not rows_data:
        return "No effects computed."

    width = max(1, int(max_width))
    all_t_finite = all(_finite_float(item["t_stat"]) is not None for item in rows_data)

    if all_t_finite:
        sorted_rows = sorted(
            rows_data,
            key=lambda item: (
                abs(float(item["t_stat"])),
                abs(_finite_float(item["delta"]) or 0.0),
            ),
            reverse=True,
        )
        mags = [abs(float(item["t_stat"])) for item in sorted_rows]
    else:
        sorted_rows = sorted(
            rows_data,
            key=lambda item: (
                abs(_finite_float(item["delta"]) or 0.0),
                _finite_float(item["t_stat"]) is not None,
                abs(_finite_float(item["t_stat"]) or 0.0),
            ),
            reverse=True,
        )
        mags = [abs(_finite_float(item["delta"]) or 0.0) for item in sorted_rows]

    max_mag = max(mags) if mags else 0.0
    lines = [
        f"=== Pareto Chart of Standardized Effects ({target_metric}) ===",
        "Factor ID | Name                     | Effect Δ | t-value | Chart",
        "----------+--------------------------+----------+---------+-----------------------------------------",
    ]

    for item, mag in zip(sorted_rows, mags):
        bar_len = int((mag / max_mag) * width) if max_mag > 0.0 else 0
        symbol = "█" if item["is_highlighted"] else "░"
        bar = symbol * bar_len
        delta_val = _finite_float(item["delta"])
        delta_str = f"{delta_val:>+8.4f}" if delta_val is not None else f"{'NaN':>8}"
        t_str = _format_t_cell(item["t_stat"])
        lines.append(
            f"   {item['factor_id']:<6} | {item['factor_name'][:24]:<24} | "
            f"{delta_str} | {t_str} | {bar}{item['badge']}"
        )

    return "\n".join(lines)
