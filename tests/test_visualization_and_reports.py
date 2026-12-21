"""
Tests for Visualization module (`plot_main_effects`, `plot_pareto_effects`, `generate_ascii_pareto`).
"""

import subprocess
import sys

import pytest

import prompt_prism.visualization.plots as plots_mod
from prompt_prism.analysis.diagnostics import (
    CalibratedAttributionAudit,
    CalibratedFactorDiagnostic,
    NoiseFloorSummary,
)
from prompt_prism.visualization.plots import (
    generate_ascii_pareto,
    plot_main_effects,
    plot_pareto_effects,
)


def _sample_calibrated_audit(
    *, include_none_t: bool = False
) -> CalibratedAttributionAudit:
    return CalibratedAttributionAudit(
        target_metric="exact_match",
        maximize=True,
        alpha=0.05,
        equivalence_margin=0.02,
        n_items=60,
        n_runs=8,
        noise_floor=NoiseFloorSummary(
            n_items=60,
            rms_observed=0.18,
            rms_item_noise=0.02,
            rms_signal_corrected=0.178,
            noise_variance_share_pct=1.2,
            small_sample_warning=True,
        ),
        factors=[
            CalibratedFactorDiagnostic(
                factor_id="A",
                factor_name="persona",
                mean_level_0=0.45,
                mean_level_1=0.75,
                effect_delta=0.30,
                oriented_effect=0.30,
                se_item_clustered=0.0 if include_none_t else 0.03,
                t_statistic=None if include_none_t else 10.0,
                p_value_clustered=1e-6,
                q_value_bh=3e-6,
                ci95_low=0.24,
                ci95_high=0.36,
                tost_p_value=1.0,
                pruning_verdict="KEEP",
            ),
            CalibratedFactorDiagnostic(
                factor_id="B",
                factor_name="harmful_clause",
                mean_level_0=0.65,
                mean_level_1=0.45,
                effect_delta=-0.20,
                oriented_effect=-0.20,
                se_item_clustered=0.03,
                t_statistic=-6.67,
                p_value_clustered=1e-5,
                q_value_bh=1.5e-5,
                ci95_low=-0.26,
                ci95_high=-0.14,
                tost_p_value=1.0,
                pruning_verdict="REMOVE_HARMFUL",
            ),
            CalibratedFactorDiagnostic(
                factor_id="C",
                factor_name="dead_bloat",
                mean_level_0=0.60,
                mean_level_1=0.60,
                effect_delta=0.0,
                oriented_effect=0.0,
                se_item_clustered=0.004,
                t_statistic=0.0,
                p_value_clustered=1.0,
                q_value_bh=1.0,
                ci95_low=-0.008,
                ci95_high=0.008,
                tost_p_value=0.001,
                pruning_verdict="SAFE_TO_PRUNE",
            ),
            CalibratedFactorDiagnostic(
                factor_id="D",
                factor_name="conflict_clause",
                mean_level_0=0.50,
                mean_level_1=0.55,
                effect_delta=0.05,
                oriented_effect=0.05,
                se_item_clustered=0.02,
                t_statistic=2.5,
                p_value_clustered=0.015,
                q_value_bh=0.02,
                ci95_low=0.01,
                ci95_high=0.09,
                tost_p_value=0.9,
                pruning_verdict="CONFLICT_REVIEW",
            ),
        ],
    )


@pytest.mark.viz
def test_plots_calibrated_audit_and_lazy_oo_matplotlib_no_pyplot(tmp_path, capsys):
    audit = _sample_calibrated_audit(include_none_t=False)
    main_path = tmp_path / "audit_main.png"
    pareto_path = tmp_path / "audit_pareto.png"

    fig_main = plot_main_effects(audit, save_path=main_path, figsize=(9.5, 3.5))
    fig_pareto = plot_pareto_effects(audit, save_path=pareto_path, figsize=(8.5, 4.5))
    ascii_out = generate_ascii_pareto(audit)

    assert "findfont" not in capsys.readouterr().err
    assert fig_main is not None and main_path.exists()
    assert fig_pareto is not None and pareto_path.exists()
    assert "persona" in ascii_out
    assert "[KEEP]" in ascii_out
    assert "[REMOVE_HARMFUL]" in ascii_out
    assert "[SAFE_TO_PRUNE]" in ascii_out
    assert "[CONFLICT_REVIEW]" in ascii_out

    # Subprocess check: importing plots.py does NOT import matplotlib, and plotting NEVER imports pyplot!
    script = (
        "import sys, tempfile\n"
        "from pathlib import Path\n"
        "import prompt_prism.visualization.plots as p\n"
        "assert 'matplotlib' not in sys.modules, 'matplotlib imported eagerly'\n"
        "from prompt_prism.analysis.diagnostics import (\n"
        "    CalibratedAttributionAudit, CalibratedFactorDiagnostic, NoiseFloorSummary\n"
        ")\n"
        "audit = CalibratedAttributionAudit(\n"
        "    target_metric='acc', n_items=30, n_runs=4,\n"
        "    noise_floor=NoiseFloorSummary(n_items=30, rms_observed=0.1, rms_item_noise=0.01, rms_signal_corrected=0.09, noise_variance_share_pct=1.0, small_sample_warning=True),\n"
        "    factors=[CalibratedFactorDiagnostic(factor_id='A', factor_name='f1', mean_level_0=0.4, mean_level_1=0.7, effect_delta=0.3, oriented_effect=0.3, se_item_clustered=0.05, t_statistic=6.0, p_value_clustered=0.001, q_value_bh=0.001, ci95_low=0.2, ci95_high=0.4, tost_p_value=1.0, pruning_verdict='KEEP')],\n"
        ")\n"
        "txt = p.generate_ascii_pareto(audit)\n"
        "assert 'matplotlib' not in sys.modules\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    fig = p.plot_main_effects(audit, save_path=Path(td) / 'm.png')\n"
        "    assert fig is not None\n"
        "    fig2 = p.plot_pareto_effects(audit, save_path=Path(td) / 'p.png')\n"
        "    assert fig2 is not None\n"
        "assert 'matplotlib.pyplot' not in sys.modules, 'pyplot leaked'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "findfont" not in proc.stderr


@pytest.mark.viz
def test_plots_guard_none_nan_inf_t_stat_empty_and_invalid_input(tmp_path):
    # 1. CalibratedAttributionAudit with t_statistic=None (zero-variance separation)
    audit_zero_var = _sample_calibrated_audit(include_none_t=True)
    ascii_zero = generate_ascii_pareto(audit_zero_var)
    assert "N/A" in ascii_zero
    assert "persona" in ascii_zero
    fig_zero = plot_pareto_effects(
        audit_zero_var, save_path=tmp_path / "zero_var_pareto.png"
    )
    assert fig_zero is not None

    # 2. NaN and inf t-statistics in CalibratedAttributionAudit render cleanly without crashing
    audit_bad_t = _sample_calibrated_audit(include_none_t=False)
    audit_bad_t.factors[0].t_statistic = float("nan")
    audit_bad_t.factors[1].t_statistic = float("inf")
    ascii_bad = generate_ascii_pareto(audit_bad_t)
    assert "NaN" in ascii_bad
    assert "inf" in ascii_bad
    assert plot_pareto_effects(audit_bad_t) is not None

    # 3. Empty factor list returns None / friendly ASCII string
    empty_audit = audit_zero_var.model_copy(update={"factors": []})
    assert plot_main_effects(empty_audit) is None
    assert plot_pareto_effects(empty_audit) is None
    assert generate_ascii_pareto(empty_audit) == "No effects computed."

    # 4. Non-audit object raises TypeError
    with pytest.raises(TypeError, match="CalibratedAttributionAudit"):
        generate_ascii_pareto(object())  # type: ignore[arg-type]


def test_plots_return_none_when_has_matplotlib_false(monkeypatch):
    audit = _sample_calibrated_audit(include_none_t=False)
    monkeypatch.setattr(plots_mod, "HAS_MATPLOTLIB", False)
    assert plot_main_effects(audit) is None
    assert plot_pareto_effects(audit) is None
    assert "Pareto Chart of Standardized Effects" in generate_ascii_pareto(audit)
