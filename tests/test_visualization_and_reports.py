"""
Tests for Visualization and Reporting modules.
"""

import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

import prompt_prism.visualization.plots as plots_mod
from prompt_prism.analysis.anova import ANOVAEngine, ANOVAResult
from prompt_prism.analysis.diagnostics import (
    CalibratedAttributionAudit,
    CalibratedFactorDiagnostic,
    NoiseFloorSummary,
)
from prompt_prism.analysis.effects import FactorEffect, InteractionEffect
from prompt_prism.analysis.optimizer import OptimalPromptFinder
from prompt_prism.core.models import ExperimentResults, Trial
from prompt_prism.design.generators import FractionalFactorialGenerator
from prompt_prism.reporting.reporter import AnalysisReport
from prompt_prism.visualization.plots import (
    generate_ascii_pareto,
    plot_interaction_effects,
    plot_main_effects,
    plot_pareto_effects,
)


@pytest.fixture
def sample_anova_result():
    design = FractionalFactorialGenerator.from_plan_id("2(5-1)V")
    base_df = design.to_dataframe()

    records = []
    np.random.seed(42)
    for s_id in range(8):
        for _, row in base_df.iterrows():
            a, b, c, d, e = row["A"], row["B"], row["C"], row["D"], row["E"]
            score = 0.5 + 0.3 * a - 0.2 * b + 0.1 * c + np.random.normal(0, 0.05)
            records.append(
                {
                    "run_id": row["run_id"],
                    "sample_id": s_id,
                    "A": a,
                    "B": b,
                    "C": c,
                    "D": d,
                    "E": e,
                    "accuracy": float(np.clip(score, 0.0, 1.0)),
                }
            )
    df = pd.DataFrame(records)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return ANOVAEngine.run_anova(
            data=df,
            factor_cols=["A", "B", "C", "D", "E"],
            target_col="accuracy",
            include_interactions=True,
        )


@pytest.mark.viz
@pytest.mark.legacy
def test_plot_main_effects(sample_anova_result, tmp_path, capsys):
    save_file = str(tmp_path / "main_effects.png")
    fig = plot_main_effects(sample_anova_result, save_path=save_file)
    assert fig is not None
    assert (tmp_path / "main_effects.png").exists()
    assert "findfont" not in capsys.readouterr().err


@pytest.mark.viz
@pytest.mark.legacy
def test_plot_pareto_effects(sample_anova_result, tmp_path, capsys):
    save_file = str(tmp_path / "pareto.png")
    fig = plot_pareto_effects(sample_anova_result, save_path=save_file)
    assert fig is not None
    assert (tmp_path / "pareto.png").exists()
    assert "findfont" not in capsys.readouterr().err


@pytest.mark.viz
@pytest.mark.legacy
def test_plot_interaction_effects(sample_anova_result, tmp_path):
    save_file = str(tmp_path / "interactions.png")
    fig = plot_interaction_effects(sample_anova_result, save_path=save_file)
    assert fig is not None
    assert (tmp_path / "interactions.png").exists()


@pytest.mark.legacy
def test_generate_ascii_pareto(sample_anova_result):
    ascii_chart = generate_ascii_pareto(sample_anova_result)
    assert "Pareto Chart of Standardized Effects" in ascii_chart
    assert "Factor ID" in ascii_chart
    assert "accuracy" in ascii_chart


@pytest.mark.legacy
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_analysis_report_export(sample_anova_result, tmp_path):
    opt = OptimalPromptFinder.find_optimal_prompt(sample_anova_result)
    report = AnalysisReport(
        anova_result=sample_anova_result,
        optimal_recommendation=opt,
        title="Sample Experiment Report",
    )

    md = report.to_markdown(save_path=tmp_path / "report.md")
    html = report.to_html(save_path=tmp_path / "report.html")

    assert "# Sample Experiment Report" in md
    assert "Evidence Tier: predicted" in md
    assert "pooled-RCBD" in md
    assert "Factor Main Effects Ranking" in md
    assert "Analysis of Variance (ANOVA) Table" in md
    assert "MUST ENABLE" not in md
    assert "MUST REMOVE/DISABLE" not in md
    assert "Recommended to Omit to Save Tokens" not in md
    assert "<!DOCTYPE html>" in html
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "report.html").exists()


@pytest.mark.legacy
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_report_direction_consistency(tmp_path):
    # R19: Verify section 1 recommendation and section 2 action badges agree for maximize & minimize
    design = FractionalFactorialGenerator.from_plan_id("2(5-1)V")
    base_df = design.to_dataframe()
    records = []
    np.random.seed(42)
    for s_id in range(5):
        for _, row in base_df.iterrows():
            a, b = row["A"], row["B"]
            # A increases toxicity, B decreases toxicity
            tox = 0.5 + 0.3 * a - 0.25 * b + np.random.normal(0, 0.02)
            records.append(
                {
                    "run_id": row["run_id"],
                    "sample_id": s_id,
                    "A": a,
                    "B": b,
                    "C": row["C"],
                    "D": row["D"],
                    "E": row["E"],
                    "toxicity": float(np.clip(tox, 0.0, 1.0)),
                }
            )

    trials = [
        Trial(
            trial_id=f"t_{i}",
            run_id=r["run_id"],
            sample_id=r["sample_id"],
            factor_levels={
                "A": r["A"],
                "B": r["B"],
                "C": r["C"],
                "D": r["D"],
                "E": r["E"],
            },
            metrics={"toxicity": r["toxicity"]},
        )
        for i, r in enumerate(records)
    ]
    exp_res = ExperimentResults(experiment_id="exp_tox", design=design, trials=trials)

    # 1. Maximize report
    rep_max = AnalysisReport.generate(
        experiment_results=exp_res,
        target_metric="toxicity",
        maximize=True,
    )
    md_max = rep_max.to_markdown()
    assert "🟢 ENABLE" in md_max
    assert "**A**" in md_max
    assert rep_max.optimal_recommendation.optimal_factor_levels["A"] == 1
    assert rep_max.optimal_recommendation.optimal_factor_levels["B"] == 0

    # 2. Minimize report
    rep_min = AnalysisReport.generate(
        experiment_results=exp_res,
        target_metric="toxicity",
        maximize=False,
    )
    md_min = rep_min.to_markdown()
    assert "🟢 ENABLE" in md_min
    assert "**B**" in md_min
    assert rep_min.optimal_recommendation.optimal_factor_levels["B"] == 1
    assert rep_min.optimal_recommendation.optimal_factor_levels["A"] == 0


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
@pytest.mark.legacy
def test_plots_guard_none_nan_inf_t_stat_and_nan_interactions(tmp_path):
    # 1. CalibratedAttributionAudit with t_statistic=None (zero-variance separation)
    audit_zero_var = _sample_calibrated_audit(include_none_t=True)
    ascii_zero = generate_ascii_pareto(audit_zero_var)
    assert "N/A" in ascii_zero
    assert "persona" in ascii_zero
    fig_zero = plot_pareto_effects(
        audit_zero_var, save_path=tmp_path / "zero_var_pareto.png"
    )
    assert fig_zero is not None

    # 2. Legacy ANOVAResult with NaN and inf t-statistics does not crash
    bad_t_anova = ANOVAResult(
        target_metric="score",
        formula="score ~ C(A) + C(B) + C(C)",
        main_effects=[
            FactorEffect(
                factor_id="A",
                factor_name="nan_factor",
                mean_level_0=0.5,
                mean_level_1=0.8,
                effect_delta=0.3,
                relative_change_pct=60.0,
                t_statistic=float("nan"),
                p_value=0.5,
                is_significant=False,
            ),
            FactorEffect(
                factor_id="B",
                factor_name="inf_factor",
                mean_level_0=0.5,
                mean_level_1=0.9,
                effect_delta=0.4,
                relative_change_pct=80.0,
                t_statistic=float("inf"),
                p_value=0.001,
                is_significant=True,
                action_recommendation="ENABLE",
            ),
            FactorEffect(
                factor_id="C",
                factor_name="finite_factor",
                mean_level_0=0.5,
                mean_level_1=0.6,
                effect_delta=0.1,
                relative_change_pct=20.0,
                t_statistic=2.5,
                p_value=0.02,
                is_significant=True,
                action_recommendation="ENABLE",
            ),
        ],
        interactions=[
            InteractionEffect(
                factor_1="A",
                factor_2="B",
                effect_delta=float("nan"),
                is_synergistic=False,
                is_antagonistic=False,
                mean_00=0.5,
                mean_01=0.6,
                mean_10=0.7,
                mean_11=float("nan"),
            )
        ],
    )
    ascii_bad = generate_ascii_pareto(bad_t_anova)
    assert "NaN" in ascii_bad
    assert "inf" in ascii_bad
    assert plot_pareto_effects(bad_t_anova) is not None
    # All interactions are NaN -> plot_interaction_effects returns None
    assert plot_interaction_effects(bad_t_anova) is None

    # Adding one valid interaction plots cleanly while filtering NaN interaction
    bad_t_anova.interactions.append(
        InteractionEffect(
            factor_1="B",
            factor_2="C",
            effect_delta=0.15,
            is_synergistic=True,
            is_antagonistic=False,
            mean_00=0.4,
            mean_01=0.5,
            mean_10=0.6,
            mean_11=0.9,
        )
    )
    assert plot_interaction_effects(bad_t_anova) is not None


@pytest.mark.legacy
def test_plots_return_none_when_has_matplotlib_false(sample_anova_result, monkeypatch):
    monkeypatch.setattr(plots_mod, "HAS_MATPLOTLIB", False)
    assert plot_main_effects(sample_anova_result) is None
    assert plot_pareto_effects(sample_anova_result) is None
    assert plot_interaction_effects(sample_anova_result) is None


@pytest.mark.legacy
def test_analysis_report_deprecation_none_anova_and_html_xss_escape():
    with pytest.warns(DeprecationWarning, match="AnalysisReport"):
        report = AnalysisReport(
            anova_result=None,
            title='XSS <script>alert("owned")</script>',
        )

    md = report.to_markdown()
    assert "Evidence Tier: predicted" in md
    assert "**Model R²:** `N/A`" in md

    html_out = report.to_html()
    assert "<script>" not in html_out
    assert "&lt;script&gt;alert(&quot;owned&quot;)&lt;/script&gt;" in html_out
