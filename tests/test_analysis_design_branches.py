"""Substantive branch-coverage and contract tests for analysis, design, template, and Experiment."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from prompt_prism.analysis._bounded_bounds import (
    _gaffke_mc_fallback,
    _gaffke_weighted_sign_prob,
    cluster_size_skew_ratio,
    estimate_gaffke_ratio_min_n,
    gaffke_p_upper,
    gaffke_ratio_p_upper,
    gaffke_ratio_ucb,
    gaffke_ucb,
    min_bounded_items_for_margin,
)
from prompt_prism.analysis._stability import (
    build_perturbation_drop_frame,
    compute_stability_drop_stats,
    split_reference_environment,
)
from prompt_prism.analysis.contrasts import (
    _exact_unanimous_sign_flip_p,
    _exact_unpaired_separation_p,
    _welch_satterthwaite_df,
    prepare_attribution_dataframe,
    rademacher_sign_flip_p,
)
from prompt_prism.analysis.diagnostics import (
    run_calibrated_attribution_audit,
)
from prompt_prism.analysis.equivalence import (
    PruningFactorSummary,
    _zero_var_ni_p,
    _zero_var_tost_p,
    resolve_bounded_unit_interval,
    resolve_tost_mode,
    select_pruning_factors_with_budget,
    validate_equivalence_parameters,
)
from prompt_prism.core.factors import Factor, FactorSet
from prompt_prism.core.models import RunConfig
from prompt_prism.design.catalog import get_catalog_entry, list_available_plans
from prompt_prism.design.generators import (
    FractionalFactorialGenerator,
    FullFactorialGenerator,
    PlackettBurmanGenerator,
)
from prompt_prism.design.recommender import _min_runs_for_constraints, recommend_design
from prompt_prism.experiment import (
    _build_design_from_str,
    _content_char_length,
    _parse_targets_cell,
)
from prompt_prism.template.composer import PromptComposer, PromptSection, PromptTemplate

# ---------------------------------------------------------------------------
# 1. analysis/_bounded_bounds.py
# ---------------------------------------------------------------------------


def test_bounded_bounds_validation_and_edge_branches(monkeypatch: pytest.MonkeyPatch):
    assert min_bounded_items_for_margin(0.05, 1.0) == 1
    assert min_bounded_items_for_margin(0.05, 1.5) == 1
    with pytest.raises(ValueError, match="alpha must lie"):
        min_bounded_items_for_margin(0.0, 0.05)
    with pytest.raises(ValueError, match="alpha must lie"):
        min_bounded_items_for_margin(float("nan"), 0.05)
    with pytest.raises(ValueError, match="margin must be"):
        min_bounded_items_for_margin(0.05, 0.0)
    with pytest.raises(ValueError, match="margin must be"):
        min_bounded_items_for_margin(0.05, float("inf"))

    # gaffke_p_upper validation & boundary short-circuits
    with pytest.raises(ValueError, match="margin must be finite"):
        gaffke_p_upper([0.0, 0.0], float("nan"))
    with pytest.raises(ValueError, match="upper must be finite"):
        gaffke_p_upper([0.0, 0.0], 0.1, upper=float("inf"))
    with pytest.raises(ValueError, match="non-empty"):
        gaffke_p_upper([], 0.1)
    with pytest.raises(ValueError, match="finite floats"):
        gaffke_p_upper([0.0, float("nan")], 0.1)
    assert gaffke_p_upper([0.0, 0.2], margin=1.5, upper=1.0) == 0.0
    assert gaffke_p_upper([0.0, 0.2], margin=1.0, upper=1.0) == 0.0
    assert gaffke_p_upper([0.2, 0.5], margin=0.1, upper=1.0) == 1.0

    # _gaffke_weighted_sign_prob edge branches (all zero, reversed 2-point Beta, MC fallback)
    assert _gaffke_weighted_sign_prob(np.array([0.0, 0.0]), np.array([1.0, 2.0])) == 1.0
    assert (
        _gaffke_weighted_sign_prob(np.array([-0.5, -0.2]), np.array([1.0, 1.0])) == 0.0
    )
    p_rev = _gaffke_weighted_sign_prob(np.array([0.5, -0.2]), np.array([1.0, 3.0]))
    p_fwd = _gaffke_weighted_sign_prob(np.array([-0.2, 0.5]), np.array([3.0, 1.0]))
    assert p_rev == pytest.approx(p_fwd, abs=1e-12)

    # Trigger deterministic MC fallback via high quadrature error
    import scipy.integrate as sp_integrate

    monkeypatch.setattr(sp_integrate, "quad", lambda *_a, **_kw: (0.0, 1e-2))
    p_mc = _gaffke_weighted_sign_prob(
        np.array([-0.3, -0.1, 0.4]), np.array([4.0, 2.0, 1.0]), seed=7
    )
    assert 0.0 <= p_mc <= 1.0
    p_mc_direct = _gaffke_mc_fallback(
        np.array([-0.5, 0.5]), np.array([2.0, 1.0]), seed=3, n_draws=2000
    )
    assert 0.0 <= p_mc_direct <= 1.0


def test_bounded_bounds_ucb_cluster_ratio_and_min_n():
    # gaffke_ucb validation & constant-at-upper short-circuit
    with pytest.raises(ValueError, match="alpha must lie"):
        gaffke_ucb([0.0, 0.1], alpha=1.0)
    with pytest.raises(ValueError, match="lower"):
        gaffke_ucb([0.0, 0.1], lower=1.0, upper=1.0)
    assert gaffke_ucb([1.0, 1.0], upper=1.0) == 1.0

    # cluster_size_skew_ratio & _validate_cluster_inputs validation
    assert cluster_size_skew_ratio([2.0, 2.0, 8.0]) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="non-empty positive"):
        cluster_size_skew_ratio([])
    with pytest.raises(ValueError, match="non-empty positive"):
        cluster_size_skew_ratio([1.0, 0.0])

    with pytest.raises(ValueError, match="margin must be finite"):
        gaffke_ratio_p_upper([0.0], [1.0], float("inf"))
    with pytest.raises(ValueError, match="upper must be finite"):
        gaffke_ratio_p_upper([0.0], [1.0], 0.1, upper=float("nan"))
    with pytest.raises(ValueError, match="non-empty"):
        gaffke_ratio_p_upper([], [], 0.1)
    with pytest.raises(ValueError, match="must match"):
        gaffke_ratio_p_upper([0.0, 0.0], [1.0], 0.1)
    with pytest.raises(ValueError, match="finite floats"):
        gaffke_ratio_p_upper([float("nan")], [1.0], 0.1)
    with pytest.raises(ValueError, match="strictly positive"):
        gaffke_ratio_p_upper([0.0], [-1.0], 0.1)

    assert gaffke_ratio_p_upper([0.0, 0.0], [1.0, 2.0], margin=1.2, upper=1.0) == 0.0
    assert gaffke_ratio_p_upper([0.0, 0.0], [1.0, 2.0], margin=1.0, upper=1.0) == 0.0
    assert gaffke_ratio_p_upper([0.5, 1.0], [1.0, 2.0], margin=0.2, upper=1.0) == 1.0

    # gaffke_ratio_ucb validation, unequal sizes, and constant-at-upper
    with pytest.raises(ValueError, match="alpha must lie"):
        gaffke_ratio_ucb([0.0], [1.0], alpha=0.0)
    with pytest.raises(ValueError, match="lower"):
        gaffke_ratio_ucb([0.0], [1.0], lower=2.0, upper=1.0)
    assert (
        gaffke_ratio_ucb([1.0, 2.0], [1.0, 2.0], upper=1.0, warn_skewed_clusters=False)
        == 1.0
    )
    ucb_unequal = gaffke_ratio_ucb(
        [0.0, 0.0, 0.5, 0.0],
        [1.0, 2.0, 2.0, 1.0],
        alpha=0.05,
        upper=1.0,
        warn_skewed_clusters=False,
    )
    assert 0.0 < ucb_unequal < 1.0

    # estimate_gaffke_ratio_min_n edge paths: emp >= eps, already passing, max_n cap, unachievable
    assert (
        estimate_gaffke_ratio_min_n(
            [0.5, 0.5], [1.0, 1.0], epsilon=0.2, alpha=0.05, max_n=500
        )
        == 500
    )
    # Zero-var equal sizes closed-form path
    n_zv = estimate_gaffke_ratio_min_n(
        [0.0] * 10, [1.0] * 10, epsilon=0.10, alpha=0.05, max_n=5000
    )
    assert n_zv == min_bounded_items_for_margin(0.05, 0.10)
    # Already passing at rep=1.0
    n_pass = estimate_gaffke_ratio_min_n(
        [0.0] * 50 + [0.1], [1.0] * 51, epsilon=0.20, alpha=0.05, max_n=5000
    )
    assert n_pass == 52
    # max_rep <= 1.0
    assert (
        estimate_gaffke_ratio_min_n(
            [0.0, 0.2, 0.0], [1.0, 2.0, 1.0], epsilon=0.10, alpha=0.05, max_n=3
        )
        == 3
    )
    # Even at max_rep still >= alpha
    assert (
        estimate_gaffke_ratio_min_n(
            [0.0, 0.99, 0.0], [1.0, 1.0, 1.0], epsilon=0.34, alpha=1e-6, max_n=20
        )
        == 20
    )


# ---------------------------------------------------------------------------
# 2. analysis/equivalence.py, analysis/_stability.py & analysis/contrasts.py
# ---------------------------------------------------------------------------


def test_equivalence_helpers_and_pruning_subset_branches():
    # _zero_var_tost_p & _zero_var_ni_p branches
    assert _zero_var_tost_p(0.0, 0.05, 1, bounded_unit_interval=True) == 1.0
    assert _zero_var_tost_p(0.0, 0.05, 50, bounded_unit_interval=False) == 1.0
    assert _zero_var_tost_p(0.05, 0.05, 50, bounded_unit_interval=True) == 1.0
    assert _zero_var_tost_p(0.0, 1.2, 50, bounded_unit_interval=True) == 0.0
    assert 0.0 < _zero_var_tost_p(0.0, 0.10, 30, bounded_unit_interval=True) < 0.05

    assert _zero_var_ni_p(0.0, 0.05, 1, bounded_unit_interval=True) == 1.0
    assert _zero_var_ni_p(0.06, 0.05, 50, bounded_unit_interval=True) == 1.0
    assert _zero_var_ni_p(-0.5, 2.0, 50, bounded_unit_interval=True) == 0.0
    assert 0.0 < _zero_var_ni_p(-0.1, 0.10, 30, bounded_unit_interval=True) < 0.05

    # validate_equivalence_parameters error branches
    with pytest.raises(ValueError, match="alpha"):
        validate_equivalence_parameters(
            alpha=0.5,
            equivalence_margin=0.02,
            targeted_margin=None,
            tost_method="auto",
            max_cumulative_pruning_loss="auto",
        )
    with pytest.raises(ValueError, match="equivalence_margin"):
        validate_equivalence_parameters(
            alpha=0.05,
            equivalence_margin=0.0,
            targeted_margin=None,
            tost_method="auto",
            max_cumulative_pruning_loss="auto",
        )
    with pytest.raises(ValueError, match="targeted_margin"):
        validate_equivalence_parameters(
            alpha=0.05,
            equivalence_margin=0.02,
            targeted_margin=-0.1,
            tost_method="auto",
            max_cumulative_pruning_loss="auto",
        )
    with pytest.raises(ValueError, match="tost_method"):
        validate_equivalence_parameters(
            alpha=0.05,
            equivalence_margin=0.02,
            targeted_margin=None,
            tost_method="invalid",  # type: ignore[arg-type]
            max_cumulative_pruning_loss="auto",
        )
    with pytest.raises(ValueError, match="max_cumulative_pruning_loss"):
        validate_equivalence_parameters(
            alpha=0.05,
            equivalence_margin=0.02,
            targeted_margin=None,
            tost_method="auto",
            max_cumulative_pruning_loss=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="max_cumulative_pruning_loss"):
        validate_equivalence_parameters(
            alpha=0.05,
            equivalence_margin=0.02,
            targeted_margin=None,
            tost_method="auto",
            max_cumulative_pruning_loss=-0.01,
        )

    # resolve_bounded_unit_interval empty & auto-infer False
    with pytest.raises(ValueError, match="no finite numeric"):
        resolve_bounded_unit_interval(pd.DataFrame({"y": [np.nan, np.nan]}), "y", None)
    b_val, inf_flag, warns = resolve_bounded_unit_interval(
        pd.DataFrame({"y": [0.0, 2.5]}), "y", None
    )
    assert b_val is False and inf_flag is False and warns == []
    use_g, r_warns = resolve_tost_mode(False, "auto")
    assert use_g is False and r_warns == []

    # select_pruning_factors_with_budget: unpaired fallback + zero-var + token-cost + unobserved corner
    d_a = PruningFactorSummary(
        factor_id="A",
        oriented_effect=0.0,
        se_item_clustered=0.0,
        pruning_verdict="SAFE_TO_PRUNE",
        token_cost=100,
    )
    d_b = PruningFactorSummary(
        factor_id="B",
        oriented_effect=0.05,
        se_item_clustered=0.02,
        pruning_verdict="SAFE_TO_PRUNE",
        token_cost=10,
    )
    df_full = pd.DataFrame({"A": [1, 1], "B": [1, 0]})
    sel = select_pruning_factors_with_budget(
        [d_a, d_b],
        paired_contrasts_by_factor={},
        df_t_by_factor={"A": 19.0, "B": 19.0},
        df_full=df_full,
        factor_cols=["A", "B"],
        sign=1.0,
        alpha=0.05,
        seed=0,
        use_gaffke_paired=False,
        bounded_unit_interval=False,
        max_cumulative_loss=0.02,
        has_any_token_cost=True,
    )
    assert sel.recommended_prune_factors == ["A"]
    assert any("held back" in w for w in sel.warnings)
    assert any("unobserved" in w for w in sel.warnings)

    # Zero-variance paired contrasts under Student-t mode (se_s <= 1e-12)
    s_zero = pd.Series([0.0] * 10, index=[f"i{i}" for i in range(10)])
    sel_zv = select_pruning_factors_with_budget(
        [d_a],
        paired_contrasts_by_factor={"A": s_zero},
        df_t_by_factor={"A": 9.0},
        df_full=pd.DataFrame({"A": [1, 0]}),
        factor_cols=["A"],
        sign=1.0,
        alpha=0.05,
        seed=0,
        use_gaffke_paired=False,
        bounded_unit_interval=False,
        max_cumulative_loss=0.02,
        has_any_token_cost=False,
    )
    assert sel_zv.recommended_prune_factors == []
    assert sel_zv.joint_pruning_upper_bound == 0.0


def test_stability_and_contrasts_edge_branches():
    # split_reference_environment validation branches
    with pytest.raises(ValueError, match="env_col"):
        split_reference_environment(pd.DataFrame({"y": [1.0]}), "env", "ref")
    with pytest.raises(ValueError, match="no non-null"):
        split_reference_environment(
            pd.DataFrame({"env": [None, np.nan], "y": [1.0, 2.0]}), "env", "ref"
        )
    with pytest.raises(ValueError, match="ref_env"):
        split_reference_environment(
            pd.DataFrame({"env": ["p1", "p2"], "y": [1.0, 2.0]}), "env", "ref"
        )

    # build_perturbation_drop_frame: no paired pert rows within baseline & empty inner merge
    df_all = pd.DataFrame(
        {
            "_prism_item_id": ["i1", "i2"],
            "_prism_env_id": ["ref", "p1"],
            "A": [0, 0],
            "y": [1.0, 0.5],
        }
    )
    df_full_sub = pd.DataFrame({"_prism_item_id": ["i1"], "A": [0], "y": [1.0]})
    res_none, w_none = build_perturbation_drop_frame(
        df_all,
        df_full_sub,
        ["A"],
        "y",
        env_col="env",
        ref_env="ref",
        maximize=True,
        baseline_only_full_set=True,
        has_explicit_baseline=True,
    )
    assert res_none is None and any("No paired perturbation" in w for w in w_none)

    res_empty_merge, _ = build_perturbation_drop_frame(
        df_all,
        df_all,
        ["A"],
        "y",
        env_col="env",
        ref_env="ref",
        maximize=True,
        baseline_only_full_set=False,
        has_explicit_baseline=False,
    )
    assert res_empty_merge is None

    # compute_stability_drop_stats: unbalanced env, disjoint env items, and masked adverse env warning
    rows: List[Dict[str, Any]] = []
    # Factor A: env1 on items 0..7 (strong adverse drop +0.4), env2 on items 8..15 (strong stabilizing -0.4) -> disjoint items
    for i in range(8):
        rows.append(
            {
                "_prism_item_id": f"i{i}",
                "_prism_env_id": "e1",
                "A": 0,
                "B": 0,
                "_stab_drop": 0.0,
            }
        )
        rows.append(
            {
                "_prism_item_id": f"i{i}",
                "_prism_env_id": "e1",
                "A": 1,
                "B": 0,
                "_stab_drop": 0.4 + 0.01 * i,
            }
        )
    for i in range(8, 16):
        rows.append(
            {
                "_prism_item_id": f"i{i}",
                "_prism_env_id": "e2",
                "A": 0,
                "B": 0,
                "_stab_drop": 0.4,
            }
        )
        rows.append(
            {
                "_prism_item_id": f"i{i}",
                "_prism_env_id": "e2",
                "A": 1,
                "B": 0,
                "_stab_drop": 0.0 + 0.01 * (i - 8),
            }
        )
    # Add e3 with only 1 paired item for A -> triggers n_e < 2 unbalanced record
    rows.append(
        {
            "_prism_item_id": "i99",
            "_prism_env_id": "e3",
            "A": 0,
            "B": 0,
            "_stab_drop": 0.0,
        }
    )
    rows.append(
        {
            "_prism_item_id": "i99",
            "_prism_env_id": "e3",
            "A": 1,
            "B": 0,
            "_stab_drop": 0.1,
        }
    )

    entries, stab_warns = compute_stability_drop_stats(
        pd.DataFrame(rows), ["A", "B"], alpha=0.05, equivalence_margin=0.05
    )
    assert entries[0] is not None
    assert entries[1] is None  # B had only level 0 in all envs
    assert any("Excluded perturbation environment" in w for w in stab_warns)
    assert any("disjoint item subsets" in w for w in stab_warns)
    assert any("Exploratory per-environment stability warning" in w for w in stab_warns)

    # Partial cross-env coverage (some items in both envs, some only in one)
    p_rows: List[Dict[str, Any]] = []
    for i in range(4):
        for env_name in ("e1", "e2"):
            p_rows.append(
                {
                    "_prism_item_id": f"p{i}",
                    "_prism_env_id": env_name,
                    "A": 0,
                    "_stab_drop": 0.0,
                }
            )
            p_rows.append(
                {
                    "_prism_item_id": f"p{i}",
                    "_prism_env_id": env_name,
                    "A": 1,
                    "_stab_drop": 0.01 * i,
                }
            )
    # Item p9 only in e1
    p_rows.append(
        {"_prism_item_id": "p9", "_prism_env_id": "e1", "A": 0, "_stab_drop": 0.0}
    )
    p_rows.append(
        {"_prism_item_id": "p9", "_prism_env_id": "e1", "A": 1, "_stab_drop": 0.05}
    )
    _, p_warns = compute_stability_drop_stats(
        pd.DataFrame(p_rows), ["A"], alpha=0.05, equivalence_margin=0.05
    )
    assert any("incomplete cross-environment coverage" in w for w in p_warns)

    # contrasts.py edge math & dataframe sanitization branches
    assert _exact_unanimous_sign_flip_p(1) == 1.0
    assert _exact_unanimous_sign_flip_p(1001) == 0.0
    assert _exact_unpaired_separation_p(0, 5) == 1.0
    assert _exact_unpaired_separation_p(600, 600) == 0.0
    assert _exact_unpaired_separation_p(1, 1005) > 0.0
    assert _welch_satterthwaite_df(0.0, 5, 0.0, 5) == 8.0
    assert _welch_satterthwaite_df(1.0, 1, 0.0, 5) == 4.0
    assert (
        rademacher_sign_flip_p(np.array([0.1, 0.2]), 0.15, 0, np.random.default_rng(0))
        is None
    )

    # prepare_attribution_dataframe sanitization & error branches
    df_dirty = pd.DataFrame(
        {"sample_id": ["s1", None, "s2"], "A": [0, 1, 1], "y": [1.0, 0.5, float("inf")]}
    )
    clean_df, has_s, p_w = prepare_attribution_dataframe(
        df_dirty, ["A"], "y", "sample_id"
    )
    assert has_s is True and len(clean_df) == 2
    assert any("sample_col" in w for w in p_w)
    assert any("non-finite" in w for w in p_w)

    # Missing sample_col fallback
    _, has_s2, p_w2 = prepare_attribution_dataframe(
        pd.DataFrame({"A": [-1, 1], "y": [0.0, 1.0]}), ["A"], "y", "sample_id"
    )
    assert has_s2 is False and any("not found" in w for w in p_w2)

    with pytest.raises(ValueError, match="not found"):
        prepare_attribution_dataframe(
            pd.DataFrame({"y": [1.0]}), ["A"], "y", "sample_id"
        )
    with pytest.raises(ValueError, match="no non-null"):
        prepare_attribution_dataframe(
            pd.DataFrame({"A": [np.nan], "y": [1.0]}), ["A"], "y", "sample_id"
        )
    with pytest.raises(ValueError, match="non-numeric"):
        prepare_attribution_dataframe(
            pd.DataFrame({"A": ["yes", "no"], "y": [1.0, 0.0]}), ["A"], "y", "sample_id"
        )
    with pytest.raises(ValueError, match="non-finite"):
        prepare_attribution_dataframe(
            pd.DataFrame({"A": [0.0, float("inf")], "y": [1.0, 0.0]}),
            ["A"],
            "y",
            "sample_id",
        )
    with pytest.raises(ValueError, match="numeric values"):
        prepare_attribution_dataframe(
            pd.DataFrame({"A": [0, 1], "y": ["bad", "val"]}), ["A"], "y", "sample_id"
        )
    with pytest.raises(ValueError, match="no finite numeric"):
        prepare_attribution_dataframe(
            pd.DataFrame({"A": [0, 1], "y": [float("inf"), float("-inf")]}),
            ["A"],
            "y",
            "sample_id",
        )


# ---------------------------------------------------------------------------
# 3. design/{catalog,generators,recommender}.py
# ---------------------------------------------------------------------------


def test_design_catalog_generators_and_recommender_error_branches():
    # Deprecated plan alias warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        entry = get_catalog_entry("2(11-4)VI")
    assert entry is not None and entry["resolution"] == 5
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert len(list_available_plans()) >= 32

    # FractionalFactorialGenerator validation guards
    with pytest.raises(ValueError, match="base_factors must not be empty"):
        FractionalFactorialGenerator.create(base_factors=[], generators=[])
    with pytest.raises(ValueError, match="Duplicate base_factors"):
        FractionalFactorialGenerator.create(base_factors=["A", "A"], generators=[])
    with pytest.raises(ValueError, match="Unknown source factor"):
        FractionalFactorialGenerator.create(
            base_factors=["A", "B"], generators=["C=AZ"]
        )
    dm_custom = FractionalFactorialGenerator.create(
        base_factors=["A", "B"], generators=["C=AB"]
    )
    assert len(dm_custom.runs) == 4 and dm_custom.factor_ids == ["A", "B", "C"]

    # PlackettBurmanGenerator validation guards
    with pytest.raises(ValueError, match="num_factors must be positive"):
        PlackettBurmanGenerator.create(num_factors=0)
    with pytest.raises(ValueError, match="does not match"):
        PlackettBurmanGenerator.create(num_factors=3, factor_ids=["A", "B"])
    with pytest.raises(ValueError, match="Duplicate factor_ids"):
        PlackettBurmanGenerator.create(num_factors=2, factor_ids=["A", "A"])
    with pytest.raises(ValueError, match="Unsupported runs=10"):
        PlackettBurmanGenerator.create(num_factors=4, runs=10)

    # FullFactorialGenerator validation guards
    with pytest.raises(ValueError, match="does not match"):
        FullFactorialGenerator.create(num_factors=2, factor_ids=["A"])
    with pytest.raises(ValueError, match="must not be empty"):
        FullFactorialGenerator.create(factor_ids=[])
    with pytest.raises(ValueError, match="Duplicate factor_ids"):
        FullFactorialGenerator.create(factor_ids=["A", "A"])
    with pytest.raises(ValueError, match="must be positive"):
        FullFactorialGenerator.create(num_factors=0)
    with pytest.raises(ValueError, match="Must provide either"):
        FullFactorialGenerator.create()
    with pytest.raises(ValueError, match="must equal"):
        FullFactorialGenerator.create(num_factors=2, levels_per_factor=[2])
    with pytest.raises(ValueError, match=">= 1"):
        FullFactorialGenerator.create(num_factors=2, levels_per_factor=[2, 0])

    # Recommender validation & FactorSet / string-name branches
    with pytest.raises(TypeError, match="not bool"):
        recommend_design(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 1"):
        recommend_design(0)
    with pytest.raises(ValueError, match="must not be empty"):
        recommend_design(FactorSet())
    with pytest.raises(ValueError, match="must not be empty"):
        recommend_design([])
    with pytest.raises(ValueError, match="Duplicate factor ID"):
        recommend_design(["A", "A"])
    with pytest.raises(ValueError, match="max_runs"):
        recommend_design(3, max_runs=0)
    with pytest.raises(ValueError, match="min_resolution"):
        recommend_design(3, min_resolution=0)
    assert _min_runs_for_constraints(4, 9) is None

    # Mix short IDs and long string factor names so auto-ID generator skips used IDs
    dm_mix = recommend_design(["A", "long_clause_name", "another_clause"])
    assert dm_mix.factor_ids == ["A", "B", "C"]


# ---------------------------------------------------------------------------
# 4. template/composer.py & experiment.py helpers
# ---------------------------------------------------------------------------


def test_experiment_and_composer_helper_branches():
    # _content_char_length across None, list with tool_calls, non-dict items, and scalars
    assert _content_char_length(None) == 0
    assert (
        _content_char_length(
            [
                {"role": "assistant", "content": None, "tool_calls": [{"name": "t"}]},
                "raw",
            ]
        )
        > 5
    )

    # _parse_targets_cell across None, NaN, empty/literal-none, JSON/Python list, csv/semicolon
    assert _parse_targets_cell(None) == []
    assert _parse_targets_cell(float("nan")) == []
    assert _parse_targets_cell("[]") == []
    assert _parse_targets_cell("['A', 'B']") == ["A", "B"]
    assert _parse_targets_cell("A;B") == ["A", "B"]
    assert _parse_targets_cell("A, B") == ["A", "B"]

    # _build_design_from_str multi-level full factorial and invalid PB
    fset_multi = FactorSet(
        [
            Factor(id="A", name="a", levels=["0", "1", "2"]),
            Factor(id="B", name="b", levels=["0", "1"]),
        ]
    )
    dm_ff = _build_design_from_str("full_factorial", fset_multi)
    assert len(dm_ff.runs) == 6
    with pytest.raises(ValueError, match="Invalid Plackett-Burman"):
        _build_design_from_str("PB-bad", fset_multi)

    # PromptComposer tool_choice / tools precedence, text rendering of message turns, and structured turn normalization
    f_turns = Factor(
        id="T",
        name="Turns",
        levels=[
            [
                {"role": "user", "content": "Hello {{ q }}"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "c1", "name": "ping"}],
                },
                "skip_me",
            ],
            [{"role": "user", "content": "Hi {{ q }}"}],
        ],
    )
    tmpl = PromptTemplate(
        sections=[
            PromptSection(
                id="inactive", content="IGNORED", is_active=False, position=0
            ),
            PromptSection(id="msg_hist", messages_key="hist", position=1),
            PromptSection(id="turns", factor_id="T", interpolate=True, position=2),
            PromptSection(
                id="fallback_factor",
                factor_id="MISSING",
                content="Static {{ x }}",
                interpolate=True,
                position=3,
            ),
        ],
    )
    req_vars = tmpl.required_data_variables(factors=FactorSet([f_turns]))
    assert {"q", "x"}.issubset(req_vars)

    tool_def = [
        {
            "type": "function",
            "function": {"name": "ping", "parameters": {"type": "object"}},
        }
    ]
    composer = PromptComposer(
        tmpl, factors=[f_turns], tools=tool_def, tool_choice="auto"
    )
    rc = RunConfig(run_id=1, factor_levels={}, factor_names={"Turns": 0})
    assert composer._resolve_level_code(f_turns, rc) == 0
    rc_id_in_names = RunConfig(run_id=2, factor_levels={}, factor_names={"T": 1})
    assert composer._resolve_level_code(f_turns, rc_id_in_names) == 1
    rc_default = RunConfig(run_id=3, factor_levels={}, factor_names={})
    assert (
        composer._resolve_level_code(f_turns, rc_default) == f_turns.default_level_code
    )

    # compose_tools & compose_tool_choice precedence
    assert composer.compose_tools(tools=tool_def) == tool_def
    assert composer.compose_tools() == tool_def
    assert composer.compose_tool_choice(tool_choice="none") == "none"
    assert composer.compose_tool_choice() == "auto"

    composer_no_tools = PromptComposer(tmpl, factors=[f_turns])
    assert composer_no_tools.compose_tools(data={"tools": tool_def}) == tool_def
    assert (
        composer_no_tools.compose_tool_choice(
            data={"tools": tool_def, "tool_choice": "required"}
        )
        == "required"
    )

    text_out = composer.compose_text(
        rc,
        data={
            "q": "world",
            "x": "42",
            "hist": [{"role": "user", "content": "Prior"}],
        },
    )
    assert "Prior" in text_out and "Hello world" in text_out and "ping" in text_out

    # _normalize_structured_turn edge cases: missing content, None content, empty str, structured blocks
    assert (
        composer._normalize_structured_turn({"role": "user"}, sec=None, data={}) is None
    )
    assert composer._normalize_structured_turn(
        {"role": "tool", "tool_call_id": "1"}, sec=None, data={}
    ) == {
        "role": "tool",
        "tool_call_id": "1",
        "content": "",
    }
    assert (
        composer._normalize_structured_turn(
            {"role": "user", "content": None}, sec=None, data={}
        )
        is None
    )
    assert (
        composer._normalize_structured_turn(
            {"role": "user", "content": "   "}, sec=None, data={}
        )
        is None
    )
    assert composer._normalize_structured_turn(
        {"role": "tool", "tool_call_id": "1", "content": "  "}, sec=None, data={}
    ) == {
        "role": "tool",
        "tool_call_id": "1",
        "content": "",
    }
    block_msg = composer._normalize_structured_turn(
        {"role": "user", "content": [{"type": "text", "text": "hi"}]}, sec=None, data={}
    )
    assert block_msg is not None and isinstance(block_msg["content"], list)

    # End-to-end diagnostic audit formatting with markdown lines when stability & noise floor present
    df_diag = pd.DataFrame(
        {
            "run_id": [1, 1, 2, 2, 3, 3, 4, 4] * 3,
            "sample_id": [f"s{i}" for i in range(6) for _ in range(4)],
            "A": [0, 0, 1, 1] * 6,
            "B": [0, 1, 0, 1] * 6,
            "score": [0.5, 0.5, 0.8, 0.8] * 6,
        }
    )
    audit = run_calibrated_attribution_audit(
        df_diag,
        factor_cols=["A", "B"],
        target_col="score",
        bounded_unit_interval=True,
        strict_orthogonality=False,
        n_sign_flip=50,
    )
    assert "PromptPrism Calibrated Attribution" in audit.to_markdown()
