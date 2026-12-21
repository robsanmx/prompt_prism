"""
Comprehensive tests for `recommend_design()` across k=1..23, min_resolution=3/4/5,
max_runs constraints, prefer_plackett_burman, k=12..16 32-run Res IV catalog plans,
and k=17..23 fold-over Plackett-Burman designs.
"""

from __future__ import annotations

import numpy as np
import pytest

from prompt_prism.core.factors import Factor, FactorSet
from prompt_prism.design.recommender import recommend_design


@pytest.mark.parametrize("k", list(range(1, 24)))
def test_recommend_design_min_resolution_4_succeeds_for_k_1_to_23(k: int):
    """recommend_design(k, min_resolution=4) produces an orthogonal Res >= IV design for all k=1..23."""
    design = recommend_design(factors=k, min_resolution=4)
    assert design.num_factors == k
    assert design.resolution is not None and design.resolution >= 4

    if k <= 3:
        assert design.plan_id == f"FullFactorial-2^{k}"
        assert design.num_runs == 1 << k
    elif 12 <= k <= 16:
        assert design.num_runs == 32
        assert design.resolution == 4
        assert design.plan_id == f"2({k}-{k - 5})IV"
    elif 17 <= k <= 19:
        assert design.num_runs == 40
        assert design.resolution == 4
        assert design.plan_id == "PB-20-Foldover"
    elif 20 <= k <= 23:
        assert design.num_runs == 48
        assert design.resolution == 4
        assert design.plan_id == "PB-24-Foldover"

    df = design.to_dataframe()
    X = np.where(df[design.factor_ids].values == 1, 1.0, -1.0)
    np.testing.assert_array_almost_equal(X.T @ X, design.num_runs * np.eye(k))


@pytest.mark.parametrize("k", [12, 13, 14, 15, 16])
def test_k12_to_k16_unconstrained_upgrades_to_32_run_res4_and_respects_budget_caps(
    k: int,
):
    """Unconstrained k=12..16 selects 32-run Res IV; max_runs=16 or prefer_plackett_burman stays compact."""
    d_default = recommend_design(factors=k, max_runs=None)
    assert d_default.num_runs == 32
    assert d_default.resolution == 4
    assert d_default.plan_id == f"2({k}-{k - 5})IV"

    d_pb = recommend_design(factors=k, prefer_plackett_burman=True)
    assert d_pb.resolution == 3
    if k <= 15:
        assert d_pb.plan_id == "PB-16"
        assert d_pb.num_runs == 16
    else:
        assert d_pb.plan_id == "PB-20"
        assert d_pb.num_runs == 20

    if k <= 15:
        d_cap16 = recommend_design(factors=k, max_runs=16)
        assert d_cap16.num_runs == 16
        assert d_cap16.resolution == 3
        if k == 15:
            assert d_cap16.plan_id == "2(15-11)III"
        else:
            assert d_cap16.plan_id == "PB-16"

    with pytest.raises(ValueError, match="Minimum runs needed: 32"):
        recommend_design(factors=k, max_runs=16, min_resolution=4)


def test_recommend_design_min_resolution_5_and_tight_foldover_errors():
    """Verify min_resolution=5 for k=1..11 and exact minimum-run errors for k>=12."""
    for k in range(1, 12):
        d = recommend_design(factors=k, min_resolution=5)
        assert d.num_factors == k
        assert d.resolution is not None and d.resolution >= 5

    # k=12..16 have no Res V catalog plan -> fails explicitly
    with pytest.raises(ValueError, match="Minimum runs needed: 4096"):
        recommend_design(factors=12, min_resolution=5)

    # k=17..19 with min_resolution=4 and max_runs=32 reports Minimum runs needed: 40
    with pytest.raises(ValueError, match="Minimum runs needed: 40"):
        recommend_design(factors=18, max_runs=32, min_resolution=4)

    # k=20..23 with min_resolution=4 and max_runs=40 reports Minimum runs needed: 48
    with pytest.raises(ValueError, match="Minimum runs needed: 48"):
        recommend_design(factors=21, max_runs=40, min_resolution=4)

    # k=18 with min_resolution=4 and max_runs=40 succeeds with PB-20-Foldover
    d18 = recommend_design(factors=18, max_runs=40, min_resolution=4)
    assert d18.plan_id == "PB-20-Foldover"
    assert d18.num_runs == 40
    assert d18.resolution == 4


def test_recommend_design_preserves_custom_factor_set_on_res4_and_foldover():
    """Custom FactorSet IDs and names propagate cleanly into 32-run Res IV and fold-over PB."""
    fset_14 = FactorSet(
        [Factor.binary(f"clause_{i}", id=f"F{i}") for i in range(1, 15)]
    )
    d14 = recommend_design(factors=fset_14, min_resolution=4)
    assert d14.plan_id == "2(14-9)IV"
    assert d14.factor_ids == [f"F{i}" for i in range(1, 15)]
    assert d14.factor_names == [f"clause_{i}" for i in range(1, 15)]

    fset_18 = FactorSet([Factor.binary(f"rule_{i}", id=f"R{i}") for i in range(1, 19)])
    d18 = recommend_design(factors=fset_18, min_resolution=4)
    assert d18.plan_id == "PB-20-Foldover"
    assert d18.factor_ids == [f"R{i}" for i in range(1, 19)]
    assert d18.factor_names == [f"rule_{i}" for i in range(1, 19)]
