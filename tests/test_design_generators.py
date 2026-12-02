"""
Unit tests for Fractional Factorial, Plackett-Burman, Full Factorial, Catalog, and Recommender.
"""

import numpy as np
import pytest

from prompt_prism.core.factors import Factor, FactorSet
from prompt_prism.design.aliasing import AliasStructure
from prompt_prism.design.catalog import (
    CATALOG_DESIGNS,
    get_catalog_entry,
    list_available_plans,
)
from prompt_prism.design.generators import (
    FractionalFactorialGenerator,
    FullFactorialGenerator,
    PlackettBurmanGenerator,
)
from prompt_prism.design.recommender import recommend_design


def test_catalog_plans_exist():
    assert len(CATALOG_DESIGNS) == 27
    plans_5 = list_available_plans(num_factors=5)
    assert len(plans_5) >= 2
    plan_ids = [p["plan_id"] for p in plans_5]
    assert "2(5-1)V" in plan_ids
    assert "2(5-2)III" in plan_ids


def test_get_catalog_entry_returns_defensive_copy():
    entry = get_catalog_entry("2(5-1)V")
    assert entry is not None
    entry["runs"] = 999
    entry["generators"].append("Z=AB")
    entry["base_factors"].clear()

    fresh = get_catalog_entry("2(5-1)V")
    assert fresh is not None
    assert fresh["runs"] == 16
    assert fresh["generators"] == ["E=ABCD"]
    assert fresh["base_factors"] == ["A", "B", "C", "D"]
    assert CATALOG_DESIGNS["2(5-1)V"]["runs"] == 16

    plans = list_available_plans(num_factors=5)
    plans[0]["generators"].append("MUTATED=AB")
    assert "MUTATED=AB" not in CATALOG_DESIGNS[plans[0]["plan_id"]]["generators"]


def test_fractional_factorial_2_5_minus_1():
    design = FractionalFactorialGenerator.from_plan_id("2(5-1)V")
    assert design.plan_id == "2(5-1)V"
    assert design.num_factors == 5
    assert design.num_runs == 16
    assert design.resolution == 5
    assert design.factor_ids == ["A", "B", "C", "D", "E"]

    df = design.to_dataframe()
    assert len(df) == 16
    assert set(df.columns) >= {"run_id", "A", "B", "C", "D", "E", "combination"}

    # Test balance: each factor has exactly 8 runs at 0 and 8 runs at 1
    for col in ["A", "B", "C", "D", "E"]:
        counts = df[col].value_counts().to_dict()
        assert counts[0] == 8
        assert counts[1] == 8

    # Test orthogonality in {-1, +1} space
    X = np.where(df[["A", "B", "C", "D", "E"]].values == 1, 1, -1)
    XTX = X.T @ X
    expected_diag = 16 * np.eye(5)
    np.testing.assert_array_equal(XTX, expected_diag)

    # The generated fraction must match the catalog's positive defining relation.
    # With the public 0/1 representation converted as z=2x-1, ABCDE is +1.
    assert np.all(np.prod(X, axis=1) == 1)


def test_fractional_factorial_2_7_minus_4():
    design = FractionalFactorialGenerator.from_plan_id("2(7-4)III")
    assert design.num_factors == 7
    assert design.num_runs == 8
    assert design.resolution == 3
    df = design.to_dataframe()
    assert len(df) == 8

    # Check orthogonality
    X = np.where(df[design.factor_ids].values == 1, 1, -1)
    XTX = X.T @ X
    expected_diag = 8 * np.eye(7)
    np.testing.assert_array_equal(XTX, expected_diag)


def test_fractional_factorial_saturated_2_15_minus_11():
    design = FractionalFactorialGenerator.from_plan_id("2(15-11)III")
    assert design.num_factors == 15
    assert design.num_runs == 16
    assert design.resolution == 3
    df = design.to_dataframe()
    assert len(df) == 16

    X = np.where(df[design.factor_ids].values == 1, 1, -1)
    XTX = X.T @ X
    expected_diag = 16 * np.eye(15)
    np.testing.assert_array_equal(XTX, expected_diag)


def test_from_plan_id_custom_factor_ids_and_run_factor_names():
    custom_ids = ["F1", "F2", "F3", "F4"]
    custom_names = ["persona", "cot", "json_mode", "rules"]
    design = FractionalFactorialGenerator.from_plan_id(
        "2(4-1)IV",
        factor_names=custom_names,
        factor_ids=custom_ids,
    )
    assert design.factor_ids == custom_ids
    assert design.factor_names == custom_names
    assert design.generators == ["F4=F1 F2 F3"]
    assert AliasStructure(design.generators).resolution == 4

    df = design.to_dataframe()
    X = 2 * df[custom_ids].values - 1
    assert np.all(np.prod(X, axis=1) == 1)
    np.testing.assert_array_equal(X.T @ X, 8 * np.eye(4))

    for run in design.runs:
        assert run.factor_names == {
            custom_names[i]: run.factor_levels[custom_ids[i]] for i in range(4)
        }
        assert run.get_level("persona") == run.get_level("F1")

    with pytest.raises(ValueError, match="requires 4 factors"):
        FractionalFactorialGenerator.from_plan_id("2(4-1)IV", factor_ids=["F1", "F2"])

    with pytest.raises(ValueError, match="Duplicate factor_ids"):
        FractionalFactorialGenerator.from_plan_id(
            "2(4-1)IV", factor_ids=["F1", "F1", "F3", "F4"]
        )


def test_run_config_factor_names_and_padding_all_generators():
    ff = FractionalFactorialGenerator.from_plan_id(
        "2(4-1)IV", factor_names=["alpha", "beta"]
    )
    assert ff.factor_names == ["alpha", "beta", "Factor_C", "Factor_D"]
    assert ff.runs[0].factor_names["alpha"] == ff.runs[0].factor_levels["A"]
    assert ff.runs[0].factor_names["Factor_D"] == ff.runs[0].factor_levels["D"]

    pb = PlackettBurmanGenerator.create(
        num_factors=5, factor_names=["p1", "p2"], runs=8
    )
    assert pb.factor_names == ["p1", "p2", "Factor_C", "Factor_D", "Factor_E"]
    for run in pb.runs:
        assert run.factor_names == {
            pb.factor_names[i]: run.factor_levels[pb.factor_ids[i]] for i in range(5)
        }
        assert run.get_level("p1") == run.get_level("A")

    full = FullFactorialGenerator.create(num_factors=3, factor_names=["first_clause"])
    assert full.factor_names == ["first_clause", "Factor_B", "Factor_C"]
    for run in full.runs:
        assert run.factor_names == {
            full.factor_names[i]: run.factor_levels[full.factor_ids[i]]
            for i in range(3)
        }
        assert run.get_level("first_clause") == run.get_level("A")


def test_plackett_burman_generator():
    pb12 = PlackettBurmanGenerator.create(num_factors=10)
    assert pb12.num_factors == 10
    assert pb12.num_runs == 12
    df = pb12.to_dataframe()
    assert len(df) == 12

    # Check balance: each factor has 6 runs at 1 and 6 runs at 0
    for col in pb12.factor_ids:
        counts = df[col].value_counts().to_dict()
        assert counts[0] == 6
        assert counts[1] == 6

    # Check orthogonality
    X = np.where(df[pb12.factor_ids].values == 1, 1, -1)
    XTX = X.T @ X
    expected_diag = 12 * np.eye(10)
    np.testing.assert_array_equal(XTX, expected_diag)


def test_plackett_burman_rejects_silent_truncation():
    with pytest.raises(ValueError, match="supports at most 7 factors"):
        PlackettBurmanGenerator.create(num_factors=10, runs=8)

    with pytest.raises(ValueError, match="supports at most 7 factors"):
        PlackettBurmanGenerator.create(factor_ids=[f"F{i}" for i in range(10)], runs=8)

    with pytest.raises(ValueError, match="up to 23 factors"):
        PlackettBurmanGenerator.create(num_factors=24)

    with pytest.raises(ValueError, match="does not match"):
        PlackettBurmanGenerator.create(num_factors=5, factor_ids=["A", "B"])


def test_full_factorial_generator():
    ff = FullFactorialGenerator.create(num_factors=3)
    assert ff.num_factors == 3
    assert ff.num_runs == 8
    df = ff.to_dataframe()
    assert len(df) == 8

    ff_mixed = FullFactorialGenerator.create(num_factors=3, levels_per_factor=[2, 3, 2])
    assert ff_mixed.num_runs == 12
    assert ff_mixed.num_factors == 3

    with pytest.raises(ValueError, match="levels_per_factor"):
        FullFactorialGenerator.create(num_factors=3, levels_per_factor=[2, 3])

    with pytest.raises(ValueError, match="levels_per_factor"):
        FullFactorialGenerator.create(num_factors=3, levels_per_factor=[])


def test_recommend_design():
    # 5 factors with max_runs=16 -> 2(5-1)V
    d1 = recommend_design(factors=5, max_runs=16)
    assert d1.num_runs == 16
    assert d1.resolution == 5

    # 7 factors with max_runs=8 -> 2(7-4)III
    d2 = recommend_design(factors=7, max_runs=8)
    assert d2.num_runs == 8
    assert d2.num_factors == 7

    # 10 factors with PB preferred -> PB-12
    d3 = recommend_design(factors=10, prefer_plackett_burman=True)
    assert d3.num_runs == 12


def test_recommend_design_avoids_2k_blowup_and_fixes_4_factor_res_v():
    # Previously crashed PB(runs=18) -> swallowed -> 2^12 = 4,096 FullFactorial!
    d12 = recommend_design(factors=12, max_runs=18)
    assert d12.plan_id == "PB-16"
    assert d12.num_runs == 16
    assert d12.num_factors == 12
    assert d12.resolution == 3
    assert d12.factor_ids == [FactorSet.generate_doe_id(i) for i in range(12)]

    # Non-PB max_runs with prefer_plackett_burman picks largest valid PB <= max_runs
    d10 = recommend_design(factors=10, max_runs=15, prefer_plackett_burman=True)
    assert d10.plan_id == "PB-12"
    assert d10.num_runs == 12
    assert d10.num_factors == 10

    # 4 factors, max_runs=16, min_resolution=5 -> 16-run FullFactorial (Res VIII), NOT 2(4-1)IV
    d4_res5 = recommend_design(factors=4, max_runs=16, min_resolution=5)
    assert d4_res5.plan_id == "FullFactorial-2^4"
    assert d4_res5.num_runs == 16
    assert d4_res5.resolution == 8

    # 4 factors, max_runs=8 -> 2(4-1)IV
    d4_res4 = recommend_design(factors=4, max_runs=8)
    assert d4_res4.plan_id == "2(4-1)IV"
    assert d4_res4.num_runs == 8
    assert d4_res4.resolution == 4

    # 8 factors, max_runs=14 -> PB-12 (not exceeding max_runs with 16-run 2(8-4)IV)
    d8 = recommend_design(factors=8, max_runs=14)
    assert d8.plan_id == "PB-12"
    assert d8.num_runs == 12


def test_recommend_design_preserves_custom_factor_ids():
    fset_5 = FactorSet(
        [
            Factor.binary("persona", id="F1"),
            Factor.binary("cot", id="F2"),
            Factor.binary("json_fmt", id="F3"),
            Factor.binary("rules", id="F4"),
            Factor.binary("tone", id="F5"),
        ]
    )
    d_cat = recommend_design(factors=fset_5, max_runs=16)
    assert d_cat.plan_id == "2(5-1)V"
    assert d_cat.factor_ids == ["F1", "F2", "F3", "F4", "F5"]
    assert d_cat.factor_names == ["persona", "cot", "json_fmt", "rules", "tone"]
    assert d_cat.runs[0].get_level("persona") == d_cat.runs[0].get_level("F1")

    fset_4 = FactorSet([Factor.binary(f"rule_{i}", id=f"X{i}") for i in range(1, 5)])
    d_ff = recommend_design(factors=fset_4, max_runs=16, min_resolution=5)
    assert d_ff.plan_id == "FullFactorial-2^4"
    assert d_ff.factor_ids == ["X1", "X2", "X3", "X4"]

    fset_12 = FactorSet(
        [Factor.binary(f"clause_{i}", id=f"C{i}") for i in range(1, 13)]
    )
    d_pb = recommend_design(factors=fset_12, max_runs=18)
    assert d_pb.plan_id == "PB-16"
    assert d_pb.factor_ids == [f"C{i}" for i in range(1, 13)]


def test_recommend_design_unsatisfiable_constraints_raise_value_error():
    with pytest.raises(ValueError, match="Minimum runs needed: 16"):
        recommend_design(factors=12, max_runs=12)

    with pytest.raises(ValueError, match="Minimum runs needed: 16"):
        recommend_design(factors=4, max_runs=8, min_resolution=5)

    with pytest.raises(ValueError, match="Minimum runs needed: 4096"):
        recommend_design(factors=12, max_runs=18, min_resolution=4)

    with pytest.raises(ValueError, match="Minimum runs needed: 12"):
        recommend_design(factors=10, max_runs=8, prefer_plackett_burman=True)

    with pytest.raises(ValueError, match="Minimum runs needed: 8"):
        recommend_design(factors=3, max_runs=4, min_resolution=4)

    with pytest.raises(ValueError, match="Minimum runs needed: 4096"):
        recommend_design(factors=12, min_resolution=5)

    with pytest.raises(ValueError, match="maximum achievable resolution"):
        recommend_design(factors=4, min_resolution=9)
