"""
Design Property Tests: Orthogonality, balance, defining relations, and resolution verification for all DoE generators.
"""

import numpy as np

from prompt_prism.design.aliasing import AliasStructure
from prompt_prism.design.catalog import CATALOG_DESIGNS
from prompt_prism.design.generators import (
    PB_GENERATING_VECTORS,
    FractionalFactorialGenerator,
    PlackettBurmanGenerator,
)


def test_all_catalog_designs_orthogonal():
    """Verify that every single catalog fractional factorial design matrix is orthogonal."""
    for plan_id, entry in CATALOG_DESIGNS.items():
        design = FractionalFactorialGenerator.from_plan_id(plan_id)
        df = design.to_dataframe()
        factor_cols = design.factor_ids

        # Map {0, 1} to {-1, +1}
        X = np.where(df[factor_cols].values == 1, 1, -1)
        XTX = X.T @ X

        expected_diag = design.num_runs * np.eye(design.num_factors)
        np.testing.assert_array_almost_equal(
            XTX,
            expected_diag,
            err_msg=f"Plan {plan_id} is NOT orthogonal: off-diagonal elements detected.",
        )


def test_all_catalog_designs_positive_defining_relations_and_all_ones_corner():
    """Verify positive defining relations under z=2x-1 and presence of all-1s corner on all 32 catalog plans."""
    assert len(CATALOG_DESIGNS) == 32

    for plan_id, entry in CATALOG_DESIGNS.items():
        design = FractionalFactorialGenerator.from_plan_id(plan_id)
        df = design.to_dataframe()
        factor_cols = design.factor_ids
        X_bin = df[factor_cols].values

        # The principal (positive) fraction must contain the all-1s treatment combination
        assert any(
            np.all(row == 1) for row in X_bin
        ), f"Plan {plan_id} is missing the all-1s corner (principal positive fraction)."

        # Every word in the full defining relation must evaluate to +1 under z = 2*x - 1
        alias = AliasStructure(entry["generators"])
        for word in alias.defining_relation:
            word_cols = list(word)
            X_word = df[word_cols].values
            assert np.all(
                np.prod(2 * X_word - 1, axis=1) == 1
            ), f"Plan {plan_id} failed positive defining relation on word '{word}'."


def test_signed_fold_over_generators_produce_expected_fraction_signs():
    """Verify negative/fold-over generators generate the complementary -1 defining relation."""
    d_neg = FractionalFactorialGenerator.create(
        base_factors=["A", "B", "C"],
        generators=["D=-ABC"],
        all_factors=["A", "B", "C", "D"],
    )
    df_neg = d_neg.to_dataframe()
    X_neg = df_neg[["A", "B", "C", "D"]].values
    assert np.all(np.prod(2 * X_neg - 1, axis=1) == -1)
    assert not any(np.all(row == 1) for row in X_neg)

    # Two negative generators multiply to a positive generalized interaction (ADEF = +1)
    d_two = FractionalFactorialGenerator.create(
        base_factors=["A", "B", "C", "D"],
        generators=["E=-ABC", "F=-BCD"],
        all_factors=["A", "B", "C", "D", "E", "F"],
    )
    df_two = d_two.to_dataframe()
    assert np.all(np.prod(2 * df_two[["A", "B", "C", "E"]].values - 1, axis=1) == -1)
    assert np.all(np.prod(2 * df_two[["B", "C", "D", "F"]].values - 1, axis=1) == -1)
    assert np.all(np.prod(2 * df_two[["A", "D", "E", "F"]].values - 1, axis=1) == 1)


def test_catalog_resolution_matches_label():
    """Verify that computed resolution matches the catalog entry's resolution and Roman numeral in plan_id."""
    roman_to_int = {
        "III": 3,
        "IV": 4,
        "V": 5,
        "VI": 6,
        "VII": 7,
        "VIII": 8,
    }

    for plan_id, entry in CATALOG_DESIGNS.items():
        generators = entry.get("generators", [])
        if not generators:
            continue

        alias = AliasStructure(generators)
        computed_res = alias.resolution
        declared_res = entry["resolution"]

        # Check declared resolution
        assert (
            computed_res == declared_res
        ), f"Plan {plan_id}: computed resolution {computed_res} != declared resolution {declared_res}"

        # Check Roman numeral suffix in plan_id
        for roman, val in roman_to_int.items():
            if plan_id.endswith(roman):
                assert (
                    computed_res == val
                ), f"Plan {plan_id}: label suffix {roman} (={val}) != computed resolution {computed_res}"
                break


def test_all_pb_designs_orthogonal():
    """Verify that all Plackett-Burman designs (N = 8, 12, 16, 20, 24) are strictly orthogonal."""
    for n in sorted(PB_GENERATING_VECTORS.keys()):
        pb = PlackettBurmanGenerator.create(runs=n)
        df = pb.to_dataframe()
        factor_cols = pb.factor_ids

        X = np.where(df[factor_cols].values == 1, 1, -1)
        XTX = X.T @ X

        expected_diag = n * np.eye(pb.num_factors)
        np.testing.assert_array_almost_equal(
            XTX,
            expected_diag,
            err_msg=f"Plackett-Burman N={n} is NOT orthogonal.",
        )


def test_pb_run_count_and_balance():
    """Verify PB designs have shape (N, N-1) and each column has balanced 0s and 1s."""
    for n in sorted(PB_GENERATING_VECTORS.keys()):
        pb = PlackettBurmanGenerator.create(runs=n)
        df = pb.to_dataframe()
        assert pb.num_runs == n
        assert pb.num_factors == n - 1
        assert len(df) == n

        for col in pb.factor_ids:
            counts = df[col].value_counts().to_dict()
            assert counts[0] == n // 2
            assert counts[1] == n // 2


def _assert_resolution_iv_matrix(X: np.ndarray, label: str) -> None:
    """Assert balance, orthogonality (X^T X = N I), and zero main-effect-to-2FI correlation."""
    n_runs, k = X.shape
    np.testing.assert_array_almost_equal(
        np.sum(X, axis=0),
        np.zeros(k),
        err_msg=f"{label}: columns are not balanced",
    )
    np.testing.assert_array_almost_equal(
        X.T @ X,
        n_runs * np.eye(k),
        err_msg=f"{label}: main effects are not orthogonal",
    )
    # Every main effect X[:, c] must be strictly orthogonal to every 2FI X[:, a] * X[:, b] (a < b)
    for a in range(k):
        for b in range(a + 1, k):
            two_fi = X[:, a] * X[:, b]
            dots = np.abs(X.T @ two_fi)
            assert (
                float(np.max(dots)) == 0.0
            ), f"{label}: main effect confounded with 2FI ({a}, {b}), max|dot|={np.max(dots)}"


def test_new_k12_to_k16_res4_catalog_plans_orthogonal_balanced_and_exact_res4():
    """Verify the 5 new 32-run Resolution IV plans (k=12..16) satisfy exact Res IV."""
    expected_plans = [
        ("2(12-7)IV", 12),
        ("2(13-8)IV", 13),
        ("2(14-9)IV", 14),
        ("2(15-10)IV", 15),
        ("2(16-11)IV", 16),
    ]
    for plan_id, k in expected_plans:
        design = FractionalFactorialGenerator.from_plan_id(plan_id)
        assert design.num_factors == k
        assert design.num_runs == 32
        assert design.resolution == 4
        df = design.to_dataframe()
        X = np.where(df[design.factor_ids].values == 1, 1.0, -1.0)
        _assert_resolution_iv_matrix(X, plan_id)


def test_pb_foldover_designs_exact_orthogonality_balance_and_resolution_iv():
    """Verify PlackettBurmanGenerator.create_foldover() across all sizes and k=17..23 (40/48 runs)."""
    import pytest

    for base_n in sorted(PB_GENERATING_VECTORS.keys()):
        total_runs = 2 * base_n
        fold = PlackettBurmanGenerator.create_foldover(runs=total_runs)
        assert fold.num_runs == total_runs
        assert fold.num_factors == base_n - 1
        assert fold.resolution == 4
        assert fold.plan_id == f"PB-{base_n}-Foldover"
        df = fold.to_dataframe()
        X = np.where(df[fold.factor_ids].values == 1, 1.0, -1.0)
        _assert_resolution_iv_matrix(X, f"PB-{base_n}-Foldover")

    for k in range(17, 24):
        fold_k = PlackettBurmanGenerator.create_foldover(num_factors=k)
        expected_runs = 40 if k <= 19 else 48
        assert fold_k.num_factors == k
        assert fold_k.num_runs == expected_runs
        assert fold_k.resolution == 4
        df_k = fold_k.to_dataframe()
        X_k = np.where(df_k[fold_k.factor_ids].values == 1, 1.0, -1.0)
        _assert_resolution_iv_matrix(X_k, f"PB-Foldover k={k}")

    with pytest.raises(ValueError, match="Unsupported fold-over runs"):
        PlackettBurmanGenerator.create_foldover(num_factors=18, runs=20)
