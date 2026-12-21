"""
Design Recommender: Recommends the optimal DoE design plan given factors, budget, and resolution goals.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Set, Tuple, Union

from ..core.factors import Factor, FactorSet
from ..core.models import DesignMatrix
from .catalog import list_available_plans
from .generators import (
    PB_GENERATING_VECTORS,
    FractionalFactorialGenerator,
    FullFactorialGenerator,
    PlackettBurmanGenerator,
)

# Safety ceiling for unconstrained (max_runs=None) Full Factorial fallback (2^10 = 1,024 runs).
_MAX_UNCONSTRAINED_FF_FACTORS = 10


def _extract_factors(
    factors: Union[int, Sequence[Factor], Sequence[str], FactorSet],
) -> Tuple[int, List[str], List[str]]:
    """Extract (num_factors, factor_ids, factor_names) using canonical FactorSet.generate_doe_id."""
    if isinstance(factors, bool):
        raise TypeError(
            "factors must be a positive int, FactorSet, or sequence of Factor/str, not bool."
        )
    if isinstance(factors, int):
        if factors < 1:
            raise ValueError(f"factors must be >= 1, got {factors}.")
        factor_ids = [FactorSet.generate_doe_id(i) for i in range(factors)]
        factor_names = [f"Factor_{fid}" for fid in factor_ids]
        return factors, factor_ids, factor_names

    if isinstance(factors, FactorSet):
        if len(factors) == 0:
            raise ValueError("factors must not be empty.")
        return len(factors), list(factors.ids), list(factors.names)

    items = list(factors)
    if not items:
        raise ValueError("factors must not be empty.")

    explicit_ids: List[Optional[str]] = []
    out_factor_names: List[str] = []
    used_ids: Set[str] = set()

    for item in items:
        if isinstance(item, Factor):
            fid = item.id if item.id else None
            fname = item.name
        else:
            s = str(item)
            fid = s if len(s) <= 2 else None
            fname = s
        if fid is not None:
            if fid in used_ids:
                raise ValueError(f"Duplicate factor ID {fid!r} in factors.")
            used_ids.add(fid)
        explicit_ids.append(fid)
        out_factor_names.append(fname)

    auto_idx = 0
    out_factor_ids: List[str] = []
    for fid in explicit_ids:
        if fid is not None:
            out_factor_ids.append(fid)
        else:
            while True:
                candidate = FactorSet.generate_doe_id(auto_idx)
                auto_idx += 1
                if candidate not in used_ids:
                    used_ids.add(candidate)
                    out_factor_ids.append(candidate)
                    break

    return len(items), out_factor_ids, out_factor_names


def _select_pb_runs(num_factors: int, max_runs: Optional[int]) -> Optional[int]:
    """Return the smallest valid PB run size N in PB_GENERATING_VECTORS with N - 1 >= num_factors and N <= max_runs."""
    for n in sorted(PB_GENERATING_VECTORS.keys()):
        if n - 1 < num_factors:
            continue
        if max_runs is not None and n > max_runs:
            continue
        return n
    return None


def _select_foldover_pb_runs(
    num_factors: int, max_runs: Optional[int]
) -> Optional[int]:
    """Return the smallest valid fold-over PB total run count 2*N with N - 1 >= num_factors and 2*N <= max_runs."""
    for n in sorted(PB_GENERATING_VECTORS.keys()):
        if n - 1 < num_factors:
            continue
        total = 2 * n
        if max_runs is not None and total > max_runs:
            continue
        return total
    return None


def _min_runs_for_constraints(
    num_factors: int, min_resolution: Optional[int]
) -> Optional[int]:
    """Compute the minimum run count achievable by any supported design meeting min_resolution."""
    if min_resolution is not None and min_resolution > 8:
        return None

    possible_runs: List[int] = [1 << num_factors]
    for plan in list_available_plans(num_factors=num_factors):
        if min_resolution is None or plan["resolution"] >= min_resolution:
            possible_runs.append(int(plan["runs"]))
    if min_resolution is None or min_resolution <= 3:
        pb_min = _select_pb_runs(num_factors, max_runs=None)
        if pb_min is not None:
            possible_runs.append(pb_min)
    if min_resolution is None or min_resolution <= 4:
        foldover_min = _select_foldover_pb_runs(num_factors, max_runs=None)
        if foldover_min is not None:
            possible_runs.append(foldover_min)
    return min(possible_runs)


def recommend_design(
    factors: Union[int, Sequence[Factor], Sequence[str], FactorSet],
    max_runs: Optional[int] = None,
    min_resolution: Optional[int] = None,
    prefer_plackett_burman: bool = False,
) -> DesignMatrix:
    """
    Select and build the most statistically powerful and cost-effective design matrix.

    Args:
        factors: Number of factors (int) OR list of Factor objects / names / FactorSet.
        max_runs: Optional hard upper limit on the number of prompt variations / runs.
        min_resolution: Minimum desired resolution (3 = screening, 4 = unaliased main effects, 5 = unaliased interactions).
        prefer_plackett_burman: If True and budget is tight, prefers PB screening designs.

    Returns:
        DesignMatrix ready for execution.

    Raises:
        ValueError: If no supported design satisfies ``max_runs`` and ``min_resolution``.
    """
    if max_runs is not None and max_runs < 1:
        raise ValueError(f"max_runs must be >= 1, got {max_runs}.")
    if min_resolution is not None and min_resolution < 1:
        raise ValueError(f"min_resolution must be >= 1, got {min_resolution}.")
    if min_resolution is not None and min_resolution > 8:
        raise ValueError(
            f"Requested min_resolution={min_resolution} exceeds the maximum achievable "
            f"resolution (8, Full Factorial)."
        )

    num_factors, factor_ids, factor_names = _extract_factors(factors)
    ff_runs = 1 << num_factors

    # 1. If Plackett-Burman screening is explicitly requested and resolution permits it
    if prefer_plackett_burman and (min_resolution is None or min_resolution <= 3):
        pb_runs = _select_pb_runs(num_factors, max_runs)
        if pb_runs is not None:
            return PlackettBurmanGenerator.create(
                num_factors=num_factors,
                factor_ids=factor_ids,
                factor_names=factor_names,
                runs=pb_runs,
            )

    # 2. Full Factorial fits within explicit max_runs (or small <= 3 factors with no cap)
    if (max_runs is not None and ff_runs <= max_runs) or (
        max_runs is None and num_factors <= 3
    ):
        return FullFactorialGenerator.create(
            factor_ids=factor_ids,
            factor_names=factor_names,
        )

    # 3. Check catalog Fractional Factorial plans meeting both constraints
    matching_plans = list_available_plans(num_factors=num_factors)
    candidates = [
        plan
        for plan in matching_plans
        if (max_runs is None or plan["runs"] <= max_runs)
        and (min_resolution is None or plan["resolution"] >= min_resolution)
    ]
    if candidates:
        candidates.sort(key=lambda p: (-p["resolution"], p["runs"]))
        best_plan = candidates[0]
        return FractionalFactorialGenerator.from_plan_id(
            plan_id=best_plan["plan_id"],
            factor_ids=factor_ids,
            factor_names=factor_names,
        )

    # 3b. Fold-over Plackett-Burman (Resolution IV) when min_resolution == 4 and no catalog plan fits (e.g. k=17..23)
    if min_resolution is not None and min_resolution == 4:
        foldover_runs = _select_foldover_pb_runs(num_factors, max_runs)
        if foldover_runs is not None:
            return PlackettBurmanGenerator.create_foldover(
                num_factors=num_factors,
                factor_ids=factor_ids,
                factor_names=factor_names,
                runs=foldover_runs,
            )

    # 4. Fallback to Plackett-Burman when Resolution III is acceptable
    if min_resolution is None or min_resolution <= 3:
        pb_runs = _select_pb_runs(num_factors, max_runs)
        if pb_runs is not None:
            return PlackettBurmanGenerator.create(
                num_factors=num_factors,
                factor_ids=factor_ids,
                factor_names=factor_names,
                runs=pb_runs,
            )

    # 5. Unconstrained (max_runs=None) Full Factorial fallback only up to safe factor count
    if max_runs is None and num_factors <= _MAX_UNCONSTRAINED_FF_FACTORS:
        return FullFactorialGenerator.create(
            factor_ids=factor_ids,
            factor_names=factor_names,
        )

    # 6. Constraints cannot be satisfied: fail explicitly with minimum runs needed
    min_needed = _min_runs_for_constraints(num_factors, min_resolution)
    raise ValueError(
        f"Cannot find a design for {num_factors} factors satisfying "
        f"max_runs={max_runs} and min_resolution={min_resolution}. "
        f"Minimum runs needed: {min_needed}."
    )
