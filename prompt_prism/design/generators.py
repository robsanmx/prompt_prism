"""
Design Generators: Fractional Factorial (2^(k-p)), Plackett-Burman, and Full Factorial.
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..core.factors import FactorSet
from ..core.models import DesignMatrix, RunConfig
from .aliasing import parse_generator
from .catalog import get_catalog_entry

# Standard Plackett-Burman generating vectors (first row, coded as +1 / -1)
# fmt: off
PB_GENERATING_VECTORS: Dict[int, List[int]] = {
    8:  [1, 1, 1, -1, 1, -1, -1],  # 7 factors
    12: [1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1],  # 11 factors
    16: [1, 1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, -1, -1],  # 15 factors
    20: [1, 1, -1, -1, 1, 1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, 1, 1, -1],  # 19 factors
    24: [1, 1, 1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, -1, -1, -1],  # 23 factors (corrected orthogonal)
}
# fmt: on


def _resolve_factor_names(
    factor_ids: Sequence[str],
    factor_names: Optional[Sequence[str]],
) -> List[str]:
    """Align and pad ``factor_names`` to match the length of ``factor_ids``."""
    names = list(factor_names) if factor_names is not None else []
    if len(names) < len(factor_ids):
        names.extend(
            f"Factor_{factor_ids[i]}" for i in range(len(names), len(factor_ids))
        )
    return names[: len(factor_ids)]


class FractionalFactorialGenerator:
    """
    Generates 2^(k-p) Fractional Factorial design matrices.
    """

    @classmethod
    def from_plan_id(
        cls,
        plan_id: str,
        factor_names: Optional[Sequence[str]] = None,
        factor_ids: Optional[Sequence[str]] = None,
    ) -> DesignMatrix:
        """
        Generate design matrix from a standard catalog plan ID (e.g. '2(5-1)V', '2(7-4)III').

        Args:
            plan_id: Standard catalog plan ID.
            factor_names: Optional human-readable names aligned to the design's factors.
            factor_ids: Optional custom factor IDs to remap catalog letters (e.g. ['F1', 'F2', ...]).
        """
        entry = get_catalog_entry(plan_id)
        if not entry:
            raise ValueError(
                f"Unknown plan_id '{plan_id}'. Use list_available_plans() to see supported designs."
            )

        num_factors = entry["num_factors"]
        catalog_letters = list(entry["factors"])
        base_factors = list(entry["base_factors"])
        generators = list(entry["generators"])

        if factor_ids is not None:
            custom_ids = [str(fid) for fid in factor_ids]
            if len(custom_ids) != num_factors:
                raise ValueError(
                    f"Plan '{entry['plan_id']}' requires {num_factors} factors, "
                    f"got {len(custom_ids)} factor_ids."
                )
            if any(not fid.strip() for fid in custom_ids):
                raise ValueError("factor_ids must not contain empty strings.")
            if len(set(custom_ids)) != len(custom_ids):
                raise ValueError("Duplicate factor_ids are not allowed.")

            id_map = dict(zip(catalog_letters, custom_ids))
            base_factors = [id_map[f] for f in base_factors]
            use_spaces = any(len(fid) > 1 for fid in custom_ids)
            remapped_generators: List[str] = []
            for gen in generators:
                sign, target, sources = parse_generator(
                    gen, known_factors=catalog_letters
                )
                new_target = id_map[target]
                new_sources = [id_map[s] for s in sources]
                sign_prefix = "-" if sign == -1 else ""
                rhs = " ".join(new_sources) if use_spaces else "".join(new_sources)
                remapped_generators.append(f"{new_target}={sign_prefix}{rhs}")
            generators = remapped_generators
            all_factors = custom_ids
        else:
            all_factors = catalog_letters

        names = _resolve_factor_names(all_factors, factor_names)

        return cls.create(
            base_factors=base_factors,
            generators=generators,
            all_factors=all_factors,
            factor_names=names,
            plan_id=entry["plan_id"],
            resolution=entry["resolution"],
            metadata={
                "base_factors": base_factors,
                "fraction": entry["fraction"],
                "num_runs": entry["runs"],
                "num_factors": num_factors,
                "identity": entry.get("identity", ""),
            },
        )

    @classmethod
    def create(
        cls,
        base_factors: Sequence[str],
        generators: Sequence[str],
        all_factors: Optional[Sequence[str]] = None,
        factor_names: Optional[Sequence[str]] = None,
        plan_id: str = "custom",
        resolution: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DesignMatrix:
        """
        Construct fractional factorial design matrix from base factors and generator equations.
        """
        base_list = list(base_factors)
        if not base_list:
            raise ValueError("base_factors must not be empty.")
        if len(set(base_list)) != len(base_list):
            raise ValueError("Duplicate base_factors are not allowed.")

        q = len(base_list)

        # Step 1: Generate Full Factorial grid for base factors in {0, 1}
        grid = list(itertools.product([0, 1], repeat=q))
        df_base = pd.DataFrame(grid, columns=base_list)

        # Step 2: Compute generated factors in {0, 1} preserving z_target = sign * prod(z_sources)
        # under z = 2x - 1. Because z_i = (-1)^(1 - x_i), matching exponents mod 2 gives:
        #   x_target = ((len(sources) - 1) + sum(x_sources) + (1 if sign == -1 else 0)) % 2
        known_factors: List[str] = list(base_list)
        if all_factors:
            for fid in all_factors:
                if fid not in known_factors:
                    known_factors.append(fid)

        df_full = df_base.copy()
        for gen in generators:
            sign, target, sources = parse_generator(gen, known_factors=known_factors)
            missing = [s for s in sources if s not in df_full.columns]
            if missing:
                raise ValueError(
                    f"Unknown source factor(s) {missing} in generator '{gen}'. "
                    f"Available factors: {list(df_full.columns)}."
                )
            offset = (len(sources) - 1) + (1 if sign == -1 else 0)
            df_full[target] = (offset + df_full[sources].sum(axis=1)) % 2
            if target not in known_factors:
                known_factors.append(target)

        # Step 3: Align column order
        if all_factors:
            col_order = [f for f in all_factors if f in df_full.columns]
        else:
            col_order = list(df_full.columns)

        df_final = df_full[col_order]

        # Step 4: Build RunConfig objects
        factor_names_list = _resolve_factor_names(col_order, factor_names)
        runs: List[RunConfig] = []
        for idx, (_, row) in enumerate(df_final.iterrows()):
            levels = {col: int(row[col]) for col in col_order}
            run_factor_names = {
                factor_names_list[j]: levels[col] for j, col in enumerate(col_order)
            }
            combination_str = "".join(str(levels[col]) for col in col_order)
            runs.append(
                RunConfig(
                    run_id=idx + 1,
                    factor_levels=levels,
                    factor_names=run_factor_names,
                    combination_string=combination_str,
                )
            )

        return DesignMatrix(
            plan_id=plan_id,
            factor_ids=col_order,
            factor_names=factor_names_list,
            resolution=resolution,
            runs=runs,
            generators=list(generators),
            metadata=metadata or {},
        )


class PlackettBurmanGenerator:
    """
    Generates orthogonal Plackett-Burman screening design matrices.
    """

    @classmethod
    def create(
        cls,
        num_factors: Optional[int] = None,
        factor_ids: Optional[Sequence[str]] = None,
        factor_names: Optional[Sequence[str]] = None,
        runs: Optional[int] = None,
    ) -> DesignMatrix:
        """
        Build Plackett-Burman design matrix for up to N-1 factors.
        """
        if (
            factor_ids is not None
            and num_factors is not None
            and len(factor_ids) != num_factors
        ):
            raise ValueError(
                f"num_factors ({num_factors}) does not match len(factor_ids) ({len(factor_ids)})."
            )

        requested_k: Optional[int]
        if factor_ids is not None:
            if len(factor_ids) == 0:
                raise ValueError("factor_ids must not be empty.")
            if len(set(factor_ids)) != len(factor_ids):
                raise ValueError("Duplicate factor_ids are not allowed.")
            requested_k = len(factor_ids)
        elif num_factors is not None:
            if num_factors <= 0:
                raise ValueError(f"num_factors must be positive, got {num_factors}.")
            requested_k = num_factors
        else:
            requested_k = None

        # Determine number of runs N in {8, 12, 16, 20, 24}
        if runs is not None:
            if runs not in PB_GENERATING_VECTORS:
                valid_runs = sorted(PB_GENERATING_VECTORS.keys())
                raise ValueError(
                    f"Unsupported runs={runs} for Plackett-Burman. Choose from {valid_runs}."
                )
            n_runs = runs
            max_factors = n_runs - 1
            if requested_k is not None and requested_k > max_factors:
                raise ValueError(
                    f"Plackett-Burman with runs={n_runs} supports at most {max_factors} factors, "
                    f"but {requested_k} were requested."
                )
        else:
            k_needed = requested_k if requested_k is not None else 7
            candidates = [
                n for n in sorted(PB_GENERATING_VECTORS.keys()) if n - 1 >= k_needed
            ]
            if not candidates:
                max_supported = max(PB_GENERATING_VECTORS.keys()) - 1
                raise ValueError(
                    f"Plackett-Burman supports up to {max_supported} factors. Requested: {k_needed}"
                )
            n_runs = candidates[0]
            max_factors = n_runs - 1

        base_vec = PB_GENERATING_VECTORS[n_runs]

        # Cyclic permutations of first row
        rows: List[List[int]] = []
        k = max_factors
        for i in range(k):
            # Cyclic shift right by i positions
            shift = (k - i) % k
            row = base_vec[shift:] + base_vec[:shift]
            rows.append(row)

        # Last row is all -1
        rows.append([-1] * k)

        # Convert {-1, +1} to {0, 1} (where -1 -> 0, +1 -> 1)
        matrix_binary = np.where(np.array(rows) == 1, 1, 0)

        # Determine factors to keep (validated above: k_keep <= max_factors)
        k_keep = requested_k if requested_k is not None else max_factors
        if factor_ids is not None:
            fids = list(factor_ids)
        else:
            fids = [FactorSet.generate_doe_id(i) for i in range(k_keep)]

        fnames = _resolve_factor_names(fids, factor_names)

        runs_list: List[RunConfig] = []
        for idx in range(n_runs):
            levels = {fids[j]: int(matrix_binary[idx, j]) for j in range(k_keep)}
            run_factor_names = {fnames[j]: levels[fids[j]] for j in range(k_keep)}
            combination_str = "".join(str(levels[fid]) for fid in fids)
            runs_list.append(
                RunConfig(
                    run_id=idx + 1,
                    factor_levels=levels,
                    factor_names=run_factor_names,
                    combination_string=combination_str,
                )
            )

        return DesignMatrix(
            plan_id=f"PB-{n_runs}",
            factor_ids=fids,
            factor_names=fnames,
            resolution=3,  # Plackett-Burman designs are Resolution III screening designs
            runs=runs_list,
            metadata={
                "num_runs": n_runs,
                "max_factors": max_factors,
                "design_type": "Plackett-Burman",
            },
        )

    @classmethod
    def create_foldover(
        cls,
        num_factors: Optional[int] = None,
        factor_ids: Optional[Sequence[str]] = None,
        factor_names: Optional[Sequence[str]] = None,
        runs: Optional[int] = None,
    ) -> DesignMatrix:
        """
        Build a Resolution IV fold-over Plackett-Burman design stacking ``[PB(N); -PB(N)]``.

        Doubling any orthogonal Resolution III Plackett-Burman design ``PB(N)`` with its
        sign-reversed mirror ``-PB(N)`` produces a balanced ``2N``-run design whose main
        effects are strictly orthogonal to every 2-factor interaction (exact Resolution IV),
        supporting up to ``N - 1`` factors (e.g., ``k = 17..19`` in 40 runs and
        ``k = 20..23`` in 48 runs).

        Args:
            num_factors: Number of factors (up to ``N - 1``).
            factor_ids: Optional custom factor IDs.
            factor_names: Optional human-readable names aligned to ``factor_ids``.
            runs: Optional total fold-over run count ``2N`` in ``{16, 24, 32, 40, 48}``.
                When ``None``, automatically chooses the smallest ``2N`` with
                ``N - 1 >= num_factors``.
        """
        base_runs: Optional[int] = None
        if runs is not None:
            valid_total = [2 * n for n in sorted(PB_GENERATING_VECTORS.keys())]
            if runs not in valid_total:
                raise ValueError(
                    f"Unsupported fold-over runs={runs} for Plackett-Burman fold-over. "
                    f"Choose total runs from {valid_total} (2*N for base PB N in "
                    f"{sorted(PB_GENERATING_VECTORS.keys())})."
                )
            base_runs = runs // 2

        base_design = cls.create(
            num_factors=num_factors,
            factor_ids=factor_ids,
            factor_names=factor_names,
            runs=base_runs,
        )
        base_n = base_design.num_runs
        total_runs = 2 * base_n
        fids = list(base_design.factor_ids)
        fnames = list(base_design.factor_names)

        foldover_runs: List[RunConfig] = list(base_design.runs)
        for offset, orig_run in enumerate(base_design.runs):
            flipped_levels = {fid: 1 - int(orig_run.factor_levels[fid]) for fid in fids}
            flipped_names = {
                fnames[j]: flipped_levels[fids[j]] for j in range(len(fids))
            }
            combination_str = "".join(str(flipped_levels[fid]) for fid in fids)
            foldover_runs.append(
                RunConfig(
                    run_id=base_n + offset + 1,
                    factor_levels=flipped_levels,
                    factor_names=flipped_names,
                    combination_string=combination_str,
                )
            )

        return DesignMatrix(
            plan_id=f"PB-{base_n}-Foldover",
            factor_ids=fids,
            factor_names=fnames,
            resolution=4,
            runs=foldover_runs,
            metadata={
                "num_runs": total_runs,
                "base_pb_runs": base_n,
                "max_factors": base_n - 1,
                "design_type": "Plackett-Burman-Foldover",
            },
        )


class FullFactorialGenerator:
    """
    Generates Full Factorial design matrices.
    """

    @classmethod
    def create(
        cls,
        num_factors: Optional[int] = None,
        factor_ids: Optional[Sequence[str]] = None,
        factor_names: Optional[Sequence[str]] = None,
        levels_per_factor: Optional[Sequence[int]] = None,
    ) -> DesignMatrix:
        """
        Create full factorial grid across all factor levels.
        """
        if (
            factor_ids is not None
            and num_factors is not None
            and len(factor_ids) != num_factors
        ):
            raise ValueError(
                f"num_factors ({num_factors}) does not match len(factor_ids) ({len(factor_ids)})."
            )

        if factor_ids is not None:
            if len(factor_ids) == 0:
                raise ValueError("factor_ids must not be empty.")
            if len(set(factor_ids)) != len(factor_ids):
                raise ValueError("Duplicate factor_ids are not allowed.")
            fids = list(factor_ids)
        elif num_factors is not None:
            if num_factors <= 0:
                raise ValueError(f"num_factors must be positive, got {num_factors}.")
            fids = [FactorSet.generate_doe_id(i) for i in range(num_factors)]
        else:
            raise ValueError("Must provide either num_factors or factor_ids.")

        k = len(fids)
        fnames = _resolve_factor_names(fids, factor_names)

        if levels_per_factor is not None:
            if len(levels_per_factor) != k:
                raise ValueError(
                    f"len(levels_per_factor) ({len(levels_per_factor)}) must equal "
                    f"number of factors ({k})."
                )
            if any(num_lvls < 1 for num_lvls in levels_per_factor):
                raise ValueError(
                    f"Each entry in levels_per_factor must be >= 1, got {list(levels_per_factor)}."
                )
            level_ranges = [list(range(num_lvls)) for num_lvls in levels_per_factor]
        else:
            level_ranges = [[0, 1] for _ in range(k)]

        grid = list(itertools.product(*level_ranges))

        runs_list: List[RunConfig] = []
        for idx, combination in enumerate(grid):
            levels = {fids[j]: int(combination[j]) for j in range(k)}
            run_factor_names = {fnames[j]: levels[fids[j]] for j in range(k)}
            comb_str = "".join(str(v) for v in combination)
            runs_list.append(
                RunConfig(
                    run_id=idx + 1,
                    factor_levels=levels,
                    factor_names=run_factor_names,
                    combination_string=comb_str,
                )
            )

        return DesignMatrix(
            plan_id=(
                f"FullFactorial-2^{k}"
                if levels_per_factor is None
                else f"FullFactorial-{len(grid)}runs"
            ),
            factor_ids=fids,
            factor_names=fnames,
            resolution=8,  # Full factorial has no confounding
            runs=runs_list,
            metadata={
                "num_runs": len(grid),
                "num_factors": k,
                "design_type": "FullFactorial",
            },
        )
