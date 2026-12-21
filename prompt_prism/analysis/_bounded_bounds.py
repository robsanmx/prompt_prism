"""
Exact finite-sample bounded-mean inference via Gaffke (2005) / Vlassis-Thomas (2026)
evaluated deterministically using 1D Gil-Pelaez (1951) characteristic-function inversion.

For observations ``C_1, ..., C_n`` bounded above by ``b`` (``upper``), define:

    M_upper = sum_{j=1}^n W_j * C_j + W_{n+1} * b,   (W_1, ..., W_{n+1}) ~ Dirichlet(1, ..., 1)

Then ``p_upper(C; m, b) = P(M_upper >= m)`` is a non-asymptotically valid p-value for
``H0: E[C] >= m`` vs ``H1: E[C] < m`` for every ``n >= 1`` and any distribution supported
on ``(-inf, b]``. On binary ``{0, 1}`` data (``b = 1``), ``p_upper`` reduces identically
to the exact Clopper-Pearson / Binomial tail ``F_{Binom(n, m)}(k)`` for all ``k = 0..n``.

For cluster-weighted ratio means ``sum_g S_g / sum_g m_g`` with cluster sums ``S_g``
(bounded above by ``b * m_g``) and cluster sizes ``m_g > 0``:

    Y_g(m) = S_g - m * m_g <= m_max * (b - m),   m_max = max_g m_g

Testing ``H0: E[S_g] / E[m_g] >= m`` via ``Y_g(m)`` at threshold ``0`` with upper support
``m_max * (b - m)`` is strictly monotone in ``m`` and reduces identically to
``gaffke_p_upper`` when all clusters have equal size. Note that using the observed
``m_max = max_g m_g`` assumes a known deterministic upper bound ``m_max`` on cluster size;
highly skewed cluster sizes (``m_max / m_bar > 2.0``) make the ratio-mean bound
conservatively wide and emit a ``UserWarning``.
"""

from __future__ import annotations

import math
import warnings
from typing import Sequence, Tuple

import numpy as np
from scipy import integrate, optimize, stats

_QUAD_LIMIT: int = 200
_QUAD_ABSERR_TOL: float = 1e-6
_MC_FALLBACK_DRAWS: int = 200_000
_UPPER_SUPPORT_TOL: float = 1e-12
_ZERO_COEFF_TOL: float = 0.0
_SKEW_RATIO_WARN_THRESHOLD: float = 2.0


def min_bounded_items_for_margin(alpha: float, margin: float) -> int:
    """Exact minimum sample size ``N_min = ceil(log(alpha) / log(1 - margin))`` for
    a bounded-mean Gaffke/Clopper-Pearson test to be able to reject at zero flips.
    """
    alpha_f = float(alpha)
    margin_f = float(margin)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    if not math.isfinite(margin_f) or margin_f <= 0.0:
        raise ValueError(f"margin must be a finite float > 0, got {margin!r}")
    if margin_f >= 1.0:
        return 1
    return max(1, int(math.ceil(math.log(alpha_f) / math.log(1.0 - margin_f))))


def _validate_values_and_upper(
    values: Sequence[float] | np.ndarray,
    upper: float,
) -> np.ndarray:
    upper_f = float(upper)
    if not math.isfinite(upper_f):
        raise ValueError(f"upper must be finite, got {upper!r}")
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values must contain only finite floats")
    max_val = float(np.max(arr))
    if max_val > upper_f + _UPPER_SUPPORT_TOL:
        raise ValueError(
            f"values exceed declared upper support bound {upper_f!r} "
            f"(max observed={max_val!r})"
        )
    return np.asarray(np.minimum(arr, upper_f), dtype=float)


def _validate_cluster_inputs(
    cluster_sums: Sequence[float] | np.ndarray,
    cluster_sizes: Sequence[float] | np.ndarray,
    upper: float,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    upper_f = float(upper)
    if not math.isfinite(upper_f):
        raise ValueError(f"upper must be finite, got {upper!r}")
    sums = np.asarray(cluster_sums, dtype=float).ravel()
    sizes = np.asarray(cluster_sizes, dtype=float).ravel()
    if sums.size == 0 or sizes.size == 0:
        raise ValueError("cluster_sums and cluster_sizes must be non-empty")
    if sums.size != sizes.size:
        raise ValueError(
            f"cluster_sums length ({sums.size}) must match cluster_sizes length ({sizes.size})"
        )
    if not np.all(np.isfinite(sums)) or not np.all(np.isfinite(sizes)):
        raise ValueError(
            "cluster_sums and cluster_sizes must contain only finite floats"
        )
    if np.any(sizes <= 0.0):
        raise ValueError("cluster_sizes must be strictly positive")

    max_allowed = upper_f * sizes
    tol = _UPPER_SUPPORT_TOL * np.maximum(1.0, sizes)
    if np.any(sums > max_allowed + tol):
        worst_idx = int(np.argmax(sums - max_allowed))
        raise ValueError(
            f"cluster_sums exceed declared upper * cluster_sizes bound at index {worst_idx} "
            f"(sum={sums[worst_idx]!r}, size={sizes[worst_idx]!r}, upper={upper_f!r})"
        )
    sums = np.minimum(sums, max_allowed)
    m_max = float(np.max(sizes))
    m_bar = float(np.mean(sizes))
    return sums, sizes, m_max, m_bar


def cluster_size_skew_ratio(cluster_sizes: Sequence[float] | np.ndarray) -> float:
    """Return ``m_max / m_bar`` for positive cluster sizes."""
    sizes = np.asarray(cluster_sizes, dtype=float).ravel()
    if sizes.size == 0 or not np.all(np.isfinite(sizes)) or np.any(sizes <= 0.0):
        raise ValueError("cluster_sizes must be non-empty positive finite floats")
    return float(np.max(sizes) / np.mean(sizes))


def _maybe_warn_skewed_clusters(
    m_max: float, m_bar: float, *, stacklevel: int = 3
) -> None:
    skew = m_max / m_bar if m_bar > 0.0 else 1.0
    if skew > _SKEW_RATIO_WARN_THRESHOLD:
        warnings.warn(
            f"Skewed cluster sizes detected in bounded ratio-mean Gaffke inference "
            f"(m_max={m_max:g}, m_bar={m_bar:.3f}, m_max/m_bar={skew:.2f} > 2.0): "
            "the known-m_max upper support assumption can make ratio-mean bounds "
            "conservatively wide.",
            UserWarning,
            stacklevel=stacklevel,
        )


def _gaffke_mc_fallback(
    diffs: np.ndarray,
    weights: np.ndarray,
    *,
    seed: int = 0,
    n_draws: int = _MC_FALLBACK_DRAWS,
) -> float:
    """Deterministic seeded Gamma/Dirichlet Monte Carlo fallback with +3*SE safety margin."""
    rng = np.random.default_rng(seed)
    chunk_size = 20_000
    hits = 0
    done = 0
    while done < n_draws:
        b = min(chunk_size, n_draws - done)
        s = np.zeros(b, dtype=float)
        for d_val, w_val in zip(diffs, weights):
            s += float(d_val) * rng.gamma(shape=float(w_val), scale=1.0, size=b)
        hits += int(np.sum(s >= 0.0))
        done += b
    p_hat = float(hits) / float(n_draws)
    se = (
        math.sqrt(p_hat * (1.0 - p_hat) / float(n_draws))
        if 0 < hits < n_draws
        else (1.0 / float(n_draws))
    )
    return float(min(1.0, max(0.0, p_hat + 3.0 * se)))


def _gaffke_weighted_sign_prob(
    unique_diffs: np.ndarray,
    multiplicities: np.ndarray,
    *,
    seed: int = 0,
) -> float:
    """Compute ``P(sum_j unique_diffs[j] * Gamma(multiplicities[j], 1) >= 0)``.

    Drops exact ``0.0`` terms prior to scaling, short-circuits ``<= 2`` unique
    non-zero values to exact ``O(1)`` ``scipy.stats.beta.cdf``, and evaluates
    general cases via 1D Gil-Pelaez (1951) CF inversion using
    ``scipy.integrate.quad(..., limit=200)`` with deterministic seeded MC
    fallback (``B=200_000`` + ``+3*SE``) if quadrature error exceeds ``1e-6``.
    """
    nz_mask = np.abs(unique_diffs) > _ZERO_COEFF_TOL
    if not np.any(nz_mask):
        return 1.0
    d = unique_diffs[nz_mask]
    r = multiplicities[nz_mask]

    has_neg = bool(np.any(d < 0.0))
    has_pos = bool(np.any(d > 0.0))
    if not has_neg:
        return 1.0
    if not has_pos:
        return 0.0

    # Exact O(1) Beta reduction whenever <= 2 unique non-zero shifted values remain
    if d.size == 2:
        if d[0] < d[1]:
            d_neg, d_pos = float(d[0]), float(d[1])
            r_neg, r_pos = float(r[0]), float(r[1])
        else:
            d_neg, d_pos = float(d[1]), float(d[0])
            r_neg, r_pos = float(r[1]), float(r[0])
        x = d_pos / (d_pos - d_neg)
        return float(min(1.0, max(0.0, float(stats.beta.cdf(x, r_neg, r_pos)))))

    # Scale by std(S) = sqrt(sum r_j * d_j^2) so |phi(t)| decays on an O(1) t-scale
    # regardless of sample size n (prevents narrow peaks at large n).
    scale = float(math.sqrt(float(np.sum(r * (d * d)))))
    if not math.isfinite(scale) or scale <= 0.0:
        return 1.0
    a = d / scale
    r_arr = r.astype(float, copy=False)

    def _integrand(t: float) -> float:
        if t == 0.0:
            return float(np.dot(r_arr, a))
        ta = t * a
        log_mag = -0.5 * float(np.dot(r_arr, np.log1p(ta * ta)))
        if log_mag < -700.0:
            return 0.0
        phase = float(np.dot(r_arr, np.arctan(ta)))
        return math.exp(log_mag) * math.sin(phase) / t

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", integrate.IntegrationWarning)
        integral, abserr = integrate.quad(
            _integrand,
            0.0,
            np.inf,
            epsabs=1e-11,
            epsrel=1e-11,
            limit=_QUAD_LIMIT,
        )

    if (
        not math.isfinite(integral)
        or not math.isfinite(abserr)
        or abserr > _QUAD_ABSERR_TOL
    ):
        return _gaffke_mc_fallback(a, r_arr, seed=seed)

    p_val = 0.5 + integral / math.pi
    return float(min(1.0, max(0.0, p_val)))


def _group_shifted_with_upper(
    values: np.ndarray,
    margin: float,
    upper: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Form unique shifted values ``[C_1 - m, ..., C_n - m, upper - m]`` and multiplicities."""
    combined = np.empty(values.size + 1, dtype=float)
    combined[:-1] = values - margin
    combined[-1] = upper - margin
    uniq, counts = np.unique(combined, return_counts=True)
    return uniq, counts.astype(float)


def gaffke_p_upper(
    values: Sequence[float] | np.ndarray,
    margin: float,
    *,
    upper: float = 1.0,
    seed: int = 0,
) -> float:
    """Exact deterministic Gaffke (2005) / Vlassis-Thomas (2026) p-value for ``H0: E[C] >= margin``.

    Args:
        values: Observed bounded values ``C_1, ..., C_n`` with ``C_j <= upper``.
        margin: Null threshold ``m`` for ``H0: E[C] >= m`` vs ``H1: E[C] < m``.
        upper: Known deterministic upper bound ``b`` on the support of ``C_j``.
        seed: Deterministic RNG seed used only if ``scipy.integrate.quad`` triggers
            the Monte Carlo fallback (error ``> 1e-6``).

    Returns:
        Finite-sample valid p-value in ``[0.0, 1.0]``.
    """
    margin_f = float(margin)
    upper_f = float(upper)
    if not math.isfinite(margin_f):
        raise ValueError(f"margin must be finite, got {margin!r}")
    c = _validate_values_and_upper(values, upper_f)

    if margin_f > upper_f:
        return 0.0
    if margin_f <= float(np.min(c)):
        return 1.0
    if margin_f >= upper_f:
        return 0.0

    uniq, counts = _group_shifted_with_upper(c, margin_f, upper_f)
    return _gaffke_weighted_sign_prob(uniq, counts, seed=seed)


def gaffke_ucb(
    values: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    upper: float = 1.0,
    lower: float = -1.0,
    seed: int = 0,
) -> float:
    """Exact deterministic ``(1 - alpha)`` Gaffke upper confidence bound for ``E[C]``.

    Args:
        values: Observed bounded values ``C_1, ..., C_n`` with ``C_j <= upper``.
        alpha: One-sided significance level strictly in ``(0, 1)``.
        upper: Known deterministic upper bound ``b`` on the support of ``C_j``.
        lower: Advisory lower bound (must satisfy ``lower < upper``).
        seed: Deterministic RNG seed for MC fallback if quadrature error ``> 1e-6``.

    Returns:
        Upper confidence bound ``U`` such that ``gaffke_p_upper(values, U, upper=upper) == alpha``.
    """
    alpha_f = float(alpha)
    upper_f = float(upper)
    lower_f = float(lower)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    if not math.isfinite(lower_f) or not math.isfinite(upper_f) or lower_f >= upper_f:
        raise ValueError(
            f"lower ({lower!r}) must be finite and strictly less than upper ({upper!r})"
        )
    c = _validate_values_and_upper(values, upper_f)

    min_c = float(np.min(c))
    if min_c >= upper_f:
        return upper_f

    # Exact O(1) closed-form Beta/Binomial UCB when X = C U {upper} has <= 2 unique values
    combined = np.empty(c.size + 1, dtype=float)
    combined[:-1] = c
    combined[-1] = upper_f
    uniq_x, counts_x = np.unique(combined, return_counts=True)
    if uniq_x.size == 1:
        return float(uniq_x[0])
    if uniq_x.size == 2:
        v1, v2 = float(uniq_x[0]), float(uniq_x[1])
        k1, k2 = float(counts_x[0]), float(counts_x[1])
        q = float(stats.beta.ppf(alpha_f, k1, k2))
        return float(min(upper_f, max(min_c, v2 - (v2 - v1) * q)))

    # General strictly monotone 1D root solve via brentq on [min_c, upper]
    def _obj(m: float) -> float:
        uniq, counts = _group_shifted_with_upper(c, m, upper_f)
        return _gaffke_weighted_sign_prob(uniq, counts, seed=seed) - alpha_f

    root = float(optimize.brentq(_obj, min_c, upper_f, xtol=1e-11, rtol=1e-11))
    return float(min(upper_f, max(min_c, root)))


def _gaffke_ratio_p_upper_validated(
    sums: np.ndarray,
    sizes: np.ndarray,
    m_max: float,
    margin: float,
    upper: float,
    seed: int,
) -> float:
    if margin > upper:
        return 0.0
    cluster_means = sums / sizes
    if margin <= float(np.min(cluster_means)):
        return 1.0
    if margin >= upper:
        return 0.0

    # Cluster-weighted Y_g(m) = S_g - m * m_g with upper support m_max * (upper - m)
    y_vals = sums - margin * sizes
    y_upper = m_max * (upper - margin)
    y_vals = np.minimum(y_vals, y_upper)
    uniq, counts = _group_shifted_with_upper(y_vals, 0.0, y_upper)
    return _gaffke_weighted_sign_prob(uniq, counts, seed=seed)


def gaffke_ratio_p_upper(
    cluster_sums: Sequence[float] | np.ndarray,
    cluster_sizes: Sequence[float] | np.ndarray,
    margin: float,
    *,
    upper: float = 1.0,
    seed: int = 0,
    warn_skewed_clusters: bool = True,
) -> float:
    """Exact deterministic Gaffke p-value for bounded cluster-weighted ratio mean.

    Tests ``H0: E[S_g] / E[m_g] >= margin`` using ``Y_g(m) = S_g - m * m_g`` with
    upper support ``m_max * (upper - m)``, where ``m_max = max_g m_g``.

    Assumption: ``m_max`` is treated as a known deterministic upper bound on cluster
    size. Emits a ``UserWarning`` when ``m_max / m_bar > 2.0`` (unless disabled via
    ``warn_skewed_clusters=False``).
    """
    margin_f = float(margin)
    upper_f = float(upper)
    if not math.isfinite(margin_f):
        raise ValueError(f"margin must be finite, got {margin!r}")
    sums, sizes, m_max, m_bar = _validate_cluster_inputs(
        cluster_sums, cluster_sizes, upper_f
    )
    if warn_skewed_clusters:
        _maybe_warn_skewed_clusters(m_max, m_bar, stacklevel=2)
    return _gaffke_ratio_p_upper_validated(sums, sizes, m_max, margin_f, upper_f, seed)


def gaffke_ratio_ucb(
    cluster_sums: Sequence[float] | np.ndarray,
    cluster_sizes: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    upper: float = 1.0,
    lower: float = -1.0,
    seed: int = 0,
    warn_skewed_clusters: bool = True,
) -> float:
    """Exact deterministic ``(1 - alpha)`` Gaffke upper confidence bound for a bounded
    cluster-weighted ratio mean ``sum(S_g) / sum(m_g)``.

    Uses ``Y_g(m) = S_g - m * m_g`` with upper support ``m_max * (upper - m)``.
    Because ``P(M_upper(m) >= 0) = P((sum W_g S_g + W_{G+1} m_max upper) /
    (sum W_g m_g + W_{G+1} m_max) >= m)`` is strictly decreasing in ``m`` on the
    support, ``brentq`` has a unique root. Reduces identically to ``gaffke_ucb``
    (including the ``O(1)`` closed-form Beta path) when all clusters have equal size.

    Assumption: ``m_max = max_g m_g`` is a known deterministic upper bound on cluster
    size. Emits a ``UserWarning`` when ``m_max / m_bar > 2.0`` (unless disabled via
    ``warn_skewed_clusters=False``).
    """
    alpha_f = float(alpha)
    upper_f = float(upper)
    lower_f = float(lower)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    if not math.isfinite(lower_f) or not math.isfinite(upper_f) or lower_f >= upper_f:
        raise ValueError(
            f"lower ({lower!r}) must be finite and strictly less than upper ({upper!r})"
        )
    sums, sizes, m_max, m_bar = _validate_cluster_inputs(
        cluster_sums, cluster_sizes, upper_f
    )
    if warn_skewed_clusters:
        _maybe_warn_skewed_clusters(m_max, m_bar, stacklevel=2)

    # Equal cluster sizes reduce identically to standard gaffke_ucb (with O(1) Beta path)
    if np.allclose(sizes, sizes[0], rtol=0.0, atol=1e-12):
        return gaffke_ucb(
            sums / sizes,
            alpha=alpha_f,
            upper=upper_f,
            lower=lower_f,
            seed=seed,
        )

    cluster_means = sums / sizes
    min_mean = float(np.min(cluster_means))
    if min_mean >= upper_f:
        return upper_f

    def _obj(m: float) -> float:
        return (
            _gaffke_ratio_p_upper_validated(sums, sizes, m_max, m, upper_f, seed)
            - alpha_f
        )

    root = float(optimize.brentq(_obj, min_mean, upper_f, xtol=1e-11, rtol=1e-11))
    return float(min(upper_f, max(min_mean, root)))


def estimate_gaffke_ratio_min_n(
    cluster_sums: Sequence[float] | np.ndarray,
    cluster_sizes: Sequence[float] | np.ndarray,
    *,
    epsilon: float,
    alpha: float,
    upper: float = 1.0,
    max_n: int = 50_000,
    seed: int = 0,
) -> int:
    """Estimate minimal paired item count ``N <= max_n`` needed for the empirical
    cluster distribution replicated ``r``-fold to pass ``gaffke_ratio_p_upper < alpha``
    at threshold ``epsilon``.
    """
    eps_f = float(epsilon)
    alpha_f = float(alpha)
    upper_f = float(upper)
    sums, sizes, m_max, _m_bar = _validate_cluster_inputs(
        cluster_sums, cluster_sizes, upper_f
    )
    n_items = float(np.sum(sizes))
    n_groups = int(sizes.size)

    # Empirical ratio mean must be strictly below epsilon for replication to pass
    d_emp = float(np.sum(sums)) / n_items
    if d_emp >= eps_f or eps_f >= upper_f:
        return max_n

    # Exact closed-form at zero variance & equal cluster sizes
    cluster_means = sums / sizes
    if np.allclose(sizes, sizes[0], rtol=0.0, atol=1e-12) and np.allclose(
        cluster_means, d_emp, rtol=0.0, atol=1e-12
    ):
        h_cp = (eps_f - d_emp) / max(1e-9, upper_f - d_emp)
        if 0.0 < h_cp < 1.0:
            est_groups = int(math.ceil(math.log(alpha_f) / math.log(1.0 - h_cp)))
            est_n = int(math.ceil(est_groups * (n_items / float(n_groups))))
            return min(max(int(round(n_items)) + 1, est_n), max_n)

    y_vals = np.minimum(sums - eps_f * sizes, m_max * (upper_f - eps_f))
    y_upper = m_max * (upper_f - eps_f)
    uniq_y, counts_y = np.unique(y_vals, return_counts=True)
    counts_y_f = counts_y.astype(float)

    def _p_at_rep(rep: float) -> float:
        # Replicate observed cluster multiplicities by `rep`, keeping a single upper-support atom
        all_d = np.append(uniq_y, y_upper)
        all_w = np.append(counts_y_f * rep, 1.0)
        # Merge if y_upper already appears in uniq_y
        if uniq_y.size > 0 and uniq_y[-1] == y_upper:
            all_d = uniq_y
            all_w = counts_y_f * rep
            all_w[-1] += 1.0
        return _gaffke_weighted_sign_prob(all_d, all_w, seed=seed)

    if _p_at_rep(1.0) < alpha_f:
        return min(max(int(round(n_items)) + 1, 1), max_n)

    max_rep = float(max_n) / n_items
    if max_rep <= 1.0:
        return max_n
    if _p_at_rep(max_rep) >= alpha_f:
        return max_n

    rep_star = float(
        optimize.brentq(
            lambda r: _p_at_rep(r) - alpha_f,
            1.0,
            max_rep,
            xtol=1e-3,
            rtol=1e-4,
        )
    )
    est_n = int(math.ceil(rep_star * n_items))
    return min(max(int(round(n_items)) + 1, est_n), max_n)
