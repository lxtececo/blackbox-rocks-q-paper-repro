"""Classical Monte Carlo pricing of European options under GBM.

This is the baseline every amplitude-estimation speedup claim is measured
against, so it is implemented to be genuinely competitive rather than a
strawman: antithetic variates are enabled by default, and the achieved
variance reduction is reported so the comparison cannot quietly benefit
from a weak classical leg.

The convergence trace is derived from the *same* sample that produced the
price (a cumulative mean), not from a second simulation. An earlier
revision re-ran the whole simulation just to draw the chart, which was
both wasteful and free to disagree with the reported price.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.stats import norm, qmc
from scipy.stats import t as student_t

#: Points retained in the convergence trace sent to the UI.
_TRACE_POINTS = 80

#: Sampling units that must have paid before an interval is stated. Below it any
#: interval from the sample is too narrow: for a strike of 160 and 50 pairs the
#: normal one held the true price in 61% of the runs instead of 95%, and a
#: sample in which none paid gives [0, 0].
MIN_PAYING_UNITS = 20


def _discounted_payoff(
    terminal: np.ndarray, K: float, r: float, T: float, option_type: str
) -> np.ndarray:
    intrinsic = (
        np.maximum(K - terminal, 0.0)
        if option_type == "put"
        else np.maximum(terminal - K, 0.0)
    )
    return math.exp(-r * T) * intrinsic


def paths_for_standard_error(unit_std: float, target: float, antithetic: bool) -> int:
    """Simulated paths at which the standard error reaches ``target``.

    ``unit_std`` is the spread of the independent units. With antithetic
    variates a unit is a pair, which costs two paths.
    """
    if target <= 0 or unit_std <= 0:
        return 0
    return (2 if antithetic else 1) * int(math.ceil((unit_std / target) ** 2 - 1e-9))


def _convergence_trace(cumulative_mean: np.ndarray, unit_scale: int) -> Dict[str, List[Any]]:
    """Down-sample the running mean to a chart-sized, log-spaced trace."""
    n = len(cumulative_mean)
    if n <= _TRACE_POINTS:
        idx = np.arange(n)
    else:
        idx = np.unique(
            np.geomspace(1, n, _TRACE_POINTS).astype(int) - 1
        )
    return {
        "samples": [int((i + 1) * unit_scale) for i in idx],
        "estimate": [round(float(cumulative_mean[i]), 6) for i in idx],
    }


def classical_monte_carlo_price(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    option_type: str = "call",
    n_paths: int = 100_000,
    seed: int = 42,
    antithetic: bool = True,
    confidence_level: float = 0.95,
) -> Dict[str, Any]:
    """Price a European option by Monte Carlo simulation of GBM."""
    started = time.monotonic()
    rng = np.random.default_rng(seed)
    drift = (r - 0.5 * sigma**2) * T
    diffusion = sigma * math.sqrt(T)

    if antithetic:
        n_pairs = max(n_paths // 2, 1)
        z = rng.standard_normal(n_pairs)
        up = _discounted_payoff(S0 * np.exp(drift + diffusion * z), K, r, T, option_type)
        down = _discounted_payoff(S0 * np.exp(drift - diffusion * z), K, r, T, option_type)
        # The antithetic pair is the independent sampling unit, so the
        # standard error must be taken across pair averages - not across
        # the 2*n_pairs correlated draws.
        samples = 0.5 * (up + down)
        effective_paths = n_pairs * 2
        naive_std = float(np.concatenate([up, down]).std(ddof=1))
    else:
        z = rng.standard_normal(n_paths)
        samples = _discounted_payoff(
            S0 * np.exp(drift + diffusion * z), K, r, T, option_type
        )
        effective_paths = n_paths
        naive_std = float(samples.std(ddof=1))

    n_units = len(samples)
    paying = int(np.count_nonzero(samples))
    price = float(samples.mean())
    unit_std = float(samples.std(ddof=1)) if n_units > 1 else 0.0
    std_error = unit_std / math.sqrt(n_units) if n_units > 1 else 0.0
    z_score = float(norm.ppf(0.5 + confidence_level / 2.0))
    # Payoffs are skewed, so the interval is taken on the log scale. For many paths it equals the normal one;
    # for rare payoffs it missed the price in 5 to 6% of 6,000 runs, where the normal one missed 7%.
    enough = paying >= MIN_PAYING_UNITS
    spread = math.exp(z_score * std_error / price) if enough else None

    cumulative_mean = np.cumsum(samples) / np.arange(1, n_units + 1)
    unit_scale = 2 if antithetic else 1

    # Standard error a plain (non-antithetic) run would have achieved with
    # the same number of simulated paths, to quantify the variance
    # reduction rather than assert it.
    naive_std_error = naive_std / math.sqrt(effective_paths) if effective_paths > 1 else 0.0
    reduction = (naive_std_error / std_error) if std_error > 0 else None

    return {
        "method": "classical_monte_carlo",
        "price": round(price, 6),
        # A sample without a payoff knows nothing about its error, so it states none.
        "std_error": round(std_error, 6) if paying else None,
        "ci_low": round(price / spread, 6) if enough else None,
        "ci_high": round(price * spread, 6) if enough else None,
        "interval_note": None if enough else (
            f"No interval is stated: {paying} of {n_units:,} {'pairs of paths' if antithetic else 'paths'} "
            f"paid, and an interval needs {MIN_PAYING_UNITS}. Simulate more paths."
        ),
        "paying_units": paying,
        "confidence_level": confidence_level,
        "n_paths": int(effective_paths),
        "antithetic": bool(antithetic),
        "payoff_std": round(unit_std, 6),
        "variance_reduction_factor": round(reduction, 3) if reduction else None,
        "convergence": _convergence_trace(cumulative_mean, unit_scale),
        "duration_seconds": round(time.monotonic() - started, 4),
    }


def quasi_monte_carlo_price(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    option_type: str = "call",
    n_paths: int = 100_000,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> Dict[str, Any]:
    """Price a European option with randomized quasi-Monte Carlo.

    Sobol points fill the distribution evenly where random draws leave gaps. Each of the
    independent scrambles of the same points is one unbiased estimate; the price is their
    mean and the standard error comes from their spread.
    """
    from core.optimizers.montecarlo.errors import SCRAMBLES, _quasi_sizes, discounted_payoffs, payoff_spread

    started = time.monotonic()
    option = {"S0": S0, "K": K, "r": r, "sigma": sigma, "T": T, "option_type": option_type}
    size = _quasi_sizes(n_paths)
    runs = np.array([
        discounted_payoffs(option, qmc.Sobol(1, scramble=True, seed=seed * 1_000 + k).random_base2(size)[:, 0]) for k in range(SCRAMBLES)
    ])
    means, points = runs.mean(axis=1), runs.size
    price, std_error = float(means.mean()), float(means.std(ddof=1)) / math.sqrt(SCRAMBLES)
    half = float(student_t.ppf(0.5 + confidence_level / 2.0, SCRAMBLES - 1)) * std_error
    paying = int(np.count_nonzero(runs))
    enough = paying >= MIN_PAYING_UNITS
    prefixes = [2**j for j in range(size + 1)]
    spread = payoff_spread(option)[0]
    plain = spread / math.sqrt(points) if spread else 0.0

    def spread_of(n: int) -> Optional[float]:
        """Standard error of the run with the first ``n`` points of each scramble; None when too few of them paid."""
        part = runs[:, :n]
        if np.count_nonzero(part) < MIN_PAYING_UNITS:
            return None
        return round(float(part.mean(axis=1).std(ddof=1)) / math.sqrt(SCRAMBLES), 6)

    return {
        "method": "quasi_monte_carlo",
        "price": round(price, 6),
        "std_error": round(std_error, 6) if paying else None,
        "ci_low": round(max(price - half, 0.0), 6) if enough else None,
        "ci_high": round(price + half, 6) if enough else None,
        "interval_note": None if enough else (
            f"No interval is stated: {paying} of {points:,} points paid, and an interval needs {MIN_PAYING_UNITS}. Use more points."
        ),
        "paying_units": paying,
        "confidence_level": confidence_level,
        "n_paths": int(points),
        "scrambles": SCRAMBLES,
        "error_by_points": {"points": [int(SCRAMBLES * n) for n in prefixes], "std_error": [spread_of(n) for n in prefixes]},
        "antithetic": False,
        "payoff_std": round(float(runs.std()), 6),
        "variance_reduction_factor": round(plain / std_error, 3) if std_error > 0 and plain else None,
        "convergence": {
            "samples": [int(SCRAMBLES * n) for n in prefixes],
            "estimate": [round(float(runs[:, :n].mean()), 6) for n in prefixes],
        },
        "duration_seconds": round(time.monotonic() - started, 4),
    }
