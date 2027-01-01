"""The error of every pricing method at the same number of evaluations, against both targets.

A method that works on the price grid converges to the price on the grid. Its error
against the exact price keeps the bias of the grid, however many circuits it runs. The
classical methods here work on the continuous distribution and converge to the exact
price. So each method has two errors, and both are stated for all of them.

The sum over the grid is the simplest answer on a grid: 2^n payoffs, each with its
probability, give the price on the grid without any error.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
from scipy.stats import norm, qmc

from core import run_checks
from core.optimizers.montecarlo.classical import MIN_PAYING_UNITS
from core.optimizers.montecarlo.grid import PriceGrid
from core.optimizers.montecarlo.qae import MAX_GROVER_POWER, _fisher_standard_error, exponential_schedule

#: Independent scrambles behind a quasi-Monte Carlo estimate; their spread is its standard error.
#: With 64 the 95% interval held the exact price in 94.7 to 95.2% of 600 runs, with 16 in 91%:
#: the few points in the far tail make the spread of a small number of scrambles uneven.
SCRAMBLES = 64
#: Points of one scramble in the chart, as powers of two.
_CHART_LOG2 = range(0, 15)
_CHART_COSTS = (100, 1_000, 10_000, 100_000, 1_000_000)
#: The control with equal time stops here, also for a run that took longer.
_TIME_LIMIT = 1.0
#: Decimals of an error in the table.
_DIGITS = 5
#: Largest number of points of one scramble in it, as a power of two.
_MOST_LOG2 = 20
_COLORS = {"random": "#94a3b8", "antithetic": "#E69F00", "quasi": "#009E73", "qae": "#7c3aed", "sum": "#D55E00", "run": "#0072B2"}


def discounted_payoffs(option: Dict[str, Any], uniform: np.ndarray) -> np.ndarray:
    """Discounted payoff at these points of the unit interval, through the inverse of the price distribution."""
    sigma, maturity, rate = float(option["sigma"]), float(option["T"]), float(option["r"])
    z = norm.ppf(np.clip(uniform, 1e-16, 1 - 1e-16))
    terminal = float(option["S0"]) * np.exp((rate - 0.5 * sigma**2) * maturity + sigma * math.sqrt(maturity) * z)
    gain = float(option["K"]) - terminal if option.get("option_type") == "put" else terminal - float(option["K"])
    return math.exp(-rate * maturity) * np.maximum(gain, 0.0)


def payoff_spread(option: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    """Standard deviation of the discounted payoff of one path, and of the mean payoff of an antithetic pair.

    From the moments of the lognormal price, so a payoff that is paid once in a million paths
    counts as well. None when the chance of a payoff is too small for the arithmetic.
    """
    strike, sigma, maturity, rate = (float(option[key]) for key in ("K", "sigma", "T", "r"))
    s, drift = sigma * math.sqrt(maturity), (rate - 0.5 * sigma**2) * maturity
    middle = float(option["S0"]) * math.exp(drift)  # the price at z = 0
    edge = (math.log(strike / float(option["S0"])) - drift) / s  # the option pays beyond this z
    put = option.get("option_type") == "put"
    reach = edge if put else -edge
    # Chance of a payoff, and the first two moments of the price where it is paid.
    chance, first, second = norm.cdf([reach, reach - s, reach - 2 * s] if put else [reach, reach + s, reach + 2 * s])
    first, second = middle * math.exp(s**2 / 2) * first, middle**2 * math.exp(2 * s**2) * second
    mean = strike * chance - first if put else first - strike * chance
    square = second - 2 * strike * first + strike**2 * chance
    variance = square - mean**2
    if chance <= 0 or variance <= 1e-12 * strike**2 * chance:
        return None, None
    both = 0.0  # mean of the product of the two payoffs of a pair: both pay for |z| < reach
    if reach > 0:
        inside = norm.cdf(reach - s) - norm.cdf(-reach - s)
        both = (middle**2 + strike**2) * (norm.cdf(reach) - norm.cdf(-reach)) - 2 * strike * middle * math.exp(s**2 / 2) * inside
    discount = math.exp(-rate * maturity)
    return discount * math.sqrt(variance), discount * math.sqrt(max((variance + both - mean**2) / 2, 0.0))


class Scrambles(NamedTuple):
    """An estimate from ``SCRAMBLES`` scrambles of the same Sobol points."""

    points: int  # of all scrambles together: the work of the one estimate
    error: Optional[float]  # root mean square error of their mean; None when too few points found a payoff to tell
    seconds: float


def scrambled_estimate(option: Dict[str, Any], price: float, log2: int, seed: int = 0) -> Scrambles:
    """Error of the mean of ``SCRAMBLES`` scrambles of 2^log2 points, measured on them against the exact price."""
    started = time.monotonic()
    means, paying = np.empty(SCRAMBLES), 0
    for k in range(SCRAMBLES):  # one scramble in memory at a time
        payoffs = discounted_payoffs(option, qmc.Sobol(1, scramble=True, seed=seed + k).random_base2(log2)[:, 0])
        means[k] = payoffs.mean()
        paying += int(np.count_nonzero(payoffs))
    used, known = time.monotonic() - started, paying >= MIN_PAYING_UNITS
    return Scrambles(SCRAMBLES << log2, float(np.sqrt(np.mean((means - price) ** 2) / SCRAMBLES)) if known else None, used)


def _quasi_sizes(evaluations: int) -> int:
    """Points of one scramble, as a power of two, so that all scrambles together stay within ``evaluations``."""
    return max(0, int(math.log2(max(evaluations / SCRAMBLES, 1.0))))


def _within(option: Dict[str, Any], price: float, budget_s: float) -> Optional[Scrambles]:
    """The largest estimate that is finished within ``budget_s``; None when not even one point for each scramble is."""
    best = None
    for log2 in range(_MOST_LOG2 + 1):
        made = scrambled_estimate(option, price, log2, seed=1_000)
        if made.seconds > budget_s:
            break
        best = made
        if log2 > 8 and 1.8 * made.seconds > budget_s:  # the next one has twice the points
            break
    return best


def errors_chart(option: Dict[str, Any], price: float, grid: Optional[PriceGrid], shots: int, own: Dict[str, Any]) -> Dict[str, Any]:
    """Error against the number of evaluations, both on log scales."""
    single, pair = payoff_spread(option)
    quasi = [scrambled_estimate(option, price, k) for k in _CHART_LOG2]
    line = {"pointRadius": 0, "fill": False, "tension": 0, "borderWidth": 2, "showLine": True}

    def series(label: str, color: str, points: List[Tuple[float, float]], **style: Any) -> Dict[str, Any]:
        return {"label": label, "data": [{"x": float(x), "y": float(y)} for x, y in points], "borderColor": color, "backgroundColor": color, **{**line, **style}}

    datasets = [
        series("Random paths", _COLORS["random"], [(n, single / math.sqrt(n)) for n in _CHART_COSTS] if single else []),
        series("Antithetic pairs", _COLORS["antithetic"], [(n, pair / math.sqrt(n / 2)) for n in _CHART_COSTS] if pair else []),
        series("Quasi-Monte Carlo", _COLORS["quasi"], [(made.points, made.error) for made in quasi if made.error]),
    ]
    if grid is not None:
        bias, ceiling = grid.exact_discretized_price - price, grid.payoff_ceiling
        theta = math.asin(math.sqrt(min(1.0, grid.exact_discretized_price / ceiling)))
        powers = [exponential_schedule(2**k) for k in range(int(math.log2(MAX_GROVER_POWER)) + 1)]
        points = [(shots * sum(2 * p + 1 for p in s), _fisher_standard_error(theta, s, shots) * ceiling) for s in powers]
        datasets += [
            series("Amplitude estimation, against the exact price", _COLORS["qae"], [(x, math.hypot(y, bias)) for x, y in points]),
            series("Amplitude estimation, against the price on the grid", _COLORS["qae"], points, borderDash=[6, 4]),
            series(f"Sum over the {grid.n_bins} prices of the grid", _COLORS["sum"], [(grid.n_bins, max(abs(bias), 1e-9))], showLine=False, pointRadius=6, pointStyle="rectRot"),
        ]
    datasets = [entry for entry in datasets if entry["data"]]  # an error that is not known is no point of the chart
    if own.get("error"):
        datasets.append(series("This run, its own error", _COLORS["run"], [(own["evaluations"], abs(own["error"]))], showLine=False, pointRadius=7, pointStyle="star", borderWidth=3))
    return {
        "name": "method_errors" if grid is None else "method_errors_grid", "kind": "comparison", "title": "Error against the number of evaluations", "stage": "post", "format": "chartjs",
        "spec": {"type": "line", "data": {"datasets": datasets}, "options": {
            "plugins": {"legend": {"position": "bottom"}},
            "scales": {
                "x": {"type": "logarithmic", "title": {"display": True, "text": "Payoff evaluations (log)"}, "ticks": {"maxTicksLimit": 8, "maxRotation": 0}},
                "y": {"type": "logarithmic", "title": {"display": True, "text": "Expected error (log)"}, "ticks": {"maxTicksLimit": 7}},
            }}},
    }


def controls(option: Dict[str, Any], price: float, *, label: str, error: Optional[float], evaluations: int, seconds_used: float,
             grid: Optional[PriceGrid] = None, skip: str = "") -> Dict[str, Any]:
    """The run next to classical methods with at most as many evaluations, and with at most as much time.

    ``error`` is the standard error of the run. ``skip`` leaves out the classical method the run itself is.
    Random paths that found no payoff cannot tell their error; the run then has the expected error of its method.
    Every column states the evaluations it really has. A method whose smallest design does not fit is named
    and has no error, and so is one whose error the run cannot know.
    """
    single, pair = payoff_spread(option)
    bias = 0.0 if grid is None else grid.exact_discretized_price - price
    pairs, budget, number = evaluations // 2, min(seconds_used, _TIME_LIMIT), run_checks.count(evaluations)
    of_random, of_pairs = single and single / math.sqrt(evaluations), pair and pairs and pair / math.sqrt(pairs)
    if error is None:
        error = {"random": of_random, "antithetic": of_pairs}.get(skip) or None
    fitting = scrambled_estimate(option, price, _quasi_sizes(evaluations)) if evaluations >= SCRAMBLES else None
    timed = None if skip == "quasi" else _within(option, price, budget)
    limit = "same time" if budget == seconds_used else f"up to {run_checks.seconds(budget)}"

    columns = [{"key": "run", "label": "This run", "sub": label}]
    exact: Dict[str, Optional[float]] = {"run": None if error is None else math.hypot(error, bias)}
    for key, name, value, sub in (
        ("random", "Random paths", of_random, f"same number, {number}"),
        ("antithetic", "Antithetic pairs", of_pairs, f"same number, {run_checks.count(2 * pairs)}"),
        ("quasi", "Quasi-Monte Carlo", fitting and fitting.error,
         f"{run_checks.count(fitting.points)} points, the most in {SCRAMBLES} equal scrambles within {number}" if fitting
         else f"needs at least {SCRAMBLES} points, one for each scramble"),
        ("time", "Quasi-Monte Carlo", timed and timed.error,
         f"{limit}, {run_checks.count(timed.points)} points in {run_checks.seconds(timed.seconds)}" if timed else f"{limit}, no estimate was finished"),
    ):
        if key != skip and not (key == "time" and skip == "quasi"):
            columns.append({"key": key, "label": name, "sub": sub})
            exact[key] = value or None
    fits = {"quasi": fitting is not None, "time": timed is not None}

    def cell(key: str, value: Optional[float]) -> Dict[str, Any]:
        if value is None:
            return run_checks.cell(text="not known" if fits.get(key, True) else "-")
        if 0.0 < value < 0.5 * 10.0 ** -_DIGITS:  # never printed as zero
            return run_checks.cell(text=f"below {10.0 ** -_DIGITS:.{_DIGITS}f}")
        return run_checks.cell(value)

    def cells(values: Dict[str, Optional[float]]) -> Dict[str, Any]:
        return {key: cell(key, value) for key, value in values.items()}

    rows = []
    if grid is not None:
        columns.append({"key": "sum", "label": "Sum over the grid", "sub": f"{grid.n_bins} evaluations"})
        exact["sum"] = abs(bias)
        on_grid = {key: None if value is None else math.hypot(value, bias) for key, value in exact.items()}
        on_grid["run"], on_grid["sum"] = error, 0.0
        rows.append({"label": "Expected error against the price on the grid", "cells": cells(on_grid)})
    rows.append({"label": "Expected error against the exact price", "cells": cells(exact)})

    known = {key: exact[key] for key in ("random", "antithetic", "quasi") if exact.get(key) is not None}
    if known:
        best = min(known, key=known.get)
        name = {"random": "random paths", "antithetic": "antithetic pairs", "quasi": "quasi-Monte Carlo"}[best]
        work = f" ({run_checks.count(fitting.points)} points)" if best == "quasi" else ""
        reading = f"With at most {number} evaluations the expected error from the exact price is {known[best]:.2g} with {name}{work}"
        reading += "." if exact["run"] is None else f" and {exact['run']:.2g} with this run."
    else:
        reading = "A payoff is so rare here that no method states its error at this number of evaluations."
    if grid is not None:
        reading += f" The sum over the {grid.n_bins} prices of the grid gives the price on the grid without an error."
    return run_checks.controls_block(title="Compared at the same number of evaluations or fewer", measure="Expected error", better="lower", digits=_DIGITS,
                                     columns=columns, rows=rows, reading=reading)
