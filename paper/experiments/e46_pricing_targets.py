"""E46 - Option pricing: both targets, and the strongest classical methods. Classical calculation, no circuit.

Why. E1 measures amplitude estimation against the price on its grid, and the classical baseline against the exact
price. The review of 31 December 2026 proposed both errors for every method, next to the exact sum over the grid and
to randomized quasi-Monte Carlo. Written after the results of E1 were known; it describes, it tests nothing that
was fixed in advance.

Contract and grid are those of E1: a European call at the money, one year, 5 price qubits, 32 prices.
  amplitude estimation, grid samples, antithetic paths   the errors stored by E1, 50 replicates for each point
  quasi-Monte Carlo   scrambled Sobol points through the inverse normal distribution, 50 scrambles for each point,
                      on the continuous distribution
  sum over the grid   32 payoffs, each with its probability: the price on the grid without any error
Errors are the root mean square over the replicates, against the price on the grid and against Black-Scholes. The
error of a method that works on the grid contains the bias of the grid as soon as the exact price is the target.
Cost is the number of payoff evaluations: samples, paths, points, or oracle queries of a circuit.

One price at one date is a smooth integral over one variable, the best case for quasi-Monte Carlo; a payoff that
depends on a whole path has many variables.

Usage: e46_pricing_targets.py
"""

from __future__ import annotations

import json
import math
import os
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from common import RESULTS, bootstrap_slope, point_seed, rmse_ci, save  # noqa: E402
from core.optimizers.montecarlo.blackscholes import black_scholes_price  # noqa: E402
from core.optimizers.montecarlo.grid import build_price_grid  # noqa: E402
from scipy.stats import norm, qmc  # noqa: E402

import e1_montecarlo as e1  # noqa: E402

NAME = "e46_pricing_targets"
LOG2_POINTS = range(3, 21)
#: Points whose error is above the rounding of the calculation; the slope is fitted to them.
FITTED = range(3, 17)
REPS = 50


def sobol_price(log2: int, rep: int) -> float:
    """Discounted mean payoff over 2^log2 scrambled Sobol points."""
    u = qmc.Sobol(1, scramble=True, seed=point_seed(46, log2, rep)).random_base2(log2)[:, 0]
    z = norm.ppf(np.clip(u, 1e-16, 1 - 1e-16))
    terminal = e1.S0 * np.exp((e1.R - 0.5 * e1.SIGMA ** 2) * e1.T + e1.SIGMA * math.sqrt(e1.T) * z)
    return float(math.exp(-e1.R * e1.T) * np.maximum(terminal - e1.K, 0.0).mean())


def row(cost: int, errors, bias: float, on_grid: bool) -> dict:
    """RMSE against both targets. ``errors`` are against the grid price for a method on the grid, else against the exact one."""
    e = np.asarray(errors, float)
    grid, exact = (e, e + bias) if on_grid else (e - bias, e)
    g, x = rmse_ci(grid, seed=cost % 100_003), rmse_ci(exact, seed=cost % 100_003)
    return {"cost": int(cost), "rmse_grid": g["rmse"], "rmse_grid_ci": [g["lo"], g["hi"]], "rmse_exact": x["rmse"], "rmse_exact_ci": [x["lo"], x["hi"]]}


def cost_for(rows: list, field: str, error: float):
    """Cost at which the error is reached for the first time, interpolated between two points; None when it is not reached."""
    for a, b in zip(rows, rows[1:]):
        if a[field] >= error >= b[field]:
            share = (math.log(a[field]) - math.log(error)) / (math.log(a[field]) - math.log(b[field]))
            return float(math.exp(math.log(a["cost"]) + share * (math.log(b["cost"]) - math.log(a["cost"]))))
    return float(rows[0]["cost"]) if rows[0][field] <= error else None


def main() -> None:
    started = time.time()
    stored = json.loads((RESULTS / "e1_montecarlo.json").read_text())
    exact = black_scholes_price(e1.S0, e1.K, e1.R, e1.SIGMA, e1.T, "call")
    grid = build_price_grid(e1.S0, e1.K, e1.R, e1.SIGMA, e1.T, "call", e1.N_QUBITS)
    bias = float(grid.exact_discretized_price) - exact
    assert abs(exact - stored["instance"]["black_scholes"]) < 1e-9 and abs(bias + exact - stored["instance"]["discretized_target"]) < 1e-9

    sobol = {k: [sobol_price(k, rep) - exact for rep in range(REPS)] for k in LOG2_POINTS}
    methods = {
        "amplitude_estimation": [row(r["queries"], r["err_vs_target"], bias, True) for r in stored["mlae"]],
        "grid_samples": [row(r["n_samples"], r["err"], bias, True) for r in stored["classical_discretized"]],
        "antithetic_paths": [row(r["n_paths"], r["err"], bias, False) for r in stored["classical"]],
        "quasi_monte_carlo": [row(2 ** k, sobol[k], bias, False) for k in LOG2_POINTS],
    }
    costs = {target: {str(eps): {name: cost_for(rows, field, eps) for name, rows in methods.items()} for eps in e1.EPS}
             for target, field in (("grid", "rmse_grid"), ("exact", "rmse_exact"))}
    slope = bootstrap_slope([2 ** k for k in FITTED], [sobol[k] for k in FITTED])
    lowest = {name: min(r["rmse_exact"] for r in rows) for name, rows in methods.items()}

    print(f"exact {exact:.6f}, grid {exact + bias:.6f}, bias {bias:+.6f} ({100 * bias / exact:+.2f}%), {len(grid.probabilities)} terms; Sobol slope {slope}")
    for name, rows in methods.items():
        print(name, " ".join(f"{r['cost']}:{r['rmse_grid']:.2g}/{r['rmse_exact']:.2g}" for r in rows))
    print(json.dumps(costs, indent=1))
    save(NAME, {"contract": {"S0": e1.S0, "K": e1.K, "r": e1.R, "sigma": e1.SIGMA, "T": e1.T, "n_qubits": e1.N_QUBITS},
                "black_scholes": exact, "grid_price": exact + bias, "bias": bias, "bias_pct": 100 * bias / exact,
                "sum_over_the_grid": {"evaluations": len(grid.probabilities), "error_grid": 0.0, "error_exact": abs(bias)},
                "replicates": REPS, "methods": methods, "cost_for_error": costs, "lowest_error_exact": lowest,
                "quasi_monte_carlo_slope": {"points": [2 ** k for k in FITTED], "value": slope[0], "ci95": [slope[1], slope[2]]},
                "quasi_monte_carlo_errors": {str(2 ** k): v for k, v in sobol.items()}, "wall_s": round(time.time() - started, 1)})


if __name__ == "__main__":
    main()
