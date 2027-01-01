"""E45 - The displayed portfolio against a continuous solver. Classical calculation, no circuit and no device.

Why. E20 to E23 rank the selection of a method among all selections, and E24 compares the portfolio that the
product displays with the one its classical steps give without a selection. Neither says how good the displayed
portfolio is. The review of 31 December 2026 proposed the missing comparison: final weights against a continuous
solver, on the same data and covariance, under the same limits. Written after the results of E24 were known; it
describes, it tests nothing that was fixed in advance.

Portfolios. The displayed weights stored by E24 (version 0.11.0): 30 instances of simulated market data, 10 at each
of 8, 12 and 16 assets. Per instance five runs of QAOA, five of its null, the exact optimum of the QUBO and the
selection "every asset", each after the product's classical weighting.

Two questions for each of them, with the estimators of the product (252 times the mean daily return, Ledoit-Wolf
covariance) on all assets of the instance:
  objective  J = lambda w'Sw - m'w at lambda 0.5 is what the last classical step minimises on the assets it is
             given, with at most 39.99% in one asset and a Herfindahl index of at most 0.33423. Its lowest value over
             all weights of all assets within the same two limits is a convex problem with one answer.
  risk       The highest return that any weights have at the risk of the displayed portfolio: within the same two
             limits, and without them (bought positions, fully invested).
The two limits are read from the code of the product, not typed in. Its documentation names 40% and 0.33. The second
one is raised to 1/3 + 0.001, so that three equal positions pass, and the weighting step keeps 0.0001 to both.

Checks. A displayed portfolio is tested against the limits first, and only one that meets them is counted. Gaps keep
their sign. A portfolio that is better than the best one within the limits by more than the rounding of the stored
weights stops the script: then the two do not solve the same problem.

The solver is Clarabel through CVXPY. The objective is solved a second time with SLSQP. All figures are in-sample:
they say how well the weights solve the stated problem, not how a portfolio will perform.

Usage: e45_portfolio_continuous.py
"""

from __future__ import annotations

import json
import os
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import cvxpy as cp  # noqa: E402
import numpy as np  # noqa: E402
from common import RESULTS, mean_ci, save  # noqa: E402
from core.postprocessing.degeneracy_guard import resolve_guard_thresholds  # noqa: E402
from core.postprocessing.policy import Policy  # noqa: E402
from core.postprocessing.same_risk import best_at_same_risk  # noqa: E402
from core.preprocessing import ledoit_wolf_covariance  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import e23_qaoa_product_data as e23  # noqa: E402

NAME = "e45_portfolio_continuous"
SOURCE = "e24_displayed_allocation_v0.11.0"
LAMBDA = 0.5
#: The limits of the product's weighting step for a request without limits of its own, with the margin it keeps to them.
LARGEST, CONCENTRATION = (resolve_guard_thresholds(None, None)[key] - 1e-4 for key in ("max_single", "max_hhi"))
#: The stored weights have six decimals.
ROUNDING = 2e-6
SAME_J = 1e-5
#: Half of the last digit of a percentage with one decimal.
SAME_RETURN = 5e-4
ARMS = ("method", "null", "optimum", "all")


def estimates(n: int, instance: int):
    returns = e23.prices_of(n, instance).pct_change().dropna()
    return returns.mean().values * 252.0, np.asarray(ledoit_wolf_covariance(returns, annualization_factor=252.0)[0], float)


def objective(w, mean, cov) -> float:
    return float(LAMBDA * w @ cov @ w - mean @ w)


def root_of(cov: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(cov)
    return np.sqrt(np.clip(values, 0.0, None))[:, None] * vectors.T


def lowest_objective(mean, cov) -> np.ndarray:
    w = cp.Variable(len(mean))
    rows = [cp.sum(w) == 1, w >= 0, w <= LARGEST, cp.sum_squares(w) <= CONCENTRATION]
    cp.Problem(cp.Minimize(LAMBDA * cp.sum_squares(root_of(cov) @ w) - mean @ w), rows).solve(solver=cp.CLARABEL)
    return np.clip(w.value, 0.0, None) / np.clip(w.value, 0.0, None).sum()


def lowest_objective_slsqp(mean, cov) -> float:
    """The same problem with another solver, from three starts."""
    n, rng, best = len(mean), np.random.default_rng(45), np.inf
    for start in (np.full(n, 1 / n), *rng.dirichlet(np.full(n, 4.0), size=2)):
        r = minimize(objective, start, args=(mean, cov), jac=lambda w, m, c: 2 * LAMBDA * c @ w - m, method="SLSQP", bounds=[(0, LARGEST)] * n,
                     constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}, {"type": "ineq", "fun": lambda w: CONCENTRATION - w @ w}],
                     options={"maxiter": 500, "ftol": 1e-13})
        if r.success:
            best = min(best, float(r.fun))
    return best


def highest_return(mean, cov, risk: float) -> np.ndarray:
    """Within the limits of the weighting step."""
    w = cp.Variable(len(mean))
    rows = [cp.sum(w) == 1, w >= 0, w <= LARGEST, cp.sum_squares(w) <= CONCENTRATION, cp.norm(root_of(cov) @ w) <= risk]
    cp.Problem(cp.Maximize(mean @ w), rows).solve(solver=cp.CLARABEL)
    return np.clip(w.value, 0.0, None) / np.clip(w.value, 0.0, None).sum()


def evaluate(shown, mean, cov, symbols, best_j: float) -> dict:
    w = np.asarray(shown, float)
    w = w / w.sum()                                                          # stored with six decimals
    risk, gain = float(np.sqrt(w @ cov @ w)), float(mean @ w)
    inside = float(mean @ highest_return(mean, cov, risk * (1 + 1e-9)))
    free = best_at_same_risk(mean, cov, Policy(), symbols, w)
    feasible = bool(w.max() <= LARGEST + ROUNDING and w @ w <= CONCENTRATION + ROUNDING)
    above, below = objective(w, mean, cov) - best_j, inside - gain
    assert not feasible or (above > -SAME_J and below > -SAME_J), f"better than the best within the limits: J {above}, return {-below}"
    assert free["proven"] and free["expected_return"] - gain > -SAME_J
    return {"J": objective(w, mean, cov), "meets_the_limits": feasible, "largest_weight": float(w.max()), "herfindahl": float(w @ w),
            "J_above_lowest": above, "return": gain, "risk": risk, "return_possible": inside, "return_possible_without_limits": free["expected_return"]}


def run_instance(row: dict) -> dict:
    mean, cov = estimates(row["n"], row["instance"])
    lowest = lowest_objective(mean, cov)
    best_j = objective(lowest, mean, cov)
    out = {"n": row["n"], "instance": row["instance"], "J_lowest": best_j, "J_lowest_slsqp": lowest_objective_slsqp(mean, cov),
           "assets_in_lowest": int((lowest > 0.01).sum()), "portfolios": []}
    shown = [(r["arm"], r["rep"], r["weights"]) for r in row["runs"]] + [(arm, 0, row[arm]["weights"]) for arm in ("optimum", "all")]
    for arm, rep, weights in shown:
        out["portfolios"].append({"arm": arm, "rep": rep, **evaluate(weights, mean, cov, row["symbols"], best_j)})
    return out


def summarise(rows: list) -> dict:
    out = {}
    for n in (*sorted({r["n"] for r in rows}), "all"):
        mine = [r for r in rows if n in ("all", r["n"])]
        cell = {"instances": len(mine)}
        for arm in ARMS:
            def per_instance(value) -> list:
                return [float(np.mean([value(p) for p in r["portfolios"] if p["arm"] == arm])) for r in mine]

            runs = [p for r in mine for p in r["portfolios"] if p["arm"] == arm]
            points = {"within": lambda p: 100 * (p["return_possible"] - p["return"]), "without": lambda p: 100 * (p["return_possible_without_limits"] - p["return"])}
            kept = [p for p in runs if p["meets_the_limits"]]
            cell[arm] = {
                "runs": len(runs), "runs_within_the_limits": len(kept), "lowest_signed_gap_J": min(p["J_above_lowest"] for p in kept),
                "lowest_signed_gap_points": min(points["within"](p) for p in kept),
                "J_above_lowest": mean_ci(per_instance(lambda p: p["J_above_lowest"])),
                "runs_at_lowest_J": int(sum(p["J_above_lowest"] <= SAME_J for p in kept)),
                "largest_J_above_lowest": max(p["J_above_lowest"] for p in runs),
                "return_points_below_possible": mean_ci(per_instance(points["within"])),
                "return_points_below_possible_without_limits": mean_ci(per_instance(points["without"])),
                "runs_with_the_return_possible": int(sum(p["return_possible"] - p["return"] <= SAME_RETURN for p in kept)),
                "largest_points_below_possible": max(points["within"](p) for p in runs),
                "return_mean": float(np.mean(per_instance(lambda p: 100 * p["return"]))), "risk_mean": float(np.mean(per_instance(lambda p: 100 * p["risk"])))}
        out[str(n)] = cell
    return out


def main() -> None:
    started = time.time()
    rows = [run_instance(row) for row in json.loads((RESULTS / f"{SOURCE}.json").read_text())["instances"]]
    worst = max(abs(r["J_lowest"] - r["J_lowest_slsqp"]) for r in rows)
    assert worst < 1e-6, f"the two solvers differ by {worst}"
    summary = summarise(rows)
    for n, cell in summary.items():
        for arm in ARMS:
            c = cell[arm]
            print(f"n {n:>3} {arm:8s} within the limits {c['runs_within_the_limits']}, signed from {c['lowest_signed_gap_J']:.1e} and {c['lowest_signed_gap_points']:.1e} points; J above lowest {c['J_above_lowest']['mean']:.5f} ± {c['J_above_lowest']['ci95']:.5f} (at the lowest {c['runs_at_lowest_J']}/{c['runs']}) "
                  f"return {c['return_mean']:.1f}% at risk {c['risk_mean']:.1f}%, below the possible {c['return_points_below_possible']['mean']:.2f} ± "
                  f"{c['return_points_below_possible']['ci95']:.2f} points (none {c['runs_with_the_return_possible']}), largest {c['largest_points_below_possible']:.2f}; "
                  f"without limits {c['return_points_below_possible_without_limits']['mean']:.2f}")
    save(NAME, {"source": SOURCE, "lambda": LAMBDA, "limits": {"largest_weight": LARGEST, "herfindahl": CONCENTRATION},
                "largest_difference_of_the_two_solvers": worst, "summary": summary, "instances": rows, "wall_s": round(time.time() - started, 1)})


if __name__ == "__main__":
    main()
