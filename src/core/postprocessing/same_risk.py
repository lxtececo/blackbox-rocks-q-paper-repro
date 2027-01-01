"""The best portfolio at the risk of the one that is shown, within the same limits.

A rank among selections says how good the chosen assets are for the objective of
a method. It does not say how good the portfolio is that the user gets. This
module answers that: same price history, same estimates, same limits, only the
shares are free. The answer is the highest return that any such portfolio has
at the risk of the one shown, so it holds for every method, whatever it
minimises.

A portfolio and a bound are computed apart. Portfolios come from a convex program
on a set of holdings, and each one is checked against the limits and the risk
before it counts. Bounds come from a linear program that holds every allowed
portfolio: the limits, and for the risk a tangent at each portfolio seen so far.
Without limits that count holdings one round closes the gap. With them the linear
program has whole numbers for the holdings, proposes the next ones, and gets
tighter with each tangent, until the gap is closed or the time is over.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional, Sequence

import numpy as np

from core.postprocessing.policy import ZERO, LimitsProgram, Policy, limits_on, violations

logger = logging.getLogger(__name__)

#: Returns closer than this count as equal: a thousandth of a percentage point a year.
SAME_RETURN = 1e-5
#: A portfolio may have this share more risk than the one shown, and its shares may miss 1 by this much: the accuracy of the solver.
TOLERANCE = 1e-6
#: The search for the set of holdings ends here and states its bound.
SECONDS = 5.0


def _shares(mean: np.ndarray, root: np.ndarray, policy: Policy, names: Sequence[str], floors: np.ndarray, at_risk: bool) -> Optional[np.ndarray]:
    """Shares of these holdings with the highest return at a risk of 1 in the unit of ``root``; without ``at_risk`` those with the lowest risk."""
    import cvxpy as cp

    shares = cp.Variable(len(names))
    rows = [cp.sum(shares) == 1, *limits_on(shares, policy, names, floors)]
    spread = cp.norm(root @ shares)
    try:
        cp.Problem(cp.Maximize(mean @ shares) if at_risk else cp.Minimize(spread), [*rows, spread <= 1] if at_risk else rows).solve(solver=cp.CLARABEL)
    except Exception as exc:  # noqa: BLE001 - a comparison that fails never fails a run
        logger.warning("[SAME-RISK] %s", exc)
        return None
    if shares.value is None:
        return None
    found = np.where(shares.value > ZERO, shares.value, 0.0)
    return found / found.sum() if found.sum() > 0 else None


def best_at_same_risk(mean: np.ndarray, covariance: np.ndarray, policy: Policy, symbols: Sequence[str],
                      shown: np.ndarray, seconds: float = SECONDS) -> Optional[Dict[str, Any]]:
    """The highest yearly return found within the limits at the risk of ``shown``, which has to meet them.

    ``bound`` is a return that no portfolio within the limits exceeds at this risk;
    ``proven`` tells that it equals the one returned. None when there is nothing to
    compare, or when a portfolio and the bound contradict each other.
    """
    deadline = time.monotonic() + seconds
    symbols, n = list(symbols), len(symbols)
    mean, shown = np.asarray(mean, float), np.asarray(shown, float)
    values, vectors = np.linalg.eigh(np.asarray(covariance, float))
    root = np.sqrt(np.clip(values, 0.0, None))[:, None] * vectors.T
    risk = float(np.linalg.norm(root @ shown))
    program = LimitsProgram(policy, symbols)
    if risk <= 0 or not program.counts:
        return None
    scaled = root / risk  # the risk of the portfolio shown is 1 from here on
    cost = np.zeros(program.size)
    cost[program.w] = -mean
    best, bound = shown, np.inf

    def consider(shares: Optional[np.ndarray]) -> None:
        nonlocal best
        if (shares is not None and mean @ shares > mean @ best and abs(shares.sum() - 1) <= TOLERANCE
                and np.linalg.norm(scaled @ shares) <= 1 + TOLERANCE and not violations(dict(zip(symbols, shares)), policy)):
            best = shares

    def tangent(shares: Optional[np.ndarray]) -> None:
        """No portfolio at this risk is beyond the tangent of the risk at ``shares``."""
        spread = 0.0 if shares is None else float(np.linalg.norm(scaled @ shares))
        if spread > 0:
            program.add([(program.w, (scaled.T @ (scaled @ shares) / spread)[None, :])], -np.inf, 1.0)

    free = _shares(mean, scaled, policy, symbols, np.zeros(n), at_risk=True)
    consider(free)
    tangent(free)
    tangent(shown)
    relaxed = program.solve(cost, max(1.0, seconds), relaxed=True)
    if relaxed.x is None or relaxed.status != 0:
        return None
    bound = -float(relaxed.fun)
    while program.integral and bound - mean @ best > SAME_RETURN and time.monotonic() < deadline:
        proposal = program.solve(cost, max(0.1, deadline - time.monotonic()))
        if proposal.mip_dual_bound is not None and np.isfinite(proposal.mip_dual_bound):
            bound = min(bound, -float(proposal.mip_dual_bound))
        if proposal.x is None or proposal.status != 0:
            break
        held, floors = program.chosen(proposal.x)
        names, full = [s for s, yes in zip(symbols, held) if yes], np.zeros(n)
        found = _shares(mean[held], scaled[:, held], policy, names, floors[held], at_risk=True)
        if found is None:  # these holdings do not get down to the risk: their lowest risk makes the cut
            found = _shares(mean[held], scaled[:, held], policy, names, floors[held], at_risk=False)
            if found is None:
                break
        full[held] = found
        consider(full)
        tangent(full)
        tangent(np.clip(proposal.x[program.w], 0.0, None))

    gain = float(mean @ best)
    if gain > bound + SAME_RETURN:
        logger.warning("[SAME-RISK] a portfolio with a return of %.8f is above the bound %.8f", gain, bound)
        return None
    return {
        "expected_return": gain, "volatility": float(np.linalg.norm(root @ best)), "shortfall": max(0.0, gain - float(mean @ shown)),
        "allocation": {s: float(w) for s, w in zip(symbols, best)}, "holdings": int(np.count_nonzero(best > ZERO)),
        "bound": max(bound, gain), "proven": bool(bound - gain <= SAME_RETURN),
    }
