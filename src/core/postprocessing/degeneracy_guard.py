"""Degeneracy guard for quantum optimizer allocations.

Some quantum methods (VQE, QAOA, PCE) can converge to degenerate
corner solutions - a single asset at 100 %, or a handful of assets at
equal weight - that violate any reasonable diversification target and
mislead the user. This module detects those cases post-hoc and applies
a classical mean-variance fallback across the top-k assets by Sharpe
ratio so the returned portfolio is always usable.

The guard is a **safety net**: it runs after each method's own
post-processing (e.g. the CVaR-VQE adapter's ``classical_reweight``)
and only fires when the final allocation still trips one of the
concentration thresholds. When it does fire it records enough
telemetry that the AI peer reviewer + Job History modal can explain
exactly why.

Rationale for the defaults
--------------------------
* ``min_active = 3``   - a 2-name portfolio is normally an explicit
  user request; anything less than 3 non-zero positions after the
  optimiser ran on ≥ 5 candidates is almost always a solver failure.
* ``max_hhi = 0.33``   - an HHI above 0.33 corresponds to an
  effective N of < ~3.0 - a 3-name portfolio where one name
  dominates. Empirically the QAOA / VQE simulator failure modes on
  ≥10 candidates cluster around HHI 0.33-0.45; anything cleaner is
  a legitimately concentrated but non-degenerate solution.
  (Tightened from 0.35 → 0.33 on 2026-07-07 after a staging run
  landed at HHI=0.340 and slipped past the old threshold.)
* ``max_single = 0.40``- single-name cap. Real QAOA runs on 10
  candidates have collapsed to top-1 = 47 % without the user asking
  for it; 0.40 catches those without flagging a healthy 4-5 name
  Sharpe-tilted portfolio (top-1 ≈ 0.30-0.35).

None of these fire for legitimate user-requested concentration when
the request itself carries ``cardinality.max_assets == 2`` or an
explicit ``max_single_position`` above 0.4 - callers pass thresholds
through ``constraints`` overrides and the guard relaxes ``max_hhi``
automatically to ``max_single ** 2 + 0.05`` in that case.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


DEFAULT_MIN_ACTIVE = 3
# 2026-07-07: tightened from 0.35 → 0.33 after staging showed the
# "unlucky middle" scenario where a QAOA run at balanced tier landed
# just under the previous threshold (HHI=0.34) and skipped the guard,
# producing a materially worse Sharpe than adjacent tiers that did
# trigger the top-K spread. See conversation notes for job triplet
# 0f7ae945 / d2eb2e7c / 6f7ff75d.
DEFAULT_MAX_HHI = 0.33
DEFAULT_MAX_SINGLE = 0.40
DEFAULT_SPREAD_K = 5
DEFAULT_MIN_WEIGHT = 0.01


def compute_concentration_metrics(weights: Dict[str, float]) -> Dict[str, float]:
    """Return HHI, effective_n, max_weight, num_active for a weights dict."""
    if not weights:
        return {"hhi": 1.0, "effective_n": 0.0, "max_weight": 0.0, "num_active": 0}
    try:
        arr = np.asarray([float(v or 0.0) for v in weights.values()], dtype=float)
    except (TypeError, ValueError):
        return {"hhi": 1.0, "effective_n": 0.0, "max_weight": 0.0, "num_active": 0}
    arr = np.clip(arr, 0.0, None)
    total = float(arr.sum())
    if total > 0:
        arr = arr / total
    hhi = float(np.sum(arr ** 2)) if arr.size else 1.0
    return {
        "hhi": hhi,
        "effective_n": float(1.0 / hhi) if hhi > 0 else 0.0,
        "max_weight": float(arr.max()) if arr.size else 0.0,
        "num_active": int(np.sum(arr > DEFAULT_MIN_WEIGHT)),
    }


def is_degenerate(
    weights: Dict[str, float],
    min_active: int = DEFAULT_MIN_ACTIVE,
    max_hhi: float = DEFAULT_MAX_HHI,
    max_single: float = DEFAULT_MAX_SINGLE,
) -> Tuple[bool, Dict[str, float]]:
    """Return ``(is_degenerate, metrics)``.

    Degenerate when **any** of these hold:
    * ``num_active < min_active`` - too few active positions
    * ``hhi > max_hhi``           - Herfindahl above threshold
    * ``max_weight > max_single`` - single-asset domination
    """
    m = compute_concentration_metrics(weights)
    degenerate = (
        m["num_active"] < min_active
        or m["hhi"] > max_hhi
        or m["max_weight"] > max_single
    )
    return degenerate, m


def _classical_topk_weights(
    prices: pd.DataFrame,
    k: int,
) -> Dict[str, float]:
    """Long-only minimum-variance across top-k assets by Sharpe.

    Falls back to equal-weight when the QP fails (e.g. singular
    covariance) or SciPy is unavailable.
    """
    if prices is None or prices.empty:
        return {}
    symbols = [str(s) for s in prices.columns]
    if not symbols:
        return {}
    rets = prices.pct_change().dropna()
    if rets.empty:
        w = 1.0 / min(len(symbols), max(k, 1))
        top = symbols[: max(k, 1)]
        return {s: w for s in top}

    mu = rets.mean() * 252.0
    sd = rets.std() * np.sqrt(252.0)
    sharpe = (mu / sd.replace(0.0, np.nan)).fillna(0.0)
    k_eff = min(max(k, 1), len(symbols))
    top = sharpe.sort_values(ascending=False).head(k_eff).index.tolist()

    try:
        from scipy.optimize import minimize  # type: ignore

        cov = rets[top].cov().values * 252.0
        n = len(top)

        def _obj(w: np.ndarray) -> float:
            return float(w @ cov @ w)

        cons = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
        bnds = [(0.0, 1.0)] * n
        x0 = np.full(n, 1.0 / n)
        res = minimize(
            _obj, x0, method="SLSQP", bounds=bnds, constraints=cons,
            options={"maxiter": 200, "ftol": 1e-8},
        )
        if getattr(res, "success", False):
            w = np.clip(res.x, 0.0, None)
            s = float(w.sum())
            if s > 0:
                w = w / s
                return {sym: float(wi) for sym, wi in zip(top, w)}
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "degeneracy-guard: min-var QP failed (%s); using equal-weight", exc,
        )

    w = 1.0 / len(top)
    return {s: float(w) for s in top}


def apply_degeneracy_guard(
    weights: Dict[str, float],
    prices: Optional[pd.DataFrame] = None,
    min_active: int = DEFAULT_MIN_ACTIVE,
    max_hhi: float = DEFAULT_MAX_HHI,
    max_single: float = DEFAULT_MAX_SINGLE,
    spread_k: int = DEFAULT_SPREAD_K,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Detect and repair degenerate quantum allocations.

    Returns ``(weights_out, telemetry)``. ``weights_out`` is the input
    dict when non-degenerate, otherwise a classical spread across the
    top-``spread_k`` assets by Sharpe. ``telemetry`` always carries the
    "before" metrics + thresholds; when applied it also carries the
    "after" metrics, the trigger reason, and the selected symbols.
    """
    before_deg, before_metrics = is_degenerate(
        weights, min_active=min_active, max_hhi=max_hhi, max_single=max_single,
    )
    telemetry: Dict[str, Any] = {
        "applied": False,
        "reason": None,
        "before": before_metrics,
        "thresholds": {
            "min_active": min_active,
            "max_hhi": max_hhi,
            "max_single": max_single,
        },
    }
    if not before_deg:
        return weights, telemetry

    reasons = []
    if before_metrics["num_active"] < min_active:
        reasons.append(f"num_active={before_metrics['num_active']}<{min_active}")
    if before_metrics["hhi"] > max_hhi:
        reasons.append(f"hhi={before_metrics['hhi']:.3f}>{max_hhi}")
    if before_metrics["max_weight"] > max_single:
        reasons.append(f"max_weight={before_metrics['max_weight']:.3f}>{max_single}")
    telemetry["reason"] = "; ".join(reasons)

    if prices is None or prices.empty:
        logger.warning(
            "degeneracy-guard: %s but no prices supplied - cannot spread; "
            "returning raw weights", telemetry["reason"],
        )
        telemetry["applied"] = False
        telemetry["spread_skipped_reason"] = "no_prices"
        return weights, telemetry

    guarded = _classical_topk_weights(prices, spread_k)
    all_syms = set(weights) | set(guarded)
    normalized = {s: float(guarded.get(s, 0.0)) for s in all_syms}
    total = sum(normalized.values())
    if total > 0:
        normalized = {s: v / total for s, v in normalized.items()}

    _, after_metrics = is_degenerate(
        normalized, min_active=min_active, max_hhi=max_hhi, max_single=max_single,
    )
    telemetry["applied"] = True
    telemetry["after"] = after_metrics
    telemetry["spread_k"] = spread_k
    telemetry["selected"] = [
        s for s, w in sorted(normalized.items(), key=lambda kv: -kv[1])
        if w > DEFAULT_MIN_WEIGHT
    ]
    logger.warning(
        "degeneracy-guard: %s → spread across top-%d (%s)",
        telemetry["reason"], spread_k, telemetry["selected"][:5],
    )
    return normalized, telemetry


def resolve_guard_thresholds(
    constraints: Optional[Dict[str, Any]] = None,
    request_max_assets: Optional[int] = None,
) -> Dict[str, Any]:
    """Guard thresholds for a request: ``min_active``, ``max_hhi``,
    ``max_single`` and ``spread_k``.

    Reads ``concentration_limits`` (``max_single_position``,
    ``min_active_positions``) and the incoming ``max_assets``
    cardinality target so the guard's ``spread_k`` matches the user's
    intent.
    """
    max_single = DEFAULT_MAX_SINGLE
    min_active = DEFAULT_MIN_ACTIVE
    spread_k = DEFAULT_SPREAD_K
    max_hhi = DEFAULT_MAX_HHI

    cl = ((constraints or {}).get("concentration_limits") or {})
    if isinstance(cl, dict):
        _ms = cl.get("max_single_position")
        if isinstance(_ms, (int, float)) and 0 < _ms <= 1:
            max_single = float(_ms)
            # When the user explicitly allows a large single-asset
            # position, also relax the HHI ceiling so the guard doesn't
            # fire on portfolios that fit within their own stated
            # concentration budget. A single position at max_single
            # with the rest evenly split gives an HHI just above
            # max_single**2 - pad by 5% for numerical slack.
            max_hhi = max(max_hhi, max_single ** 2 + 0.05)
        _mn = cl.get("min_active_positions")
        if isinstance(_mn, int) and _mn > 0:
            min_active = _mn

    # If user asked for cardinality N, spread across ceil(N/2) as
    # the safety net so we never exceed their explicit cap.
    if isinstance(request_max_assets, int) and request_max_assets > 0:
        spread_k = min(spread_k, max(2, (request_max_assets + 1) // 2))
        # And never require more active positions than they allow.
        min_active = min(min_active, request_max_assets)

    # An equal split over min_active names must pass: at the defaults 1/3
    # exceeded 0.33, so a balanced 3-asset quantum selection was replaced.
    max_hhi = max(max_hhi, 1.0 / max(min_active, 1) + 1e-3)

    return {
        "min_active": min_active,
        "max_hhi": max_hhi,
        "max_single": max_single,
        "spread_k": spread_k,
    }


def guard_from_constraints(
    weights: Dict[str, float],
    prices: Optional[pd.DataFrame],
    constraints: Optional[Dict[str, Any]] = None,
    request_max_assets: Optional[int] = None,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Convenience wrapper: derive thresholds from request constraints.

    Safe to call unconditionally - with an empty ``constraints`` dict
    this is equivalent to :func:`apply_degeneracy_guard` with defaults.
    """
    return apply_degeneracy_guard(
        weights,
        prices=prices,
        **resolve_guard_thresholds(constraints, request_max_assets),
    )
