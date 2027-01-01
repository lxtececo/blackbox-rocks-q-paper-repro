"""Discretization of the risk-neutral terminal-price distribution onto an
n-qubit register.

The quantum estimator can only ever be as accurate as the grid it loads.
Keeping that grid in its own module lets the service report the two error
sources separately:

* **Discretization bias** - deterministic, caused by binning a continuous
  log-normal into ``2**n_qubits`` buckets. It does not shrink with more
  shots or deeper Grover powers, only with another grid. It is computed
  exactly here, so the product can state it rather than let it masquerade
  as estimator noise. More qubits need not lower it at every step: the bins
  move against the strike, so a wider register can be a little worse.
* **Estimation error** - statistical, from finite sampling. This is the
  part amplitude estimation actually accelerates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

import numpy as np
from scipy.stats import norm

#: Widest price register on the simulator: 64 bins. The state vector and the
#: circuit depth both grow with it.
MAX_QUBITS_SIMULATOR = 6
#: Real devices have no statevector to prepare, so the simulator ceiling does
#: not apply. This is a cost cap, not a size at which a device was shown to
#: work: on ibm_marrakesh (November 2026) the 5-qubit price register kept 58%
#: of its signal after state preparation on qubits screened in the session and
#: 18% as placed by the transpiler (paper, hardware round 2B).
MAX_QUBITS_REAL = 12

#: Grid half-width in standard deviations of the log-return. +/-5 sigma
#: leaves <6e-7 of the probability mass untruncated, which is an order of
#: magnitude below the binning error at any qubit count we support.
GRID_SIGMA_WIDTH = 5.0


@dataclass(frozen=True)
class PriceGrid:
    """A discretized terminal-price distribution and its exact expectation."""

    probabilities: np.ndarray
    terminal_prices: np.ndarray
    discounted_payoffs: np.ndarray
    n_qubits: int

    @property
    def n_bins(self) -> int:
        return int(2**self.n_qubits)

    @property
    def exact_discretized_price(self) -> float:
        """Expectation over the grid - the ceiling on quantum accuracy."""
        return float(np.dot(self.probabilities, self.discounted_payoffs))

    @property
    def payoff_ceiling(self) -> float:
        """Normalisation constant mapping payoffs into [0, 1] for encoding."""
        peak = float(self.discounted_payoffs.max())
        return peak if peak > 0 else 1.0

    @property
    def normalized_payoffs(self) -> np.ndarray:
        return self.discounted_payoffs / self.payoff_ceiling


def build_price_grid(
    S0: float, K: float, r: float, sigma: float, T: float, option_type: str, n_qubits: int
) -> PriceGrid:
    """Bin the log-normal terminal price into ``2**n_qubits`` buckets."""
    mu = (r - 0.5 * sigma**2) * T
    sd = sigma * math.sqrt(T)
    n_bins = 2**n_qubits

    edges = np.linspace(mu - GRID_SIGMA_WIDTH * sd, mu + GRID_SIGMA_WIDTH * sd, n_bins + 1)
    # ``edges`` live in log-return space (mu + sd*z). They must be
    # standardized before norm.cdf, otherwise every bucket probability is
    # evaluated against the wrong distribution.
    z_edges = (edges - mu) / sd
    probabilities = np.diff(norm.cdf(z_edges))
    probabilities = probabilities / probabilities.sum()

    terminal_prices = S0 * np.exp((edges[:-1] + edges[1:]) / 2.0)
    if option_type == "put":
        raw_payoff = np.maximum(K - terminal_prices, 0.0)
    else:
        raw_payoff = np.maximum(terminal_prices - K, 0.0)

    return PriceGrid(
        probabilities=probabilities,
        terminal_prices=terminal_prices,
        discounted_payoffs=math.exp(-r * T) * raw_payoff,
        n_qubits=n_qubits,
    )


def grid_biases(option: Dict[str, Any], reference_price: float, widths: Iterable[int]) -> Dict[int, float]:
    """The exact bias of every grid on offer, by its number of qubits."""
    return {n: round(build_price_grid(**option, n_qubits=n).exact_discretized_price - reference_price, 6) for n in widths}


def grid_advice(grid_info: Dict[str, Any], std_error: Optional[float]) -> Optional[str]:
    """What to do when the grid, not the estimator, limits the answer; ``None`` when it does not."""
    bias = float(grid_info.get("discretization_bias") or 0.0)
    if not std_error or abs(bias) <= std_error:
        return None
    text = (
        f"The bias of the price grid ({bias:+.4f}) is larger than the statistical error ({std_error:.4f}). More shots or "
        "deeper amplification do not bring the estimate closer to the exact price, only another grid does."
    )
    offered = {int(n): float(b) for n, b in (grid_info.get("bias_by_qubits") or {}).items()}
    if not offered:
        return text
    better = {n: b for n, b in offered.items() if abs(b) < abs(bias)}
    if not better:
        return f"{text} None of the grids on offer ({min(offered)} to {max(offered)} qubits) has a smaller bias."
    fine = min((n for n, b in better.items() if abs(b) <= std_error), default=min(better, key=lambda n: abs(better[n])))
    return f"{text} With {fine} qubits the bias is {better[fine]:+.4f}."


def describe_grid(grid: PriceGrid, reference_price: float, biases: Optional[Dict[int, float]] = None) -> Dict[str, Any]:
    """Quantify how much accuracy the chosen qubit count costs."""
    bias = grid.exact_discretized_price - reference_price
    return {
        **({"bias_by_qubits": {str(n): b for n, b in biases.items()}} if biases else {}),
        "n_qubits": grid.n_qubits,
        "n_bins": grid.n_bins,
        "grid_sigma_width": GRID_SIGMA_WIDTH,
        "exact_discretized_price": round(grid.exact_discretized_price, 6),
        "discretization_bias": round(bias, 6),
        "discretization_bias_pct": round(
            (bias / reference_price * 100.0) if reference_price else 0.0, 4
        ),
        "note": (
            "Discretization bias is fixed by the qubit count. No number of "
            "shots or Grover iterations can reduce it; only another grid can. "
            "It falls with more qubits overall, but not at every step."
        ),
    }
