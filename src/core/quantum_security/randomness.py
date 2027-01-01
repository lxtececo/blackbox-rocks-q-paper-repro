"""How random measured bits are, and how many good ones hashing leaves.

The counts of a run do not keep the order of the shots, so the figures here need none: the share of ones of
each qubit, the correlation between qubits, and the spread over all words. The min-entropy is the most
common value estimate of NIST SP 800-90B (6.3.1). None of these tests can tell a quantum device from a
generator whose output is known in advance; the reference shows that on every run."""

from __future__ import annotations

import math
from typing import Any, Dict, Sequence

import numpy as np

from core.quantum_security import rates

#: Chance that the hashed bits can be told from perfect ones.
EPS_HASH = 2.0 ** -64
#: Widest word whose spread is tested as a whole.
_WORD = 8


def words(counts: Dict[str, int], qubits: int) -> np.ndarray:
    """One row for each shot, one column for each qubit."""
    rows = [np.tile(np.array([int(c) for c in reversed(word)], dtype=np.int8), (int(n), 1)) for word, n in counts.items()]
    out = np.concatenate(rows) if rows else np.zeros((0, qubits), dtype=np.int8)
    return out[:, :qubits]


def _min_entropy(ones: int, shots: int) -> float:
    """Lower bound with 99% confidence on the entropy of one bit."""
    p = max(ones, shots - ones) / shots
    upper = min(1.0, p + 2.576 * math.sqrt(p * (1.0 - p) / max(shots - 1, 1)))
    return max(0.0, -math.log2(upper))


def examine(bits: np.ndarray) -> Dict[str, Any]:
    from scipy.stats import chi2, norm  # noqa: PLC0415

    shots, qubits = bits.shape
    ones = bits.sum(axis=0).astype(int)
    entropy = [_min_entropy(int(n), shots) for n in ones]
    spread = ones / shots
    largest, chance = 0.0, 1.0
    if qubits > 1:
        centred = bits - spread
        scale = np.sqrt((centred ** 2).sum(axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            table = (centred.T @ centred) / np.outer(scale, scale)
        pairs = np.abs(np.nan_to_num(table[np.triu_indices(qubits, 1)]))
        largest = float(pairs.max())
        chance = float(min(1.0, len(pairs) * 2.0 * norm.sf(largest * math.sqrt(shots))))
    width = min(qubits, _WORD)
    seen = np.bincount(bits[:, :width] @ (1 << np.arange(width)), minlength=2 ** width)
    expected = shots / 2 ** width
    uniform = float(chi2.sf(((seen - expected) ** 2 / expected).sum(), 2 ** width - 1)) if expected >= 5 else None
    lowest = min(entropy)
    usable = shots * qubits * lowest - 2.0 * math.log2(1.0 / EPS_HASH)
    return {
        "bits": int(shots * qubits),
        "ones": [round(float(s), 5) for s in spread],
        "ones_interval": [rates.wilson(int(n), shots) for n in ones],
        "min_entropy": round(float(np.mean(entropy)), 5),
        "min_entropy_lowest": round(lowest, 5),
        "largest_bias": round(float(np.abs(spread - 0.5).max()), 5),
        "largest_correlation": round(largest, 5),
        "correlation_p": chance,
        "uniform_p": uniform,
        "bits_after_hashing": max(0, math.floor(usable)),
    }


def known_bits(shots: int, qubits: int, seed: int) -> np.ndarray:
    """Bits of a generator with a public seed: anyone can compute them in advance."""
    return np.random.default_rng(seed).integers(0, 2, size=(shots, qubits), dtype=np.int8)


def passes(result: Dict[str, Any], level: float = 0.01) -> bool:
    """No sign against randomness: neither in the spread of the words nor between two qubits."""
    checks: Sequence[Any] = (result["uniform_p"], result["correlation_p"])
    return all(p is None or p >= level for p in checks)
