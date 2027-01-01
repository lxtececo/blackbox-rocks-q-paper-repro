"""What the error rate of a quantum link allows.

One number describes a link here: its error rate ``q``, the chance that a bit prepared and measured in
the same basis arrives flipped. A depolarizing channel has the same ``q`` in every basis, so the CHSH
value, the fidelity and the key fraction all follow from it.

Sources: key fraction ``1 - 2 h(q)`` and its limit of 11%: Shor and Preskill 2000. Finite key: Tomamichel
et al. 2012, eq. (2). Device-independent key: Acin et al. 2007, eq. (3). Certified randomness: Pironio et
al. 2010, eq. (6). Decoy-state rate: Ma et al. 2005. Limit without a repeater: Pirandola et al. 2017."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

CLASSICAL_CHSH = 2.0
QUANTUM_CHSH = 2.0 * math.sqrt(2.0)
#: Average fidelity of the best measure-and-prepare strategy for an unknown qubit.
CLASSICAL_TELEPORT = 2.0 / 3.0
#: A pair with a fidelity of one half or less can be made without entanglement.
CLASSICAL_FIDELITY = 0.5

#: Error correction discloses ten percent more than the Shannon limit.
LEAK_FACTOR = 1.1
EPS_SECRET = 1e-9
EPS_CORRECT = 1e-15


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def visibility(q: float) -> float:
    """Contrast of the correlations of a pair whose link has the error rate ``q``."""
    return 1.0 - 2.0 * q


def chsh_of(q: float) -> float:
    return QUANTUM_CHSH * visibility(q)


def fidelity_of(q: float) -> float:
    """Fidelity of the pair with a perfect one."""
    return 1.0 - 1.5 * q


def chained_error(q: float, links: int) -> float:
    """Error rate from end to end of ``links`` equal links joined by perfect swaps."""
    return (1.0 - visibility(q) ** links) / 2.0


def key_fraction(q_z: float, q_x: float) -> float:
    """Secret bits for each sifted bit of an endless key."""
    if max(q_z, q_x) >= 0.5:
        return 0.0
    return max(0.0, 1.0 - binary_entropy(q_z) - binary_entropy(q_x))


def device_independent_fraction(q: float, s: float) -> float:
    """Secret bits for each pair when the devices themselves are not trusted."""
    if s <= CLASSICAL_CHSH or q >= 0.5:
        return 0.0
    known = binary_entropy((1.0 + math.sqrt(max((min(s, QUANTUM_CHSH) / 2.0) ** 2 - 1.0, 0.0))) / 2.0)
    return max(0.0, 1.0 - binary_entropy(q) - known)


def certified_bits(s: float) -> float:
    """Random bits that a CHSH value guarantees for each outcome, whoever built the device."""
    if s <= CLASSICAL_CHSH:
        return 0.0
    return 1.0 - math.log2(1.0 + math.sqrt(max(2.0 - min(s, QUANTUM_CHSH) ** 2 / 4.0, 0.0)))


def finite_key(key_bits: int, check_bits: int, q: float) -> int:
    """Secret bits of one finite run: ``key_bits`` kept, ``check_bits`` disclosed, error rate ``q``."""
    n, k = key_bits, check_bits
    if n < 1 or k < 1:
        return 0
    mu = math.sqrt((n + k) / (n * k) * (k + 1) / k * math.log(4.0 / EPS_SECRET))
    if q + mu >= 0.5:
        return 0
    length = (n * (1.0 - binary_entropy(q + mu)) - LEAK_FACTOR * n * binary_entropy(q)
              - math.log2(2.0 / (EPS_SECRET ** 2 * EPS_CORRECT)))
    return max(0, math.floor(length))


def _limit(allowed, high: float) -> float:
    low = 0.0
    for _ in range(60):
        mid = (low + high) / 2.0
        low, high = (mid, high) if allowed(mid) else (low, mid)
    return low


#: Highest error rates at which a depolarizing link still serves a purpose.
LIMITS: Dict[str, float] = {
    "device_independent_key": _limit(lambda q: device_independent_fraction(q, chsh_of(q)) > 0, 0.5),
    "key": _limit(lambda q: key_fraction(q, q) > 0, 0.5),
    "bell": (1.0 - 1.0 / math.sqrt(2.0)) / 2.0,
    "entanglement": 1.0 / 3.0,
}


def wilson(errors: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """95% interval of a share."""
    if total < 1:
        return 0.0, 1.0
    p, d = errors / total, 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / d
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def link_rates(
    distances_km: Sequence[float], q: float, *, attenuation_db_km: float, detector_efficiency: float,
    dark_count: float, pulse_mean: float = 0.5,
) -> List[Dict[str, float]]:
    """Secret bits for each pulse of a decoy-state BB84 link over fibre, next to the limit without a repeater.

    ``q`` is the error rate of the optics at zero distance. The rates are those of an endless key."""
    rows = []
    for distance in distances_km:
        fibre = 10.0 ** (-attenuation_db_km * distance / 10.0)
        eta = fibre * detector_efficiency
        clicks = 1.0 - math.exp(-eta * pulse_mean)
        gain = dark_count + clicks
        error = (0.5 * dark_count + q * clicks) / gain
        single = (dark_count + eta) * pulse_mean * math.exp(-pulse_mean)
        single_error = (0.5 * dark_count + q * eta) / (dark_count + eta)
        rate = 0.5 * (single * (1.0 - binary_entropy(min(single_error, 0.5)))
                      - gain * LEAK_FACTOR * binary_entropy(min(error, 0.5)))
        rows.append({
            "distance_km": float(distance),
            "rate": max(0.0, rate),
            "error": error,
            "bound": -math.log2(1.0 - fibre) if fibre < 1.0 else math.inf,
        })
    return rows
