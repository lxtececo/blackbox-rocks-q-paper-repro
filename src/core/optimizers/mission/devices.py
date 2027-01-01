"""Device reads of the mission QUBO: QAOA on a gate device, or a quantum annealer (F47).

A gate device takes few qubits, so the QUBO is cut into blocks of coupled pairs. Every block is one
circuit and all circuits travel in one job. Read r of the plan is read r of every block put together. The
couplings between blocks are not in any circuit: the classical repair, which every read passes anyway,
removes the conflicts they stand for."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.optimizers.fleet.qubo import FleetQubo
from core.optimizers.fleet.samplers import build_qaoa_circuit, gate_qubit_cap, ising_scale
from core.optimizers.mission.qubo import MissionQubo

logger = logging.getLogger(__name__)

#: Pairs of a block. The angles are trained on an exact state vector, which takes seconds up to here.
BLOCK_QUBITS = 16
TRAINING_STEPS = 80


def blocks(qubo: MissionQubo, width: int) -> List[List[int]]:
    """Variables in groups of at most ``width``; a group grows by the variable with most couplings to it."""
    if width < 1:
        raise ValueError("a block needs at least one qubit")
    neighbours: Dict[int, set] = {i: set() for i in range(len(qubo.variables))}
    for i, j in qubo.terms:
        if i != j:
            neighbours[i].add(j)
            neighbours[j].add(i)
    free = set(neighbours)
    out: List[List[int]] = []
    while free:
        block = [max(free, key=lambda i: (len(neighbours[i] & free), -i))]
        free.discard(block[0])
        while free and len(block) < width:
            joined = set(block)
            best = max(free, key=lambda i: (len(neighbours[i] & joined), len(neighbours[i] & free), -i))
            block.append(best)
            free.discard(best)
        out.append(sorted(block))
    return out


def cut_couplings(qubo: MissionQubo, groups: List[List[int]]) -> int:
    """Couplings of the QUBO that lie between two blocks."""
    home = {i: k for k, group in enumerate(groups) for i in group}
    return sum(1 for i, j in qubo.terms if i != j and home[i] != home[j])


def block_qubo(qubo: MissionQubo, group: List[int]) -> FleetQubo:
    """The part of the QUBO inside one block, in the array form the circuit builder takes."""
    column = {i: k for k, i in enumerate(group)}
    q, big = np.zeros(len(group)), np.zeros((len(group), len(group)))
    for (i, j), value in qubo.terms.items():
        if i in column and j in column:
            if i == j:
                q[column[i]] = value
            else:
                big[min(column[i], column[j]), max(column[i], column[j])] += value
    return FleetQubo(q=q, Q=big, const=0.0, clusters=[], vehicle_ids=[], index={})


def _energies(model: FleetQubo) -> np.ndarray:
    """Energy of every bitstring of a block; bit k of the position is variable k."""
    n = len(model.q)
    bits = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(float)
    return bits @ model.q + np.einsum("ri,ij,rj->r", bits, model.Q, bits, optimize=True)


def qaoa_probabilities(energies: np.ndarray, scale: float, angles: np.ndarray) -> np.ndarray:
    """Exact outcome probabilities of the circuit ``build_qaoa_circuit`` builds for these angles."""
    reps, n = len(angles) // 2, int(np.log2(len(energies)))
    state = np.full(len(energies), 1 / np.sqrt(len(energies)), dtype=complex)
    for gamma, beta in zip(angles[:reps], angles[reps:]):
        state = state * np.exp(-1j * gamma * energies / scale)
        for k in range(n):
            pairs = state.reshape(-1, 2, 2 ** k)
            zero, one = pairs[:, 0, :].copy(), pairs[:, 1, :].copy()
            pairs[:, 0, :] = np.cos(beta) * zero - 1j * np.sin(beta) * one
            pairs[:, 1, :] = np.cos(beta) * one - 1j * np.sin(beta) * zero
            state = pairs.reshape(-1)
    return np.abs(state) ** 2


def train(model: FleetQubo, reps: int, seed: int) -> Tuple[np.ndarray, float, int]:
    """Angles with the lowest mean energy found, that energy, and the number of evaluations; exact, without shot noise."""
    from scipy.optimize import minimize  # noqa: PLC0415

    energies, scale = _energies(model), ising_scale(model)
    start = np.random.default_rng(seed).uniform(0.0, np.pi, size=2 * reps)
    found = minimize(lambda a: float(qaoa_probabilities(energies, scale, a) @ energies), start,
                     method="COBYLA", options={"maxiter": TRAINING_STEPS})
    return np.asarray(found.x), float(found.fun), int(found.nfev)


def _reads_of(counts: Dict[str, int], width: int, rng: np.random.Generator) -> np.ndarray:
    """Counts as rows of bits in random order; column k is qubit k."""
    rows = [[int(b) for b in reversed(word)] for word, count in counts.items() for _ in range(count)]
    return rng.permutation(np.asarray(rows, dtype=np.int8).reshape(-1, width))


def device_blocks(qubo: MissionQubo, execution_mode: str, platform: Optional[str]) -> List[List[int]]:
    """The blocks of a run: as wide as the training allows and the device takes."""
    return blocks(qubo, min(BLOCK_QUBITS, gate_qubit_cap(execution_mode, platform)))


def qaoa_reads(qubo: MissionQubo, *, reads: int, reps: int, seed: int, platform: Optional[str],
               execution_mode: str, max_cost_usd: Optional[float] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Reads (rows) of every variable from QAOA circuits, and where they were measured."""
    from core.optimizers.quantum.shared.circuit_runner import (  # noqa: PLC0415
        check_hardware,
        run_measured_circuits,
    )

    n = len(qubo.variables)
    if n == 0:
        return np.zeros((int(reads), 0), dtype=np.int8), {}
    groups = device_blocks(qubo, execution_mode, platform)
    widest = max(len(group) for group in groups)
    # A closed device or a run above its limit stops here, not after the training.
    check_hardware(platform, execution_mode, circuits=len(groups), shots=int(reads), min_qubits=widest,
                   max_cost_usd=max_cost_usd)
    circuits, evaluations = [], 0
    for k, group in enumerate(groups):
        model = block_qubo(qubo, group)
        angles, _, needed = train(model, reps, seed + k)
        evaluations += needed
        circuits.append(build_qaoa_circuit(model, angles, reps))
    run = run_measured_circuits(
        circuits, shots=int(reads), platform=platform, execution_mode=execution_mode, seed=seed,
        job_label="mission qaoa", min_qubits=widest, max_cost_usd=max_cost_usd,
    )
    rng = np.random.default_rng([seed, 1])
    parts = [_reads_of(counts, len(group), rng) for counts, group in zip(run.counts, groups)]
    rows = min(len(part) for part in parts)  # a device may return a few shots less than asked for
    bits = np.zeros((rows, n), dtype=np.int8)
    for part, group in zip(parts, groups):
        bits[:, group] = part[:rows]
    return bits, {
        **run.provenance(),
        "blocks": [len(group) for group in groups],
        "cut_couplings": cut_couplings(qubo, groups),
        "reps": int(reps),
        "parameter_training": "simulator",
        "evaluations": evaluations,
    }


def annealer_reads(bqm: Any, variables: int, *, reads: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Reads (rows) from a D-Wave quantum annealer; every pair is one or more of its qubits."""
    from core.optimizers.quantum.shared.circuit_runner import (  # noqa: PLC0415
        HardwareUnavailableError,
        resolve_vendor_token,
    )

    token = resolve_vendor_token("dwave", "DWAVE_API_TOKEN")
    if not token:
        raise HardwareUnavailableError(
            "No D-Wave Leap API token available. Add one under IAM & Admin -> Quantum Credentials, "
            "or upgrade to Enterprise for the platform credit pool."
        )
    from dwave.system import DWaveSampler, EmbeddingComposite  # noqa: PLC0415

    try:
        device = DWaveSampler(token=token)
        sampleset = EmbeddingComposite(device).sample(bqm, num_reads=int(reads), label="quantumfpo-mission-allocation")
        column = {variable: k for k, variable in enumerate(sampleset.variables)}
        order = [column[i] for i in range(variables)]
        bits = np.repeat(np.asarray(sampleset.record.sample)[:, order].astype(np.int8),
                         np.asarray(sampleset.record.num_occurrences, dtype=int), axis=0)
        problem_id = (sampleset.info or {}).get("problem_id")
    except Exception as exc:  # noqa: BLE001 - account, embedding or service: named to the user
        raise HardwareUnavailableError(f"the D-Wave annealer could not run this problem: {exc}") from exc
    name = str(getattr(getattr(device, "solver", None), "name", None) or "D-Wave annealer")
    runs: List[Dict[str, Any]] = []
    if problem_id:
        runs.append({"vendor": "dwave", "vendor_label": "D-Wave Leap", "job_id": str(problem_id),
                     "stage": "mission reads", "backend": name,
                     "submitted_at": datetime.now(timezone.utc).isoformat()})
    return bits, {"backend_name": name, "platform": "dwave", "execution_mode": "real", "shots": int(len(bits)),
                  "vendor_runs": runs, "device_cost": None}


__all__ = ["BLOCK_QUBITS", "annealer_reads", "block_qubo", "blocks", "cut_couplings", "device_blocks",
           "qaoa_probabilities", "qaoa_reads", "train"]
