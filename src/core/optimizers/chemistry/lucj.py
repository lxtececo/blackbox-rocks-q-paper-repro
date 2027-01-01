"""LUCJ: sample-based quantum diagonalization driven by one cluster-Jastrow circuit.

The local unitary cluster Jastrow (LUCJ) circuit family of Motta et al.
(Chem. Sci. 14, 11213, 2023), used as a sampler for sample-based
diagonalization as in Robledo-Moreno et al. (Sci. Adv. 11, eadu9991, 2025):

1. Coupled cluster with singles and doubles (CCSD, PySCF) on the molecular
   Hamiltonian gives the t1 and t2 amplitudes. This step is classical.
2. A double factorization of t2 gives pairs of an orbital rotation and a
   diagonal Coulomb (Jastrow) matrix. The first ``n_reps`` pairs are kept,
   and each Jastrow matrix keeps only the entries a heavy-hex device couples
   without routing: same-spin neighbours on a line, and opposite-spin pairs
   on every fourth orbital.
3. One circuit: the Hartree-Fock state, the cluster-Jastrow operator, the
   orbital rotation of t1, a measurement of every qubit. No angle is trained.
4. The samples go through the subspace diagonalization of the SqDRIFT path,
   unchanged.

Truncating the factorization and the Jastrow matrices means that the circuit
does not prepare the CCSD state. Its job is that of every sampler here: to
propose electron configurations. The energy comes from step 4.

The truncated circuit is not fixed by the amplitudes alone. A term of the
factorization can list its rotated orbitals in two orders, and inside a group
of equal weight in any basis. All of them give the same operator before the
Jastrow matrix is cut down to the device's pairs, and different ones after.
:func:`fix_term` makes the choice by a rule, so that one molecule gives one
circuit on every machine.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.optimizers.chemistry.problem import ANCHOR_SHARE, MolecularProblem, anchored_basis, one_thread
from core.optimizers.chemistry.sqdrift import SqdriftExecutionError, diagonalize, summarize_samples

logger = logging.getLogger(__name__)

DEFAULT_REPS = 1
#: Opposite-spin Jastrow terms sit where a heavy-hex lattice bridges two lines.
ALPHA_BETA_SPACING = 4
#: Truncation tolerance of the double factorization (the library's default).
FACTORIZATION_TOL = 1e-8
#: Rotated orbitals whose weights differ by less than this share of the largest form one group.
GROUP_TOL = 1e-8
#: An overlap with t1 below this share of the term's size does not decide an order (t1 is then zero by symmetry).
ORDER_TOL = 1e-9
ALGORITHM = "LUCJ (one cluster-Jastrow circuit + sample-based quantum diagonalization)"


class LucjExecutionError(SqdriftExecutionError):
    """The LUCJ circuit could not be built, sampled or diagonalized. Fatal, as for SqDRIFT."""


def ccsd_amplitudes(problem: MolecularProblem) -> Dict[str, Any]:
    """t1, t2 and the CCSD energy of the problem's Hamiltonian, in the problem's orbitals."""
    from pyscf import ao2mo, cc, gto, scf  # noqa: PLC0415

    norb = problem.norb
    n_alpha, n_beta = problem.nelec
    if n_alpha != n_beta:
        raise LucjExecutionError("the LUCJ circuit here needs a closed-shell molecule")
    if not 0 < n_alpha < norb:
        raise LucjExecutionError("the LUCJ circuit needs occupied and empty orbitals")

    # The integrals are already in the Hartree-Fock orbitals, so the mean field is the identity.
    mol = gto.M(verbose=0)
    mol.nelectron = n_alpha + n_beta
    mol.incore_anyway = True
    mf = scf.RHF(mol)
    mf.get_hcore = lambda *_: problem.h1e
    mf.get_ovlp = lambda *_: np.eye(norb)
    mf._eri = ao2mo.restore(8, problem.h2e, norb)
    mf.mo_coeff = np.eye(norb)
    mf.mo_occ = np.array([2.0] * n_alpha + [0.0] * (norb - n_alpha))
    mf.mo_energy = np.diag(mf.get_fock(dm=mf.make_rdm1())).copy()

    solver = cc.CCSD(mf)
    solver.conv_tol = 1e-8
    solver.max_cycle = 200
    solver.kernel()
    return {
        "t1": np.asarray(solver.t1),
        "t2": np.asarray(solver.t2),
        "converged": bool(solver.converged),
        "energy": float(problem.hf_energy + solver.e_corr),
    }


def interaction_pairs(norb: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """The Jastrow terms that are kept: (same-spin pairs, opposite-spin pairs)."""
    return (
        [(p, p + 1) for p in range(norb - 1)],
        [(p, p) for p in range(0, norb, ALPHA_BETA_SPACING)],
    )


def fix_term(jastrow: np.ndarray, rotation: np.ndarray, t1: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool]:
    """One term of the factorization of t2 with its free choices fixed.

    A term is a Jastrow matrix ``Z = c w w^T`` and a rotation ``U`` whose
    columns are the rotated orbitals; ``w`` holds their weights, which come
    in pairs ``+s, -s``. Any order of the columns is the same operator, and
    so is any basis inside a group of equal weight. Returns ``(Z, U,
    ordered)`` for that operator, chosen as follows.

    1. The order: by rising weight. ``Z`` gives the weights up to one common
       sign, so two orders are left, each the reverse of the other. With
       ``G = U diag(w) U^+``, the sign is the one for which the
       single-excitation amplitudes overlap with ``G`` positively
       (``sum_ia t1[i, a] Re G[a, i] > 0``). This number does not depend on
       the signs of the molecular orbitals. Where it is zero, as for a term
       that t1 cannot see by symmetry, ``ordered`` is False and the sign is
       taken from the first clear entry of ``G`` instead.
    2. The basis: each group of equal weight gets the basis its molecular
       orbitals select in their own order (:func:`anchored_basis`). This
       also fixes every phase.
    """
    z = np.array(np.real(jastrow), dtype=float)
    u = np.array(rotation, dtype=complex)
    nocc = t1.shape[0]
    pivot = int(np.argmax(np.abs(np.diag(z))))
    if z[pivot, pivot] == 0.0:
        return z, u, False
    weights = z[pivot] / np.sqrt(abs(z[pivot, pivot]))

    generator = (u * weights) @ u.conj().T
    block = np.real(generator[nocc:, :nocc]).T                # [occupied, empty], as t1
    overlap = float(np.sum(t1 * block))
    ordered = bool(abs(overlap) > ORDER_TOL * np.linalg.norm(generator))
    if not ordered:
        entries = block.ravel()
        overlap = float(entries[np.argmax(np.abs(entries) >= ANCHOR_SHARE * np.abs(entries).max())])
    if overlap < 0.0:
        weights = -weights

    order = np.argsort(weights, kind="stable")
    z, u, weights = z[np.ix_(order, order)], u[:, order], weights[order]
    largest = np.abs(weights).max()
    start, count = 0, len(weights)
    while start < count:
        stop = start + 1
        while stop < count and weights[stop] - weights[stop - 1] <= GROUP_TOL * largest:
            stop += 1
        group = u[:, start:stop]
        u[:, start:stop] = group @ anchored_basis(group.conj().T)
        start = stop
    return z, u, ordered


def _pair_mask(norb: int, pairs: List[Tuple[int, int]]) -> np.ndarray:
    mask = np.zeros((norb, norb))
    for p, q in pairs:
        mask[p, q] = mask[q, p] = 1.0
    return mask


def gate_from_amplitudes(
    t1: np.ndarray,
    t2: np.ndarray,
    *,
    n_reps: Optional[int] = DEFAULT_REPS,
    pairs: Optional[Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]] = None,
):
    """The spin-balanced cluster-Jastrow gate of t1 and t2.

    ``n_reps`` terms of the factorization are kept (None: all of them) and
    every Jastrow matrix is cut down to ``pairs`` (None: nothing is cut).
    As the library's ``UCJ.from_t_amplitudes``, with :func:`fix_term` applied
    to every term before the cut.
    """
    from qiskit_fermions.circuit.library import UCJ, OrbitalRotation  # noqa: PLC0415
    from qiskit_fermions.linalg import double_factorized_t2  # noqa: PLC0415

    norb = t1.shape[0] + t1.shape[1]
    terms = double_factorized_t2(np.asarray(t2, dtype=complex), FACTORIZATION_TOL, max_terms=n_reps)
    fixed = [fix_term(np.asarray(z), np.asarray(u), t1)[:2] for z, u in terms]
    # Fewer terms than repetitions: fill up with layers that do nothing, as the library does.
    while n_reps is not None and len(fixed) < n_reps:
        fixed.append((np.zeros((norb, norb)), np.eye(norb, dtype=complex)))
    jastrow = np.stack([z for z, _ in fixed])
    layers = np.stack([jastrow, jastrow], axis=1)              # same-spin and opposite-spin blocks
    if pairs is not None:
        layers[:, 0] *= _pair_mask(norb, pairs[0])
        layers[:, 1] *= _pair_mask(norb, pairs[1])
    return UCJ(
        "balanced",
        layers,
        np.stack([u for _, u in fixed]),
        final_orbital_rotation=OrbitalRotation.from_t1_amplitudes(t1).rotation_unitary,
    )


@one_thread
def build_lucj_gate(problem: MolecularProblem, *, n_reps: int = DEFAULT_REPS):
    """Return ``(gate, info)``: the cluster-Jastrow operator and what it was built from."""
    amplitudes = ccsd_amplitudes(problem)
    same_spin, opposite_spin = interaction_pairs(problem.norb)
    gate = gate_from_amplitudes(
        amplitudes["t1"], amplitudes["t2"], n_reps=n_reps, pairs=(same_spin, opposite_spin),
    )
    info = {
        "n_reps": int(n_reps),
        "same_spin_pairs": len(same_spin),
        "opposite_spin_pairs": len(opposite_spin),
        "ccsd_converged": amplitudes["converged"],
        "ccsd_energy": round(amplitudes["energy"], 8),
    }
    return gate, info


def build_lucj_circuit(problem: MolecularProblem, *, n_reps: int = DEFAULT_REPS):
    """Return ``(circuit, info)``. The circuit carries its own measurements."""
    from qiskit_fermions.circuit import FermionicCircuit  # noqa: PLC0415
    from qiskit_fermions.circuit.library import InitializeModes  # noqa: PLC0415
    from qiskit_fermions.transpiler.presets import generate_preset_jw_pass_manager  # noqa: PLC0415

    gate, info = build_lucj_gate(problem, n_reps=n_reps)
    fermionic = FermionicCircuit(2 * problem.norb)
    fermionic.append(InitializeModes.from_hartree_fock(problem.norb, problem.nelec), fermionic.modes)
    fermionic.append(gate, fermionic.modes)
    # The synthesis has no rule for the composite gate: lower it to rotations and Jastrow terms first.
    circuit = generate_preset_jw_pass_manager().run(fermionic.decompose())
    circuit.measure_all()
    info.update({
        "n_circuits": 1,
        "n_qubits": circuit.num_qubits,
        "depth": circuit.depth(),
        "two_qubit_gates": sum(1 for inst in circuit.data if inst.operation.num_qubits == 2),
    })
    return circuit, info


def exact_weights(problem: MolecularProblem, gate) -> np.ndarray:
    """Exact outcome probabilities of the circuit, indexed [spin-up string, spin-down string].

    Computed over the determinants of the right electron number, in PySCF's
    order of occupation strings, so it does not need 2^n amplitudes.
    """
    from pyscf.fci import cistring  # noqa: PLC0415
    from qiskit_fermions.linalg import apply_unitary  # noqa: PLC0415

    norb = problem.norb
    n_alpha, n_beta = problem.nelec
    state = np.zeros(problem.fci_dimension, dtype=complex)
    state[0] = 1.0                                   # the Hartree-Fock determinant comes first
    state = apply_unitary(state, gate, norb, (n_alpha, n_beta), copy=False)
    return (np.abs(state) ** 2).reshape(cistring.num_strings(norb, n_alpha), cistring.num_strings(norb, n_beta))


def outcome(alpha: int, beta: int, norb: int) -> str:
    """The bitstring a sampler writes for a pair of occupation strings.

    Qubit q is character ``-1-q``: spin-up orbital i is qubit i, spin-down
    orbital i is qubit ``norb + i``.
    """
    return format((int(beta) << norb) | int(alpha), f"0{2 * norb}b")


def exact_probabilities(problem: MolecularProblem, gate) -> Dict[str, float]:
    """``exact_weights`` by bitstring, for molecules small enough to list every determinant."""
    from pyscf.fci import cistring  # noqa: PLC0415

    norb = problem.norb
    weights = exact_weights(problem, gate)
    alpha = cistring.make_strings(range(norb), problem.nelec[0])
    beta = cistring.make_strings(range(norb), problem.nelec[1])
    return {
        outcome(a, b, norb): float(weights[i, j])
        for i, a in enumerate(alpha)
        for j, b in enumerate(beta)
        if weights[i, j] > 0.0
    }


def run_lucj(
    problem: MolecularProblem,
    *,
    shots: int,
    n_reps: int = DEFAULT_REPS,
    seed: int = 42,
    platform: Optional[str] = None,
    execution_mode: str = "simulator",
    max_cost_usd: Optional[float] = None,
) -> Dict[str, Any]:
    """Build, sample and diagonalize. Raises :class:`LucjExecutionError`."""
    from core.optimizers.quantum.shared.circuit_runner import (  # noqa: PLC0415
        HardwareUnavailableError,
        run_measured_circuits,
    )

    timings: Dict[str, float] = {}
    try:
        started = time.monotonic()
        circuit, circuit_info = build_lucj_circuit(problem, n_reps=n_reps)
        timings["build_seconds"] = round(time.monotonic() - started, 3)

        started = time.monotonic()
        run = run_measured_circuits(
            [circuit],
            shots=shots,
            platform=platform,
            execution_mode=execution_mode,
            seed=seed,
            job_label="lucj circuit",
            min_qubits=problem.n_qubits,
            simulator="aer",
            max_cost_usd=max_cost_usd,
        )
        timings["sampling_seconds"] = round(time.monotonic() - started, 3)
    except HardwareUnavailableError as exc:
        raise LucjExecutionError(str(exc)) from exc
    except SqdriftExecutionError:
        raise
    except Exception as exc:  # noqa: BLE001 - vendor/library failure modes vary
        logger.warning("[lucj] circuit stage failed: %s", exc, exc_info=True)
        raise LucjExecutionError(f"the LUCJ circuit could not be executed: {exc}") from exc

    counts = dict(run.counts[0])
    sampling = summarize_samples(counts, problem)
    if sampling["total_shots"] == 0:
        raise LucjExecutionError("the sampler returned no shots")

    try:
        started = time.monotonic()
        sqd = diagonalize(problem, counts, seed=seed)
        timings["diagonalization_seconds"] = round(time.monotonic() - started, 3)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[lucj] diagonalization failed: %s", exc, exc_info=True)
        raise LucjExecutionError(f"subspace diagonalization failed: {exc}") from exc

    return {
        "algorithm": ALGORITHM,
        "circuits": circuit_info,
        "shots_per_circuit": shots,
        "sampling": sampling,
        "sqd": sqd,
        "timings": timings,
        **run.provenance(),
    }
