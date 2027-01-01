"""Electronic-structure problem setup and the classical reference energies.

PySCF does the textbook part: a Hartree-Fock (mean-field) calculation gives
the molecular orbitals, the one- and two-electron integrals in that basis,
and the HF energy. Full configuration interaction (FCI) then diagonalises the
Hamiltonian exactly in the same basis, which is affordable only because the
presets are small. FCI is the ground truth every run is scored against.
"""

from __future__ import annotations

import functools
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.optimizers.chemistry.molecules import BASIS, MOLECULES, geometry_for, resolve_bond_length

HARTREE_TO_KCAL = 627.509474
HARTREE_TO_EV = 27.211386
#: 1 kcal/mol, the conventional "chemical accuracy" threshold.
CHEMICAL_ACCURACY_HA = 1.0 / HARTREE_TO_KCAL
#: Orbital energies closer than this (Hartree) count as one level.
LEVEL_TOL_HA = 1e-7
#: A unit vector anchors a basis vector if its share reaches this fraction of the largest share.
ANCHOR_SHARE = 0.1
#: Orbital gradient at which the mean field counts as converged when the gauge is fixed.
FIXED_GRADIENT_TOL = 1e-8
#: Lift in Hartree, per unit of S(S+1), that the exact solver gives every state that is not a singlet.
SPIN_LIFT_HA = 0.5
#: Largest <S^2> the exact reference may carry; with the lift it bounds the energy error by 5e-9 Hartree.
SINGLET_TOL = 1e-8


def one_thread(function):
    """Run ``function`` on one numeric thread: with more, a rerun in another process can return another energy."""
    @functools.wraps(function)
    def limited(*args, **kwargs):
        import pyscf.lib  # noqa: F401, PLC0415  (loads its OpenMP runtime, so that the limit reaches it)
        from threadpoolctl import threadpool_limits  # noqa: PLC0415

        with threadpool_limits(limits=1):
            return function(*args, **kwargs)

    return limited


@dataclass
class MolecularProblem:
    molecule_id: str
    bond_length: Optional[float]
    geometry: str
    norb: int
    nelec: Tuple[int, int]
    h1e: np.ndarray
    h2e: np.ndarray
    ecore: float
    hf_energy: float
    fci_energy: float
    fci_occupancies: Tuple[List[float], List[float]]
    setup_seconds: float

    @property
    def n_qubits(self) -> int:
        return 2 * self.norb

    @property
    def fci_dimension(self) -> int:
        return math.comb(self.norb, self.nelec[0]) * math.comb(self.norb, self.nelec[1])

    @property
    def correlation_energy(self) -> float:
        return self.fci_energy - self.hf_energy

    def describe(self) -> Dict[str, Any]:
        spec = MOLECULES[self.molecule_id]
        return {
            "id": self.molecule_id,
            "label": spec["label"],
            "formula": spec["formula"],
            "bond_length": self.bond_length,
            "geometry": self.geometry,
            "basis": BASIS,
            "n_orbitals": self.norb,
            "n_electrons": list(self.nelec),
            "n_qubits": self.n_qubits,
        }

    def reference(self) -> Dict[str, Any]:
        return {
            "hf_energy": round(self.hf_energy, 8),
            "fci_energy": round(self.fci_energy, 8),
            "correlation_energy": round(self.correlation_energy, 8),
            "nuclear_repulsion": round(self.ecore, 8),
            "fci_dimension": self.fci_dimension,
            "chemical_accuracy_ha": round(CHEMICAL_ACCURACY_HA, 6),
            "fci_occupancies": {
                "alpha": [round(x, 5) for x in self.fci_occupancies[0]],
                "beta": [round(x, 5) for x in self.fci_occupancies[1]],
            },
        }


def anchored_basis(shares: np.ndarray) -> np.ndarray:
    """A basis of a subspace that depends on the subspace only, not on the basis it came in.

    ``shares`` has one row per vector of the incoming orthonormal basis and
    one column per unit vector of the surrounding space: column ``k`` holds
    the projection of unit vector ``k`` on the subspace, in the incoming
    basis. The unit vectors choose the new basis in their own order. The
    first one with a clear share in the subspace gives the first vector (its
    normalized projection), the first one with a clear share in what is left
    gives the second, and so on. "Clear" means at least ``ANCHOR_SHARE`` of
    the largest share at that step, so that rounding does not choose.

    Returns the square matrix whose columns are the new vectors in the
    incoming basis. Every new vector has a real, positive component along
    its own anchor, which also fixes its sign or phase.
    """
    shares = np.asarray(shares)
    size = shares.shape[0]
    chosen: List[np.ndarray] = []
    rest = shares.astype(complex if np.iscomplexobj(shares) else float)
    for _ in range(size):
        norms = np.linalg.norm(rest, axis=0)
        anchor = int(np.argmax(norms >= ANCHOR_SHARE * norms.max()))
        vector = rest[:, anchor] / norms[anchor]
        chosen.append(vector)
        rest = rest - np.outer(vector, vector.conj() @ rest)
    return np.column_stack(chosen)


def fix_orbital_gauge(mo_coeff: np.ndarray, mo_energy: np.ndarray, overlap: np.ndarray) -> np.ndarray:
    """Fix what a Hartree-Fock solver leaves open in its orbitals.

    The solver fixes neither the sign of an orbital nor, inside a level of
    equal energy (the two pi orbitals of a linear molecule), the basis.
    Rounding decides both, so they differ between machines and even between
    two runs. The energies do not depend on the choice; the integrals, and
    with them every circuit and every sampled configuration, do.

    Here every level gets the basis that the atomic orbitals select in their
    own order (:func:`anchored_basis`). The pi orbitals of a molecule on the
    z axis come out along x and y. The span of every level is unchanged.
    """
    coeff = np.asarray(mo_coeff, dtype=float)
    energy = np.asarray(mo_energy, dtype=float)
    fixed = np.empty_like(coeff)
    start, count = 0, coeff.shape[1]
    while start < count:
        stop = start + 1
        while stop < count and abs(energy[stop] - energy[stop - 1]) < LEVEL_TOL_HA:
            stop += 1
        level = coeff[:, start:stop]
        fixed[:, start:stop] = level @ anchored_basis(level.T @ overlap)
        start = stop
    return fixed


def exact_ground_state(
    h1e: np.ndarray, h2e: np.ndarray, norb: int, nelec: Tuple[int, int], ecore: float,
) -> Tuple[float, Tuple[List[float], List[float]]]:
    """The lowest state of the full space: its energy and its orbital occupancies.

    The ground state of every preset is a singlet. At a stretched bond states
    of higher spin come close to it: in nitrogen at 2.5 angstrom the triplet
    lies 1.4 mHa above. Left to itself the solver starts from the single
    determinant of lowest energy, and which one that is depends on how the
    orbitals of equal energy lie. Some of these determinants hold no part of
    the singlet; the solver then returns the triplet as converged, or does
    not converge.

    So the solver starts from the Hartree-Fock determinant, which is a
    singlet, and every state of higher spin is lifted while it iterates. A
    result that is not converged or not a singlet is refused.
    """
    from pyscf import fci  # noqa: PLC0415

    solver = fci.addons.fix_spin_(fci.direct_spin1.FCI(), shift=SPIN_LIFT_HA, ss=0)
    solver.max_cycle = 200
    solver.conv_tol = 1e-12
    start = np.zeros((math.comb(norb, nelec[0]), math.comb(norb, nelec[1])))
    start[0, 0] = 1.0                                         # the Hartree-Fock determinant
    energy, vector = solver.kernel(h1e, h2e, norb, nelec, ci0=start, ecore=ecore)
    spin = float(fci.spin_op.spin_square(vector, norb, nelec)[0])
    if not np.all(solver.converged) or abs(spin) > SINGLET_TOL:
        raise RuntimeError(
            f"the exact reference is not usable: converged={bool(np.all(solver.converged))}, <S^2>={spin:.3g}"
        )
    dm_a, dm_b = solver.make_rdm1s(vector, norb, nelec)
    return float(energy), ([float(x) for x in np.diag(dm_a)], [float(x) for x in np.diag(dm_b)])


@one_thread
def build_problem(
    molecule_id: str, bond_length: Optional[float] = None, *, fix_gauge: bool = False,
) -> MolecularProblem:
    """Run HF + FCI for one preset and return the integrals and references.

    With ``fix_gauge`` the integrals are the same on every machine, which the
    product asks for. Three things are done for it. The mean field is solved
    in the point group of the molecule: at a stretched bond the unconstrained
    solution carries symmetry-breaking rounding noise near 1e-8, which is
    enough to add or drop terms of the Hamiltonian from one run to the next.
    It is converged in the orbitals and not only in the energy. And the
    orbitals go through :func:`fix_orbital_gauge`.

    The default leaves the orbitals as the unconstrained solver returned
    them, which is what every experiment recorded before version 0.9.1 was
    run with.
    """
    from pyscf import ao2mo, gto, scf  # noqa: PLC0415

    if molecule_id not in MOLECULES:
        raise ValueError(f"unknown molecule '{molecule_id}'")
    started = time.monotonic()
    length = resolve_bond_length(molecule_id, bond_length)
    geometry = geometry_for(molecule_id, length)

    mol = gto.M(atom=geometry, basis=BASIS, symmetry=bool(fix_gauge), verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    if fix_gauge:
        mf.conv_tol_grad = FIXED_GRADIENT_TOL
    mf.kernel()
    if not mf.converged:
        # Stretched bonds can trip plain SCF; second-order SCF is more robust.
        mf = scf.RHF(mol).newton()
        mf.conv_tol = 1e-10
        if fix_gauge:
            mf.conv_tol_grad = FIXED_GRADIENT_TOL
        mf.kernel()

    mo = mf.mo_coeff
    if fix_gauge:
        mo = fix_orbital_gauge(mo, mf.mo_energy, mf.get_ovlp())
    norb = mo.shape[1]
    h1e = mo.T @ mf.get_hcore() @ mo
    h2e = ao2mo.restore(1, ao2mo.full(mol, mo), norb)
    n_alpha, n_beta = mol.nelec
    fci_energy, occupancies = exact_ground_state(h1e, h2e, norb, (n_alpha, n_beta), mol.energy_nuc())

    return MolecularProblem(
        molecule_id=molecule_id,
        bond_length=length,
        geometry=geometry,
        norb=int(norb),
        nelec=(int(n_alpha), int(n_beta)),
        h1e=np.asarray(h1e),
        h2e=np.asarray(h2e),
        ecore=float(mol.energy_nuc()),
        hf_energy=float(mf.e_tot),
        fci_energy=fci_energy,
        fci_occupancies=occupancies,
        setup_seconds=time.monotonic() - started,
    )


def score_energy(energy: float, problem: MolecularProblem) -> Dict[str, Any]:
    """Error vs exact, in the units chemists quote, plus correlation recovered."""
    error = energy - problem.fci_energy
    correlation = problem.correlation_energy
    recovered = None
    if abs(correlation) > 1e-9:
        recovered = 100.0 * (problem.hf_energy - energy) / (problem.hf_energy - problem.fci_energy)
    return {
        "energy": round(energy, 8),
        "error_vs_fci": round(error, 8),
        "error_mha": round(error * 1000.0, 4),
        "error_kcal_mol": round(error * HARTREE_TO_KCAL, 4),
        "within_chemical_accuracy": abs(error) <= CHEMICAL_ACCURACY_HA,
        "correlation_recovered_pct": round(recovered, 2) if recovered is not None else None,
    }
