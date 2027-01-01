"""E35 - Do the nitrogen results depend on how its two pairs of pi orbitals are turned?

Why. Restricted Hartree-Fock fixes the two pi orbitals of a linear molecule only up to a turn
about the bond axis: any two orthonormal combinations of the x and the y orbital solve it.
N2 in STO-3G has two such pairs, an occupied one and an empty one. The energies do not depend
on the choice. The integrals do, and with them the determinant a bitstring stands for, the
circuits SqDRIFT builds and every subspace energy. Turning both pairs by one angle is a turn
of the coordinate frame and changes no integral, so one number is left: the angle between
the two pairs, delta. A change of its sign or a step of 90 degrees only relabels orbitals, so
delta runs from 0 to 45 degrees.

E4, E7, E9, E12 and hardware rounds 1 and 2 (E8, E14) took the orbitals as the solver returned
them (build_problem without arguments). With one thread per process that is one orientation,
set by rounding; this script measures it. From version 0.9.1 the product fixes the orientation
(build_problem(fix_gauge=True)): the mean field is solved in the point group of the molecule
and each pair lies along x and y, delta = 0.

Question. Do the statements of the molecular-energy section of the paper hold at other
orientations, and how far do its numbers move?

Design. E12 again with nothing changed but the orbitals: its settings, seeds, shots, cutoffs
of the selected CI and its functions (e12.sqdrift_row, e12.sci_row, e12.score_controls,
e12.summarise), at delta = 0, 22.5 and 45 degrees. delta = 0 is the product's problem; the
other two are that problem with its empty pair turned. The stored result of E12 is the fourth
orientation and is read, not run again.

Read-outs, fixed before the run, per orientation over the five settings of E12:
  1. coverage and error of the pipeline, mean and 95% interval over five seeds, and the runs
     within chemical accuracy (1.6 mHa);
  2. the ratio of the mean error of random strings to that of the pipeline, per setting
     (E12: 14 to 80);
  3. the runs in which the pipeline is less accurate than selected CI at its dimension, and
     the mean of that ratio per setting (E12: 25 of 25 runs, 6 to 41);
  4. the runs in which every sampled string, diagonalised directly, is more accurate than the
     pipeline (E12: 25 of 25).
Five seeds per setting, as in E12: the numbers are described, no test is made.

Seen before this plan was written (a pilot, not part of the result): the product's own run at
1.8 A, default effort, gave 4.1 and 5.8 mHa at two seeds in the solver's orbitals and 9.1 and
15.0 mHa at delta = 0. The direction of the effect at that bond was therefore known.

Checks (assertions). A turned problem keeps the Hartree-Fock and the FCI energy, and the
product space of all strings reproduces FCI in it (e12.check_solver). Turning both pairs by
one angle changes no integral. The solver's problem has the integrals, up to the signs of
orbitals, of the product's problem turned by the measured delta. The read-outs of the stored
E12 result are the numbers the paper states.

Usage: e35_orbital_orientation.py [--check]   (--check: the assertions only, no pool)
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "AER_MAX_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from common import RESULTS, pool_workers, save  # noqa: E402
from pyscf import fci, gto, scf  # noqa: E402

import e12_sqd_selected_ci as e12  # noqa: E402
import e20_portfolio_corrected as e20  # noqa: E402  (the guard on committed code)
from core.optimizers.chemistry.molecules import BASIS, geometry_for, resolve_bond_length  # noqa: E402
from core.optimizers.chemistry.problem import build_problem  # noqa: E402

DELTAS = [0.0, 22.5, 45.0]
BONDS = (None, 1.8)
LEVEL_TOL = 1e-7
_PROBLEMS = {}


def _label(bond):
    return "eq" if bond is None else str(bond)


def pi_pairs(problem):
    """The two pairs of orbitals of equal energy: (occupied pair, empty pair)."""
    nocc = problem.nelec[0]
    fock = [problem.h1e[p, p] + sum(2.0 * problem.h2e[p, p, i, i] - problem.h2e[p, i, i, p] for i in range(nocc))
            for p in range(problem.norb)]
    pairs = [(p, p + 1) for p in range(problem.norb - 1) if abs(fock[p + 1] - fock[p]) < LEVEL_TOL]
    assert len(pairs) == 2 and pairs[0][1] < nocc <= pairs[1][0], (pairs, nocc)
    return pairs[0], pairs[1]


def turned(problem, occupied_degrees, empty_degrees):
    """The same molecule with its occupied and its empty pi pair turned about the bond axis."""
    rotation = np.eye(problem.norb)
    for (x, y), degrees in zip(pi_pairs(problem), (occupied_degrees, empty_degrees)):
        c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        rotation[x, x], rotation[y, x], rotation[x, y], rotation[y, y] = c, s, -s, c
    h1e = rotation.T @ problem.h1e @ rotation
    h2e = np.einsum("pqrs,pa,qb,rc,sd->abcd", problem.h2e, rotation, rotation, rotation, rotation, optimize=True)
    solver = fci.direct_spin1.FCI()
    solver.max_cycle = 200
    solver.conv_tol = 1e-12
    energy, civec = solver.kernel(h1e, h2e, problem.norb, problem.nelec, ecore=problem.ecore)
    assert abs(energy - problem.fci_energy) < 1e-8, (energy, problem.fci_energy)
    dm_a, dm_b = solver.make_rdm1s(civec, problem.norb, problem.nelec)
    occupancies = ([float(v) for v in np.diag(dm_a)], [float(v) for v in np.diag(dm_b)])
    return dataclasses.replace(problem, h1e=h1e, h2e=h2e, fci_occupancies=occupancies)


def problem_at(bond, delta):
    """N2 at ``bond`` in the product's orbitals, with the empty pi pair turned by ``delta`` degrees."""
    key = (bond, delta)
    if key not in _PROBLEMS:
        product = build_problem("n2", bond, fix_gauge=True)
        _PROBLEMS[key] = product if delta == 0.0 else turned(product, 0.0, delta)
    return _PROBLEMS[key]


def solver_angles(bond):
    """Angles to the x axis of the first orbital of each pi pair, as the solver returns them."""
    length = resolve_bond_length("n2", bond)
    mol = gto.M(atom=geometry_for("n2", length), basis=BASIS, symmetry=False, verbose=0)
    mf = scf.RHF(mol)                                         # as build_problem without arguments
    mf.conv_tol = 1e-10
    mf.kernel()
    assert mf.converged
    labels = mol.ao_labels()
    px = next(k for k, text in enumerate(labels) if text.startswith("0 N 2px"))
    py = next(k for k, text in enumerate(labels) if text.startswith("0 N 2py"))
    energy = mf.mo_energy
    pairs = [p for p in range(len(energy) - 1) if abs(energy[p + 1] - energy[p]) < LEVEL_TOL]
    assert len(pairs) == 2, pairs
    angles = [math.degrees(math.atan2(mf.mo_coeff[py, p], mf.mo_coeff[px, p])) for p in pairs]
    between = (angles[1] - angles[0]) % 90.0
    return {"occupied_pair_degrees": angles[0], "empty_pair_degrees": angles[1],
            "between_mod_90": between, "delta": min(between, 90.0 - between)}


def _magnitudes(problem):
    return np.sort(np.abs(problem.h1e).ravel()), np.sort(np.abs(problem.h2e).ravel())


def check(bond):
    """The assertions of the docstring for one bond length. Returns the solver's angles."""
    product = problem_at(bond, 0.0)
    same_frame = turned(product, 37.0, 37.0)
    assert np.abs(same_frame.h1e - product.h1e).max() < 1e-9 and np.abs(same_frame.h2e - product.h2e).max() < 1e-9
    for delta in DELTAS:
        e12.check_solver(problem_at(bond, delta))             # Hartree-Fock and FCI from the turned integrals
    angles = solver_angles(bond)
    solver_h1, solver_h2 = _magnitudes(e12.problem_for(bond))
    for delta, expected in ((angles["delta"], True), (0.0, False), (45.0, False)):
        h1, h2 = _magnitudes(turned(product, 0.0, delta))
        same = bool(np.abs(h1 - solver_h1).max() < 1e-6 and np.abs(h2 - solver_h2).max() < 1e-6)
        assert same is expected, (bond, delta, np.abs(h1 - solver_h1).max(), np.abs(h2 - solver_h2).max())
    print(f"N2 {_label(bond)}: checks passed; the solver's orbitals are at delta = {angles['delta']:.2f} degrees", flush=True)
    return angles


def _sqdrift_cell(args):
    bond, cpt, seed, delta = args
    return e12.sqdrift_row(problem_at(bond, delta), bond, cpt, seed)


def _sci_cell(args):
    bond, cut, delta = args
    return e12.sci_row(problem_at(bond, delta), bond, cut)


def readouts(rows):
    """The four read-outs of the docstring from the rows of one orientation."""
    per_setting = []
    for bond, cpt in e12.SETTINGS:
        sel = [r for r in rows if r["bond"] == bond and r["cpt"] == cpt]
        resolved = [r for r in sel if r["sci_err_at_dim"]]
        per_setting.append({
            "bond": bond, "cpt": cpt,
            "pipeline_err_mean": float(np.mean([r["platform_err"] for r in sel])),
            "within_chemical_accuracy_runs": sum(r["platform_err"] <= 1.6 for r in sel),
            "random_over_pipeline": float(np.mean([r["random_err"] for r in sel]) / np.mean([r["platform_err"] for r in sel])),
            "pipeline_over_sci_mean": float(np.mean([r["platform_err"] / r["sci_err_at_dim"] for r in resolved])) if resolved else None,
            "sci_resolved_runs": len(resolved),
            "pipeline_worse_than_sci_runs": sum(r["platform_err"] > r["sci_err_at_dim"] for r in resolved),
            "all_strings_better_runs": sum(r["sq_full_err"] < r["platform_err"] for r in sel),
        })
    ratios = [s["random_over_pipeline"] for s in per_setting]
    factors = [s["pipeline_over_sci_mean"] for s in per_setting if s["pipeline_over_sci_mean"] is not None]
    return {
        "per_setting": per_setting,
        "runs": len(rows),
        "random_over_pipeline_range": [min(ratios), max(ratios)],
        "pipeline_worse_than_sci_runs": sum(s["pipeline_worse_than_sci_runs"] for s in per_setting),
        "sci_resolved_runs": sum(s["sci_resolved_runs"] for s in per_setting),
        "pipeline_over_sci_mean_range": [min(factors), max(factors)] if factors else None,
        "all_strings_better_runs": sum(s["all_strings_better_runs"] for s in per_setting),
        "within_chemical_accuracy_runs": [s["within_chemical_accuracy_runs"] for s in per_setting],
    }


def reference():
    """The stored result of E12 as the fourth orientation, with the statements of the paper asserted."""
    stored = json.loads((RESULTS / "e12_sqd_selected_ci.json").read_text())
    read = readouts(stored["rows"])
    low, high = read["random_over_pipeline_range"]
    assert (round(low), round(high)) == (14, 80), (low, high)
    assert read["pipeline_worse_than_sci_runs"] == read["sci_resolved_runs"] == 25
    low, high = read["pipeline_over_sci_mean_range"]
    assert (round(low), round(high)) == (6, 41), (low, high)
    assert read["all_strings_better_runs"] == 25
    assert read["within_chemical_accuracy_runs"] == [0, 5, 0, 1, 1]
    return {"source": "e12_sqd_selected_ci.json", "commit": stored["provenance"]["commit"],
            "summary": stored["summary"], "sd_strings": stored["sd_strings"], "readouts": read}


def main() -> None:
    t0 = time.time()
    if "--check" not in sys.argv:
        e20.require_committed_code()
    angles = {_label(bond): check(bond) for bond in BONDS}
    stored = reference()
    print("stored E12 result: its read-outs are the statements of the paper", flush=True)
    if "--check" in sys.argv:
        return

    with ProcessPoolExecutor(max_workers=pool_workers()) as ex:
        sq_rows = list(ex.map(_sqdrift_cell, [(b, c, s, d) for d in DELTAS for b, c in e12.SETTINGS for s in e12.SEEDS]))
        sci_rows = list(ex.map(_sci_cell, [(b, c, d) for d in DELTAS for b in BONDS for c in e12.SCI_CUTOFFS]))
        repeat = ex.submit(_sqdrift_cell, (*e12.SETTINGS[0], e12.SEEDS[0], DELTAS[0])).result()

    per_delta = len(e12.SETTINGS) * len(e12.SEEDS)
    per_curve = len(BONDS) * len(e12.SCI_CUTOFFS)
    orientations = []
    for index, delta in enumerate(DELTAS):
        rows = sq_rows[index * per_delta:(index + 1) * per_delta]
        curve = sci_rows[index * per_curve:(index + 1) * per_curve]
        print(f"--- delta = {delta} degrees", flush=True)
        sd = e12.score_controls(rows, curve, lambda bond, _d=delta: problem_at(bond, _d))
        orientations.append({"delta_degrees": delta, "rows": rows, "sci_curve": curve, "sd_strings": sd,
                             "summary": e12.summarise(rows), "readouts": readouts(rows)})

    first = sq_rows[0]
    reproducibility = {
        "setting": [*e12.SETTINGS[0], e12.SEEDS[0], DELTAS[0]],
        "platform_err": [first["platform_err"], repeat["platform_err"]],
        "platform_dim": [first["platform_dim"], repeat["platform_dim"]],
        "bit_identical": first["platform_err"] == repeat["platform_err"] and first["platform_dim"] == repeat["platform_dim"],
    }
    print("same seed, second process:", reproducibility)
    for block in orientations:
        read = block["readouts"]
        print(f"delta {block['delta_degrees']:5.1f}: random/pipeline {read['random_over_pipeline_range'][0]:.1f} to "
              f"{read['random_over_pipeline_range'][1]:.1f}; pipeline worse than selected CI in "
              f"{read['pipeline_worse_than_sci_runs']} of {read['sci_resolved_runs']} runs, mean factor "
              f"{read['pipeline_over_sci_mean_range']}; all strings better in {read['all_strings_better_runs']} of "
              f"{read['runs']}; within chemical accuracy {read['within_chemical_accuracy_runs']}")
    save("e35_orbital_orientation", {
        "settings": e12.SETTINGS, "seeds": e12.SEEDS, "shots": e12.SHOTS, "deltas_degrees": DELTAS,
        "solver_orbitals": angles, "stored_e12": stored, "orientations": orientations,
        "reproducibility": reproducibility, "wall_s": round(time.time() - t0, 1),
    })
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
