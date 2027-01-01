"""E36 - The product's LUCJ circuit on the 24-qubit active space of round 7, in the orbitals the product fixes:
device samples against their own marginals, and the SqDRIFT arm of round 7 repeated on the same problem.

Analysis plan fixed before any device job of this script; only --plan, --simulate, --dry-run and
offline tests were run before.

Question. Round 7 (E29) put the product's SqDRIFT pipeline on N2 / cc-pVDZ in CAS(10 electrons, 12
orbitals), 24 qubits, on ibm_marrakesh. The energy it returned did not tell the device's samples
from samples that kept only each qubit's marginal (p = 0.14 over ten groups), and uniform bits gave
the smallest error through the largest subspace. Its circuits had 403 to 1,650 two-qubit gates on
the device. Since version 0.9.0 the product has a second circuit family, LUCJ: one circuit from
coupled-cluster amplitudes, with 466 two-qubit gates for this problem on the packaged models of two
devices. E36 asks the question of round 7 of that circuit: does the pipeline return a smaller error
from the device's samples than from samples that keep only each qubit's marginal? It repeats the
SqDRIFT arm of round 7 next to it, because two things differ from round 7 that would otherwise be
confounded with the circuit family: the orbitals and the device.

What differs from round 7.
 - The orbitals. E35 showed that the orientation of orbitals of equal energy, which a mean-field
   solver leaves open, changes what a run samples, and that every nitrogen experiment before it had
   taken what the solver returned. This active space holds three pairs of such orbitals. E36 uses
   the orientation the product fixes since version 0.9.1: the mean field in the point group of the
   molecule, converged in the orbitals, every level of equal energy in the basis its atomic orbitals
   select (core.optimizers.chemistry.problem.fix_orbital_gauge). The energies are those of round 7.
   The integrals, the circuits and the determinant a bitstring stands for are not: E36 is a new
   problem instance, and the samples of round 7 cannot be read with it.
 - The device. ibm_marrakesh, the device of round 7, is no longer among the devices of the account.
   The device is chosen by the rule below.

Design phase (28 December 2026, before this plan was fixed; no device sample existed). The problem,
the circuits and the offline samples below were built, and the dry run was run in full. Mean |E -
E_FCI| in mHa over the ten groups at the product's settings, with the mean subspace as a share of
the space:
  LUCJ:          N 135.6 (0.01%), NS 331.8 (0.002%);
  SqDRIFT:       N 56.1 (1.4%), NS 77.1 (2.4%);
  uniform bits:  U 4.3 (35%).
The exact samples of the LUCJ circuit gave a smaller error than their own marginals in 10 of 10
groups, the noiseless samples of the SqDRIFT circuits in 8 of 10. The LUCJ circuit leaves the
Hartree-Fock determinant a weight of 0.975, and five determinants hold 99% of the weight: a group
of 5,000 exact samples holds about 18 distinct configurations. As in round 7, uniform bits give the
smallest error of the offline arms, through the largest subspace. On the packaged device models the
circuit has 466 two-qubit gates at depth 282 (best of eight seeds); the SqDRIFT circuits of group 0
have 274 to 775 in the gate set of the dry runs, before routing.

Reading, fixed in advance. The primary test can be confirmed by samples that are of no use. In the
dry run a stand-in for the device, exact samples of which nine in ten were replaced by uniform
bitstrings, passed it (p = 0.005): a tenth of concentrated samples in noise builds a larger
subspace than strings with the same marginals (34% against 28% of the space). At equal dimension
the same stand-in was not better than its marginals (test (4) below: p = 0.28). A confirmed primary
test therefore says only that the device's samples differ from their marginals in a way the
pipeline's energy can see. Whether that is worth anything is read from the two comparisons at equal
dimension, (4) and (5) below, and from the error next to that of uniform bits and of a selected CI
of the same dimension. An unconfirmed primary test says, as in round 7, that the energy does not
tell the device's samples from their marginals.

Problem. N2 at 1.8 Angstrom, cc-pVDZ, RHF, CAS(10, 12): build() below. As e29.build, with the mean
field in the point group (symmetry=True), conv_tol_grad = FIXED_GRADIENT_TOL of the product, the
orbitals through fix_orbital_gauge, and the integrals from PySCF mcscf.CASCI for these orbitals.
Assertions: RHF and the FCI solver converged; the Hartree-Fock determinant has, from the
active-space integrals, the RHF energy to 1e-8 Ha; 24 qubits; 627,264 determinants; no level of
equal energy is cut by a border of the active space. Every mode that builds the problem stops unless
the RHF and FCI energies are those of round 7 to 1e-8 Ha (-108.4510432403, -108.8430220346).

Product guard. As E29: every mode stops unless e29.require_product() passes (sqdrift.diagonalize
gives the width of the outcomes; defaults samples_per_batch 300, num_batches 3, max_iterations 5).
E36 calls the product's diagonalize, its LUCJ builder and its SqDRIFT builder unchanged.

Circuits and groups. K = 10 groups per family, 5,000 shots per group.
 LUCJ. lucj.build_lucj_circuit(problem) with its defaults (one repetition): one circuit of 24
 qubits. A group is 5,000 shots of it. Every mode that builds it stops unless CCSD converged.
 SqDRIFT. Group k = e29.build_group((problem, k)): the product's builder with the arguments and the
 builder seeds of round 7 (circuits_per_time 25, terms_per_circuit 10, evolution times 1.0 and 10.0,
 seed point_seed(29, 0, 1, k)), 50 circuits of 24 qubits, 100 shots per circuit.

Offline samples, --simulate (at any time before the analysis; files are written once and never
replaced; a file that exists is skipped).
 LUCJ, results/raw/e36_lucj_exact.json.gz. The exact outcome distribution of the circuit's operator
 over the 627,264 determinants (lucj.exact_weights). Group k: 5,000 draws from it,
 np.random.default_rng(point_seed(36, 0, 0, k)).choice over the flattened weights divided by their
 sum, written as the product writes an outcome (lucj.outcome). The file also holds what identifies
 the circuit (two-qubit gates and depth as built, the weight of the Hartree-Fock determinant, the 24
 exact marginals) and a check of the circuit as built against this distribution: 5,000 shots of the
 product's simulator call (seed point_seed(36, 6, 0, 0), AER_MAX_THREADS = 1). The file is not
 written unless every outcome of that call has 5 alpha and 5 beta electrons and its share of
 Hartree-Fock outcomes is within five binomial standard errors of the exact weight.
 SqDRIFT, results/raw/e36_sim_group_<k>.json.gz. As e29 --simulate: per circuit one call of the
 product's simulator call, e29.sample_circuit, seed = builder seed + 2113 x index of the circuit,
 AER_MAX_THREADS = 1, in a pool of spawned processes (QFPO_WORKERS, else half the cores).
 Both files hold the signature of the problem (e29.problem_signature).

Device. The first --submit lists the operational devices of the account with at least 24 qubits
and the median of the two-qubit errors each reports (devices() below), and stops unless
QFPO_IBM_BACKEND names the one with the smallest median (ties: the first by name). The list is kept
with the first job. Every later job goes to the device of the first.

Jobs, --submit: four sampler jobs through hj.submit (XY4 dynamical decoupling, gate twirling,
max_execution_time 300 s), ONE per invocation, in this order:
 "lucj"      the LUCJ circuit, transpiled once per seed 0 to 7 at optimisation level 3 for the
             device, the result with the fewest two-qubit gates kept (hj.transpile_best); ten pubs
             of 5,000 shots of it, pub k = group k; then two calibration pubs of 2,000 shots each
             on its measured qubits (e14.calibration_circuits). 12 pubs, 54,000 shots.
 "sqdrift0"  groups 0 to 3, "sqdrift1" groups 4 to 7, "sqdrift2" groups 8 and 9: e29.job_pubs, as
             the three jobs of round 7 (every circuit transpiled by itself at level 3 with
             transpiler seed 0, one pub of 100 shots per circuit, two calibration pubs of 2,000
             shots). 202, 202 and 102 pubs; 24,000, 24,000 and 14,000 shots.
 Refused, in this order: four listed jobs; uncommitted code (e20.require_committed_code); a device
 other than the rule's (first job) or than the first job's; a manifest whose jobs are not these
 kinds in order; a listed job that is not DONE (a job that ended in ERROR or CANCELLED ends the
 submissions: this plan has no further job for its groups); an hj.qpu_seconds estimate above 120 s.
 Kept in the manifest with a job: its kind, groups and shots; the signature of the problem; for
 "lucj" the transpiler seed, hj.circuit_facts of the transpiled circuit, the calibrated qubits and
 what identifies the circuit; for the SqDRIFT jobs what e29.job_pubs keeps.

Analysis (--collect archives the counts of finished jobs, then analyses; --analyse only analyses;
the same code for a device and a dry run). It runs once the four jobs are archived and needs the
offline files: it stops and names the missing ones. It also stops if the code is uncommitted; if a
job is not the job of this plan (kind, groups, device, number of pubs); if a job or an offline file
is of another problem (signature, 1e-8) or of another circuit (LUCJ: what identifies the circuit,
1e-8; SqDRIFT: the sizes of the circuits as built).
 Arms per family f (LUCJ, SqDRIFT; index 0, 1) and group k, each one call of the product's
 sqdrift.diagonalize(problem, counts, seed=k) with its defaults (e29.diagonalize_cell):
   H   the device's samples of the group (LUCJ: pub k; SqDRIFT: its 50 circuits combined);
   HS  H shuffled within each qubit's marginal, as in round 7: (rng.random((shots, 24)) <
       bits.mean(axis=0)).astype(np.int8), rng = np.random.default_rng(point_seed(36, 4, f, k)),
       shots = the number of shots of H;
   N   the offline samples of the group (LUCJ: exact; SqDRIFT: noiseless simulation);
   NS  N shuffled within marginals in the same way, rng = np.random.default_rng(point_seed(36, 1,
       f, k)).
 One further arm per group, shared by the two families:
   U   5,000 uniform bitstrings, np.random.default_rng(point_seed(36, 2, 0, k)).integers(0, 2,
       size=(5000, 24)).
 Per group and arm: |E - E_FCI| in mHa, the subspace dimension and its share of 627,264, the
 recovery iterations, the share of the input samples with 5 alpha and 5 beta electrons, the
 distinct valid configurations, the share equal to Hartree-Fock, seconds.
 PRIMARY. LUCJ. One-sided exact Wilcoxon signed-rank test over the ten groups, err(H_k) < err(HS_k)
 (e29.signed_rank: scipy.stats.wilcoxon on the differences, alternative "less", method "exact"; its
 rule for zero and equal differences), alpha = 0.01. "The pipeline returns a smaller error from the
 device's samples of the LUCJ circuit than from samples with the same marginals" is confirmed only
 if p <= alpha.
 SECONDARY, unadjusted, alpha = 0.01 each, the same test:
  (1) SqDRIFT, one-sided, err(H_k) < err(HS_k): the primary test of round 7 on this problem and
      this device. It is not a replication of round 7 in the strict sense: the orbitals and the
      device differ.
  (2) LUCJ, one-sided, err(H_k) < err(N_k): the device's samples give a smaller error than exact
      samples of the same circuit.
  (3) LUCJ, two-sided, err(H_k) against err(U_k).
  (4) LUCJ, one-sided, x(H_k) < x(HS_k), and (5) LUCJ, two-sided, x(H_k) against x(U_k): the
      questions of the primary test and of (3) at equal subspace dimension. x of a cell is its
      error divided by the selected-CI error at the cell's own dimension (e12.interp_err on the
      curve of e29.sci_cell at e29.SCI_CUTOFFS). A test is made only if each of its twenty
      dimensions lies inside the curve; otherwise the result says how many do not.
 Simulator controls, descriptive (seen in the dry runs before this plan was fixed): for each family
 in how many of the ten groups err(N_k) < err(NS_k), with the one-sided p of the same test.
 Descriptive, no test: mean and range of the error and of the subspace dimension per arm; a
 selected-CI reference at the mean dimension of each arm (e29.sci_cell at e29.SCI_CUTOFFS,
 interpolated by e12.interp_err) and x per arm over its cells inside the curve; per family the mean
 absolute difference between the marginals of
 H and of N, and between the marginals of H and 1/2; for LUCJ the share of Hartree-Fock outcomes
 in H divided by the exact weight of the Hartree-Fock determinant; per job the measured readout
 errors, the two-qubit gates and the depth of its circuits, the shots returned, the QPU seconds
 and hj.job_times. The two families are not tested against each other: their errors come with
 different subspace dimensions, which are reported next to them.

Limits, stated in every result. One molecule, one active space, one geometry, one device, four
jobs, one LUCJ circuit on one set of qubits: its ten groups are ten sets of 5,000 shots of the same
transpiled circuit. The settings are the product's defaults (a --quick dry run states its own). An
error below another arm's can come from a larger subspace and says nothing by itself about the
quality of the samples; the subspace dimension is reported next to every error.

No run is excluded. Every job is listed in results/e36_submission.json. Raw counts are archived
before any analysis. The device result is never replaced
(results/e36_hardware_lucj_active_space_<tag>.json, <tag> that of the last job).

Usage (on a device in this order: --simulate at any time before the analysis; then four times
--submit and --collect)
  e36_hardware_lucj_active_space.py --plan
        offline: the product guard, the problem, the LUCJ circuit (as built, in the gate set of the
        dry runs, on the packaged device models), its exact distribution, the SqDRIFT circuits of
        group 0, jobs, pubs, shots, hj.qpu_seconds estimates, the facts of the primary test, the
        offline files
  e36_hardware_lucj_active_space.py --simulate
        offline: the exact LUCJ samples and the noiseless SqDRIFT samples that have no file yet
  e36_hardware_lucj_active_space.py --dry-run [--noise Q] [--quick]
        no device. H_k = the offline samples of group k in which every sample is replaced, with
        probability Q (default 0.9; 0 leaves them unchanged), by a uniform bitstring
        (np.random.default_rng(point_seed(36, 5, f, k))). --quick: groups 0 and 1 only and
        samples_per_batch 100 for every arm; the result says so. The name of the result is the
        stem, then _noise_<Q> if --noise is given, then _quick if --quick is given, then _dryrun;
        it carries no information about hardware.
  e36_hardware_lucj_active_space.py --devices   the devices of the rule, the smallest median first
  e36_hardware_lucj_active_space.py --status    device, account usage, the listed jobs, the files
  e36_hardware_lucj_active_space.py --submit    the next of the four jobs
  e36_hardware_lucj_active_space.py --collect   archive finished jobs, then analyse
  e36_hardware_lucj_active_space.py --analyse   analyse the archived jobs if they have no result
  (--again, which hardware_jobs.parser defines, is refused.)
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter
from concurrent.futures import as_completed

import hardware_jobs as hj
import numpy as np
from common import RESULTS, point_seed, pool_workers, provenance
from scipy.stats import wilcoxon

from core.optimizers.chemistry import lucj
from core.optimizers.chemistry.problem import FIXED_GRADIENT_TOL, LEVEL_TOL_HA, MolecularProblem, fix_orbital_gauge

e14, e20 = hj.e14, hj.e20
e29 = hj._import_script("e29_hardware_sqd_active_space")     # the problem's shape, the SqDRIFT arm, the cells and the test

EXPERIMENT = "e36"
STEM = "e36_hardware_lucj_active_space"
ALPHA = e29.ALPHA
K = e29.K
NQ, NCAS, NELECAS, FULL = e29.NQ, e29.NCAS, e29.NELECAS, e29.FULL
GROUP_SHOTS = e29.CIRCUITS * e29.SHOTS            # 5,000 shots per group in both families
FAMILIES = ("lucj", "sqdrift")
ARMS = ("H", "HS", "N", "NS")
LABELS = [f"{family}:{arm}" for family in FAMILIES for arm in ARMS] + ["U"]
KINDS = ["lucj"] + [f"sqdrift{j}" for j in range(len(e29.JOB_GROUPS))]
TRANSPILER_SEEDS = list(range(8))                # LUCJ: the transpilation with the fewest two-qubit gates is kept
ENERGY_TOL = 1e-8                                # the energies of round 7, in Ha
CHECK_SIGMAS = 5.0                               # the circuit check of --simulate
DRY_NOISE = 0.9
QUICK = {"groups": [0, 1], "samples_per_batch": 100}
LIMITS = ("One molecule, one active space, one geometry, one device, four jobs, one LUCJ circuit on one set of qubits: its "
          "ten groups are ten sets of 5,000 shots of the same transpiled circuit. {settings} An error below another arm's "
          "can come from a larger subspace and says nothing by itself about the quality of the samples; the subspace "
          "dimension is reported next to every error.")
DESIGN = __doc__.split("\nUsage (")[0].strip()


# --------------------------------------------------------------------------- the problem


def build() -> tuple:
    """(problem, facts): the problem of round 7 in the orbitals the product fixes. As e29.build otherwise."""
    from pyscf import ao2mo, fci, gto, mcscf, scf
    from pyscf.fci import cistring

    started = time.monotonic()
    geometry = f"N 0 0 0; N 0 0 {e29.BOND}"
    mol = gto.M(atom=geometry, basis=e29.BASIS, symmetry=True, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = FIXED_GRADIENT_TOL
    mf.kernel()
    if not mf.converged:
        # the product's fallback (build_problem): second-order SCF
        mf = scf.RHF(mol).newton()
        mf.conv_tol = 1e-10
        mf.conv_tol_grad = FIXED_GRADIENT_TOL
        mf.kernel()
    orbitals = fix_orbital_gauge(mf.mo_coeff, mf.mo_energy, mf.get_ovlp())

    mc = mcscf.CASCI(mf, NCAS, NELECAS)
    h1e, ecore = mc.get_h1eff(orbitals)
    h2e = ao2mo.restore(1, mc.get_h2eff(orbitals), NCAS)
    n_alpha, n_beta = NELECAS // 2, NELECAS // 2

    solver = fci.direct_spin1.FCI()
    solver.max_cycle = 200
    solver.conv_tol = 1e-12
    fci_energy, civec = solver.kernel(h1e, h2e, NCAS, (n_alpha, n_beta), ecore=ecore)
    dm_a, dm_b = solver.make_rdm1s(civec, NCAS, (n_alpha, n_beta))

    problem = MolecularProblem(
        molecule_id="n2",
        bond_length=float(e29.BOND),
        geometry=geometry,
        norb=int(NCAS),
        nelec=(int(n_alpha), int(n_beta)),
        h1e=np.asarray(h1e),
        h2e=np.asarray(h2e),
        ecore=float(ecore),
        hf_energy=float(mf.e_tot),
        fci_energy=float(fci_energy),
        fci_occupancies=(
            [float(x) for x in np.diag(dm_a)],
            [float(x) for x in np.diag(dm_b)],
        ),
        setup_seconds=time.monotonic() - started,
    )
    energy, low, high = np.asarray(mf.mo_energy), int(mc.ncore), int(mc.ncore) + NCAS
    assert mf.converged and bool(solver.converged)
    assert problem.n_qubits == NQ and problem.fci_dimension == FULL
    assert abs(e29.hf_determinant_energy(problem) - problem.hf_energy) < 1e-8
    assert int(cistring.make_strings(range(NCAS), n_alpha)[0]) == 0b11111  # civec[0, 0] is the Hartree-Fock determinant
    assert energy[low] - energy[low - 1] > LEVEL_TOL_HA and energy[high] - energy[high - 1] > LEVEL_TOL_HA
    levels = [1]
    for gap in np.diff(energy[low:high]):
        if abs(gap) < LEVEL_TOL_HA:
            levels[-1] += 1
        else:
            levels.append(1)
    weights = np.sort((np.asarray(civec) ** 2).ravel())[::-1]
    facts = {"basis_functions": int(mol.nao), "electrons": int(mol.nelectron), "frozen_orbitals": low, "point_group": mol.groupname,
             "levels_of_equal_energy": [size for size in levels if size > 1],
             "border_gaps_ha": [float(energy[low] - energy[low - 1]), float(energy[high] - energy[high - 1])],
             "hf_weight_in_fci": float(civec[0, 0] ** 2),
             "determinants_for_99_percent": int(np.searchsorted(np.cumsum(weights), 0.99) + 1)}
    return problem, facts


def the_problem() -> tuple:
    """build(), stopped unless it has the energies of round 7."""
    problem, facts = build()
    if abs(problem.hf_energy - e29.PILOT_RHF) > ENERGY_TOL or abs(problem.fci_energy - e29.PILOT_FCI) > ENERGY_TOL:
        raise SystemExit(f"refused: RHF {problem.hf_energy:.10f} and FCI {problem.fci_energy:.10f} are not the energies of "
                         f"round 7 ({e29.PILOT_RHF}, {e29.PILOT_FCI})")
    return problem, facts


def problem_facts(problem: MolecularProblem, facts: dict) -> dict:
    return {**e29.problem_facts(problem, facts), "orbitals": "the product's fixed gauge (fix_orbital_gauge), point-group RHF"}


# --------------------------------------------------------------------------- the LUCJ circuit and its exact samples


def lucj_circuit(problem: MolecularProblem) -> tuple:
    """(circuit, weights, identity): the product's circuit, its exact outcome distribution, what identifies it."""
    from pyscf.fci import cistring

    circuit, info = lucj.build_lucj_circuit(problem)
    gate, _ = lucj.build_lucj_gate(problem)
    if not info["ccsd_converged"]:
        raise SystemExit("refused: CCSD did not converge on this problem")
    if circuit.num_qubits != NQ or circuit.num_clbits != NQ:
        raise SystemExit(f"refused: the LUCJ circuit has {circuit.num_qubits} qubits and {circuit.num_clbits} classical bits")
    weights = lucj.exact_weights(problem, gate)
    strings = cistring.make_strings(range(NCAS), NELECAS // 2)
    occupied = np.array([[(int(s) >> orbital) & 1 for orbital in range(NCAS)] for s in strings], float)
    marginals = np.concatenate([weights.sum(axis=1) @ occupied, weights.sum(axis=0) @ occupied])    # qubit q
    ranked = np.sort(weights.ravel())[::-1]
    identity = {"as_built": [int(info["two_qubit_gates"]), int(info["depth"])], "n_reps": int(info["n_reps"]),
                "ccsd_energy": float(info["ccsd_energy"]), "hf_weight": float(weights[0, 0]),
                "marginals": [float(x) for x in marginals], "weight_sum": float(weights.sum()),
                "determinants_above_1e-6": int((ranked > 1e-6).sum()),
                "determinants_for_99_percent": int(np.searchsorted(np.cumsum(ranked), 0.99) + 1)}
    return circuit, weights, identity


def same_circuit(a: dict, b: dict) -> bool:
    """Whether two identities name the same circuit: its size as built, and its distribution to SIGNATURE_TOL."""
    def flat(identity: dict) -> np.ndarray:
        return np.array([identity["hf_weight"], *identity["marginals"]])

    return bool(a["as_built"] == b["as_built"] and np.abs(flat(a) - flat(b)).max() <= e29.SIGNATURE_TOL)


def exact_samples(weights: np.ndarray, k: int) -> dict:
    """The counts of 5,000 outcomes of group k, drawn from the exact distribution."""
    from pyscf.fci import cistring

    strings = cistring.make_strings(range(NCAS), NELECAS // 2)
    side = len(strings)
    p = weights.ravel() / weights.sum()
    draws = np.random.default_rng(point_seed(36, 0, 0, k)).choice(p.size, size=GROUP_SHOTS, p=p)
    return dict(Counter(lucj.outcome(strings[d // side], strings[d % side], NCAS) for d in draws))


def circuit_check(circuit, identity: dict) -> dict:
    """The circuit as built through the product's simulator call, against its exact distribution. Stops if they disagree."""
    from core.optimizers.quantum.shared.circuit_runner import run_measured_circuits

    if os.environ.get("AER_MAX_THREADS") != "1":
        raise SystemExit("AER_MAX_THREADS must be 1, as in round 7")
    started = time.monotonic()
    run = run_measured_circuits([circuit], shots=GROUP_SHOTS, platform=None, execution_mode="simulator",
                                seed=point_seed(36, 6, 0, 0), job_label="e36", min_qubits=NQ, simulator="aer")
    counts = run.counts[0]
    facts = e29.input_facts(counts)
    weight = identity["hf_weight"]
    bound = CHECK_SIGMAS * math.sqrt(weight * (1.0 - weight) / facts["shots"])
    marginals = e29.bits_of(counts).mean(axis=0)
    check = {"backend": run.backend_name, "shots": facts["shots"], "valid_fraction": facts["valid_fraction"],
             "hf_fraction": facts["hf_fraction"], "hf_weight": weight, "hf_bound": bound,
             "max_abs_marginal_difference": float(np.abs(marginals - np.array(identity["marginals"])).max()),
             "seconds": round(time.monotonic() - started, 1)}
    if facts["shots"] != GROUP_SHOTS or facts["valid_fraction"] != 1.0 or abs(facts["hf_fraction"] - weight) > bound:
        raise SystemExit("refused: the circuit as built does not sample its exact distribution: " + json.dumps(check))
    return check


def exact_path():
    return hj.OUT / "raw" / f"{EXPERIMENT}_lucj_exact.json.gz"


def sim_path(k: int):
    return hj.OUT / "raw" / f"{EXPERIMENT}_sim_group_{k}.json.gz"


# --------------------------------------------------------------------------- --simulate


def simulate() -> None:
    todo = [k for k in range(K) if not sim_path(k).exists()]
    print(f"E36 --simulate: LUCJ file {'exists' if exact_path().exists() else 'to write'}; SqDRIFT groups with a file "
          f"{[k for k in range(K) if k not in todo]}, to simulate {todo}", flush=True)
    if exact_path().exists() and not todo:
        return
    problem, _ = the_problem()
    signature = e29.problem_signature(problem)
    started = time.monotonic()
    if not exact_path().exists():
        circuit, weights, identity = lucj_circuit(problem)
        check = circuit_check(circuit, identity)
        counts = {str(k): exact_samples(weights, k) for k in range(K)}
        hj.write_archive(exact_path(), {
            "experiment": EXPERIMENT, "family": "lucj", "bond": e29.BOND,
            "what": "per group 5,000 outcomes drawn from the exact outcome distribution of the product's LUCJ circuit",
            "sampler_seed_rule": "np.random.default_rng(point_seed(36, 0, 0, k)).choice over the flattened exact weights",
            "shots": [GROUP_SHOTS] * K, "counts": counts, "circuit": identity, "circuit_check": check, "problem": signature,
            "wall_s": round(time.monotonic() - started, 1), "provenance": provenance()})
        print(f"  LUCJ: wrote {exact_path().name} after {time.monotonic() - started:.0f} s; Hartree-Fock weight "
              f"{identity['hf_weight']:.6f}; circuit check: {json.dumps(check)}", flush=True)
    if not todo:
        return
    workers = min(pool_workers(), e29.CIRCUITS * len(todo))
    with e29.spawn_pool(workers) as pool:
        groups = dict(zip(todo, pool.map(e29.build_group, [(problem, k) for k in todo])))
        futures = {pool.submit(e29.sample_circuit, (circuit, e29.group_seed(k) + e29.AER_SEED_SHIFT * i)): (k, i)
                   for k in todo for i, circuit in enumerate(groups[k])}
        print(f"  SqDRIFT: {len(futures)} circuits x {e29.SHOTS} shots in {workers} worker processes, built after "
              f"{time.monotonic() - started:.0f} s", flush=True)
        done = {k: {} for k in todo}
        for future in as_completed(futures):
            k, i = futures[future]
            done[k][i] = future.result()
            if len(done[k]) < e29.CIRCUITS:
                continue
            per_circuit = [done[k][j] for j in range(e29.CIRCUITS)]
            combined = Counter()
            for counts, _ in per_circuit:
                combined.update(counts)
            hj.write_archive(sim_path(k), {
                "experiment": EXPERIMENT, "family": "sqdrift", "group": k, "bond": e29.BOND, "builder_seed": e29.group_seed(k),
                "what": "noiseless samples of the circuits of one group: the product's simulator call, one call per circuit",
                "sampler_seed_rule": f"builder_seed + {e29.AER_SEED_SHIFT} * circuit index", "shots_per_circuit": e29.SHOTS,
                "shots": [sum(counts.values()) for counts, _ in per_circuit], "counts": dict(combined),
                "as_built": e29.as_built(groups[k]), "problem": signature,
                "simulation_seconds": [round(seconds, 2) for _, seconds in per_circuit],
                "wall_s": round(time.monotonic() - started, 1), "provenance": provenance()})
            print(f"  group {k}: wrote {sim_path(k).name} after {time.monotonic() - started:.0f} s; "
                  f"{sum(combined.values())} shots, {len(combined)} distinct outcomes", flush=True)
    print(f"E36 --simulate: done in {time.monotonic() - started:.0f} s", flush=True)


def missing_files(groups: list) -> list:
    return [path.name for path in [exact_path()] + [sim_path(k) for k in groups] if not path.exists()]


def load_offline(groups: list, signature: dict) -> tuple:
    """(LUCJ record, {k: SqDRIFT record}) of these groups. Stops unless each is of this problem and of its group."""
    exact = hj.read_archive(exact_path())
    if (exact["shots"] != [GROUP_SHOTS] * K or not e29.same_problem(exact["problem"], signature)
            or any(sum(exact["counts"][str(k)].values()) != GROUP_SHOTS for k in groups)):
        raise SystemExit(f"refused: {exact_path().name} is not the exact LUCJ samples of this problem")
    sims = {}
    for k in groups:
        record = hj.read_archive(sim_path(k))
        if (record["group"] != k or record["builder_seed"] != e29.group_seed(k) or record["shots"] != [e29.SHOTS] * e29.CIRCUITS
                or not e29.same_problem(record["problem"], signature)):
            raise SystemExit(f"refused: {sim_path(k).name} is not the simulation of group {k} of this problem")
        sims[k] = record
    return exact, sims


def print_files() -> None:
    have = [k for k in range(K) if sim_path(k).exists()]
    print(f"Offline files: results/raw/{exact_path().name} {'exists' if exact_path().exists() else 'is missing'}; "
          f"results/raw/{EXPERIMENT}_sim_group_<k>.json.gz: groups {have or 'none'} exist, "
          f"{[k for k in range(K) if k not in have] or 'none'} missing")


# --------------------------------------------------------------------------- analysis (the same for device and dry run)


def family_inputs(index: int, device: dict, noiseless: dict, k: int) -> dict:
    """The counts of the four arms of one family and group. device, noiseless: {outcome: count} of the group."""
    h, n = e29.bits_of(device), e29.bits_of(noiseless)
    shuffle = {arm: np.random.default_rng(point_seed(36, role, index, k)) for arm, role in (("NS", 1), ("HS", 4))}
    return {"H": dict(device),
            "HS": e29.counts_from((shuffle["HS"].random(h.shape) < h.mean(axis=0)).astype(np.int8)),
            "N": dict(noiseless),
            "NS": e29.counts_from((shuffle["NS"].random(n.shape) < n.mean(axis=0)).astype(np.int8))}


def uniform_counts(k: int) -> dict:
    return e29.counts_from(np.random.default_rng(point_seed(36, 2, 0, k)).integers(0, 2, size=(GROUP_SHOTS, NQ)))


def analyse_arms(problem: MolecularProblem, device: dict, noiseless: dict, samples_per_batch, h_label: str,
                 hf_weight: float) -> dict:
    """The analysis of the plan. device, noiseless: {family: {group: {outcome: count}}}; None: the product's default."""
    groups = sorted(device[FAMILIES[0]])
    inputs = {(family, k): family_inputs(index, device[family][k], noiseless[family][k], k)
              for index, family in enumerate(FAMILIES) for k in groups}
    tasks = [(problem, k, f"{family}:{arm}", inputs[(family, k)][arm], samples_per_batch)
             for family in FAMILIES for arm in ARMS for k in groups]
    tasks += [(problem, k, "U", uniform_counts(k), samples_per_batch) for k in groups]
    with e29.spawn_pool(min(pool_workers(), len(tasks) + len(e29.SCI_CUTOFFS))) as pool:
        curve = [pool.submit(e29.sci_cell, (problem, cut)) for cut in e29.SCI_CUTOFFS]
        rows = list(pool.map(e29.diagonalize_cell, tasks))
        curve = [future.result() for future in curve]
    by_arm = {label: [r for r in rows if r["arm"] == label] for label in LABELS}
    err = {label: [r["error_mha"] for r in by_arm[label]] for label in LABELS}
    for r in rows:
        reference = e29.e12.interp_err(curve, r["dimension"])
        r["error_over_selected_ci"] = None if reference is None else r["error_mha"] / reference
    over = {label: [r["error_over_selected_ci"] for r in by_arm[label]] for label in LABELS}

    def test(first: str, second: str, alternative: str, hypothesis: str, note: str) -> dict:
        return {**e29.signed_rank(err[first], err[second], alternative), "hypothesis": hypothesis, "note": note, "unit": "mHa"}

    def at_equal_dimension(first: str, second: str, alternative: str, hypothesis: str) -> dict:
        outside = sum(x is None for x in over[first] + over[second])
        said = {"hypothesis": hypothesis, "note": "secondary, unadjusted", "unit": "times the selected-CI error"}
        if outside:
            return {**said, "p": None, "rejects": False, "cells_outside_the_curve": outside,
                    "method": "no test: a subspace dimension lies outside the selected-CI curve"}
        return {**e29.signed_rank(over[first], over[second], alternative), **said}

    primary = test("lucj:H", "lucj:HS", "less", "LUCJ: err(H_k) < err(HS_k)", "primary")
    statement = f"the pipeline returns a smaller error from {h_label} of the LUCJ circuit than from samples with the same marginals"
    primary["verdict"] = ("confirmed: " if primary["rejects"] else "not confirmed: ") + statement
    secondary = {
        "sqdrift_h_below_hs": test("sqdrift:H", "sqdrift:HS", "less", "SqDRIFT: err(H_k) < err(HS_k)",
                                   "secondary, unadjusted: the primary test of round 7 on this problem and this device"),
        "lucj_h_below_n": test("lucj:H", "lucj:N", "less", "LUCJ: err(H_k) < err(N_k)", "secondary, unadjusted"),
        "lucj_h_against_u": test("lucj:H", "U", "two-sided", "LUCJ: err(H_k) differs from err(U_k)", "secondary, unadjusted"),
        "lucj_h_below_hs_at_equal_dimension": at_equal_dimension("lucj:H", "lucj:HS", "less", "LUCJ: x(H_k) < x(HS_k)"),
        "lucj_h_against_u_at_equal_dimension": at_equal_dimension("lucj:H", "U", "two-sided",
                                                                  "LUCJ: x(H_k) differs from x(U_k)")}
    control = {family: test(f"{family}:N", f"{family}:NS", "less", f"{family}: err(N_k) < err(NS_k)",
                            "descriptive: seen in the dry runs before the plan was fixed") for family in FAMILIES}
    arms = {}
    for label in LABELS:
        dimension = e29.spread([r["dimension"] for r in by_arm[label]])
        inside = [x for x in over[label] if x is not None]
        arms[label] = {"error_mha": e29.spread(err[label]), "dimension": dimension,
                       "dimension_share_mean": dimension["mean"] / FULL,
                       "selected_ci_error_mha_at_mean_dimension": e29.e12.interp_err(curve, dimension["mean"]),
                       "error_over_selected_ci": {"cells_inside_the_curve": len(inside), **(e29.spread(inside) if inside else {})},
                       **{f"{key}_mean": float(np.mean([r[key] for r in by_arm[label]]))
                          for key in ("iterations", "valid_fraction", "distinct_valid", "hf_fraction", "seconds")}}
    marginals = {}
    for family in FAMILIES:
        pairs = [(e29.bits_of(device[family][k]).mean(axis=0), e29.bits_of(noiseless[family][k]).mean(axis=0)) for k in groups]
        marginals[family] = {"mean_abs_h_minus_n": float(np.mean([np.abs(h - n).mean() for h, n in pairs])),
                             "mean_abs_h_minus_half": float(np.mean([np.abs(h - 0.5).mean() for h, _ in pairs])),
                             "h_by_group": [[float(x) for x in h] for h, _ in pairs]}
    used = rows[0]["samples_per_batch"]
    settings = (f"The settings are the product's defaults (samples_per_batch {used}, num_batches {rows[0]['num_batches']}, "
                f"max_iterations {e29.DEFAULTS['max_iterations']})." if samples_per_batch is None else
                f"samples_per_batch is {used} for every arm (--quick), not the product's default "
                f"{e29.DEFAULTS['samples_per_batch']}; num_batches and max_iterations are the product's defaults.")
    return {"alpha": ALPHA, "groups": groups, "h": h_label, "samples_per_batch": used, "primary": primary,
            "secondary": secondary, "simulator_controls": control,
            "descriptive": {"note": "descriptive only: no test is made on these", "arms": arms, "selected_ci_curve": curve,
                            "marginals": marginals, "lucj_hf_weight_exact": hf_weight,
                            "lucj_hf_share_kept": arms["lucj:H"]["hf_fraction_mean"] / hf_weight},
            "limits": LIMITS.format(settings=settings), "rows": rows}


def report(label: str, result: dict) -> None:
    a, s, c, d = result["primary"], result["secondary"], result["simulator_controls"], result["descriptive"]
    n = a["groups"]
    print(label)
    print(f"  PRIMARY, LUCJ, err(H) < err(HS), one-sided, {n} groups: p = {a['p']}, alpha {ALPHA}: {a['verdict']}; H smaller in "
          f"{a['first_smaller']}, larger in {a['first_larger']} groups; median difference {a['median_difference']:+.3f} mHa "
          f"({a['method']})")
    for key, test in s.items():
        if test["p"] is None:
            print(f"  SECONDARY, unadjusted, {test['hypothesis']}: {test['method']} [{key}]")
            continue
        print(f"  SECONDARY, unadjusted, {test['hypothesis']} ({test['alternative']}): p = {test['p']}: "
              f"{'rejects' if test['rejects'] else 'does not reject'}; first smaller in {test['first_smaller']} of {n}, median "
              f"difference {test['median_difference']:+.3f} {test['unit']} [{key}]")
    for family, test in c.items():
        print(f"  simulator control, descriptive, {family}: err(N) < err(NS) in {test['first_smaller']} of {n} groups, one-sided "
              f"p = {test['p']}")
    print("  mean |E - E_FCI| in mHa [min, max] (mean subspace dimension, share of the space; selected CI at that dimension):")
    for arm, x in d["arms"].items():
        sci, over = x["selected_ci_error_mha_at_mean_dimension"], x["error_over_selected_ci"]
        print(f"    {arm:10s} {x['error_mha']['mean']:8.3f} [{x['error_mha']['min']:.3f}, {x['error_mha']['max']:.3f}] "
              f"({x['dimension']['mean']:.0f}, {100 * x['dimension_share_mean']:.2f}%; selected CI "
              f"{'outside the curve' if sci is None else f'{sci:.3f} mHa'}; error over selected CI at the cell's own dimension "
              f"{'outside the curve' if not over['cells_inside_the_curve'] else format(over['mean'], '.1f')}, "
              f"{over['cells_inside_the_curve']} cells); valid share {x['valid_fraction_mean']:.4f}, "
              f"distinct valid {x['distinct_valid_mean']:.0f}, Hartree-Fock share {x['hf_fraction_mean']:.4f}, "
              f"{x['seconds_mean']:.0f} s per call")
    for family, m in d["marginals"].items():
        print(f"  marginals, {family}: mean |H - N| {m['mean_abs_h_minus_n']:.4f}, mean |H - 1/2| {m['mean_abs_h_minus_half']:.4f}")
    print(f"  LUCJ: share of Hartree-Fock outcomes in H over the exact weight {d['lucj_hf_weight_exact']:.6f}: "
          f"{d['lucj_hf_share_kept']:.4f}; samples_per_batch {result['samples_per_batch']}", flush=True)


# --------------------------------------------------------------------------- --plan


def lucj_job_shots() -> list:
    """The pubs of the LUCJ job as hj.qpu_seconds reads them: bindings and shots only."""
    return [(None, None, GROUP_SHOTS)] * K + [(None, None, e29.CAL_SHOTS)] * 2


def job_shots(j: int) -> list:
    return lucj_job_shots() if j == 0 else e29.job_shots(len(e29.JOB_GROUPS[j - 1]))


def plan() -> None:
    product = e29.require_product()
    print("E36, the product's LUCJ circuit and its SqDRIFT circuits on N2 / cc-pVDZ in CAS(10 electrons, 12 orbitals)")
    print(f"Product guard passed: sqdrift.diagonalize gives num_bits=2 * norb; defaults {product['defaults']}")
    problem, facts = the_problem()
    print(f"Problem: N2, bond {e29.BOND} Angstrom, {e29.BASIS}, point group {facts['point_group']}: {facts['basis_functions']} "
          f"basis functions, {facts['electrons']} electrons, {facts['frozen_orbitals']} doubly occupied orbitals frozen; "
          f"{NELECAS} electrons in {NCAS} orbitals, {NQ} qubits, {FULL:,} determinants")
    print(f"  RHF {problem.hf_energy:.10f} Ha, FCI {problem.fci_energy:.10f} Ha (round 7: {e29.PILOT_RHF}, {e29.PILOT_FCI}); "
          f"correlation energy {1000.0 * problem.correlation_energy:.4f} mHa; weight of the Hartree-Fock determinant in FCI "
          f"{facts['hf_weight_in_fci']:.6f}; {facts['determinants_for_99_percent']} determinants hold 99% of the weight")
    print(f"  levels of equal energy inside the active space (sizes): {facts['levels_of_equal_energy']}; gaps at its borders "
          f"{facts['border_gaps_ha'][0]:.4f} and {facts['border_gaps_ha'][1]:.4f} Ha")
    circuit, _, identity = lucj_circuit(problem)
    logical = hj.logical(circuit)
    print(f"LUCJ circuit (the product's builder, {identity['n_reps']} repetition): as built {identity['as_built'][0]} two-qubit "
          f"gates at depth {identity['as_built'][1]}; in the gate set cx, rz, sx, x (hj.logical) {e14.two_qubit_gates(logical)} "
          f"at depth {logical.depth()}; CCSD energy {identity['ccsd_energy']:.8f} Ha")
    for model in hj.device_models():
        seed, isa = hj.transpile_best(circuit, TRANSPILER_SEEDS, backend=model)
        print(f"  on {model.name}, level 3, best of seeds {TRANSPILER_SEEDS[0]} to {TRANSPILER_SEEDS[-1]}: seed {seed}, "
              f"{e14.two_qubit_gates(isa)} two-qubit gates, depth {isa.depth()} (packaged device model, not current data)")
    print(f"  exact distribution: Hartree-Fock weight {identity['hf_weight']:.6f}; {identity['determinants_above_1e-6']} "
          f"determinants above 1e-6; {identity['determinants_for_99_percent']} hold 99% of the weight; "
          f"sum {identity['weight_sum']:.12f}")
    circuits = e29.build_group((problem, 0))
    built = [e14.two_qubit_gates(hj.logical(c)) for c in circuits]
    print(f"SqDRIFT group 0 (builder seed {e29.group_seed(0)}), {len(circuits)} circuits in the gate set cx, rz, sx, x, "
          f"min / median / max two-qubit gates: {e29.slashes(built)}")
    basis = hj.usage_basis()
    estimates = [hj.qpu_seconds(job_shots(j), basis) for j in range(len(KINDS))]
    print(f"Four sampler jobs, one per --submit; max_execution_time {e29.MAX_JOB_SECONDS} s; not submitted above "
          f"{e29.MAX_ESTIMATE_S:.0f} s estimated")
    for kind, estimate in zip(KINDS, estimates):
        print(f"  {kind}: {estimate['pubs']} pubs, {estimate['shots']:,} shots, estimated {estimate['seconds']:.1f} QPU seconds")
    round_7 = json.loads(next(RESULTS.glob(f"{e29.STEM}_ibm_*.json")).read_text())["jobs"]
    used = ", ".join(f"{job['usage_s']:.0f}" for job in round_7)
    print(f"  all four: {sum(e['pubs'] for e in estimates)} pubs, {sum(e['shots'] for e in estimates):,} shots, estimated "
          f"{sum(e['seconds'] for e in estimates):.1f} QPU seconds; the three jobs of round 7, of the shape of the SqDRIFT jobs, "
          f"used {used} s")
    print(f"Primary test: one-sided exact Wilcoxon signed-rank over {K} groups, LUCJ, err(H) < err(HS), alpha {ALPHA}. p by "
          "the rank sum of the differences with err(H) > err(HS):")
    rejecting = []
    for total in range(8):
        d = [float(-r) for r in range(1, K + 1)]
        if total:
            d[total - 1] = float(total)
        p = float(wilcoxon(d, alternative="less", method="exact").pvalue)
        rejecting += [total] * (p <= ALPHA)
        print(f"    rank sum {total}: p = {p:.5f} {'<=' if p <= ALPHA else '>'} {ALPHA}")
    print(f"  so p <= {ALPHA} needs a rank sum of at most {max(rejecting)}; the smallest p is 1 / {2 ** K} = {1 / 2 ** K:.5f}")
    print_files()


# --------------------------------------------------------------------------- --dry-run


def stand_in_counts(noiseless: dict, q: float, index: int, k: int) -> dict:
    """The offline samples of a group with every sample replaced, with probability q, by a uniform bitstring."""
    bits = e29.bits_of(noiseless)
    rng = np.random.default_rng(point_seed(36, 5, index, k))
    replaced = rng.random(len(bits)) < q
    uniform = rng.integers(0, 2, size=bits.shape, dtype=np.int8)
    return e29.counts_from(np.where(replaced[:, None], uniform, bits))


def offline_counts(exact: dict, sims: dict, groups: list) -> dict:
    return {"lucj": {k: exact["counts"][str(k)] for k in groups}, "sqdrift": {k: sims[k]["counts"] for k in groups}}


def dry_run(args) -> None:
    started = time.time()
    groups = QUICK["groups"] if args.quick else list(range(K))
    missing = missing_files(groups)
    if missing:
        raise SystemExit(f"--dry-run needs the offline files of groups {groups}; missing: {missing}. Run --simulate")
    q = DRY_NOISE if args.noise is None else args.noise
    problem, facts = the_problem()
    exact, sims = load_offline(groups, e29.problem_signature(problem))
    noiseless = offline_counts(exact, sims, groups)
    device = {family: {k: stand_in_counts(noiseless[family][k], q, index, k) for k in groups}
              for index, family in enumerate(FAMILIES)}
    execution = f"no device: H is the offline samples with a share {q} replaced by uniform bitstrings"
    result = analyse_arms(problem, device, noiseless, QUICK["samples_per_batch"] if args.quick else None,
                          f"the stand-in samples (offline samples, a share {q} replaced by uniform bitstrings)",
                          exact["circuit"]["hf_weight"])
    report(f"dry run ({execution}; groups {groups})", result)
    name = STEM + ("" if args.noise is None else f"_noise_{args.noise}") + ("_quick" if args.quick else "") + "_dryrun"
    hj.save_result(name, {
        "design": DESIGN, "execution": execution,
        "note": "dry run: it validates the pipeline and the analysis and carries no information about hardware",
        "quick": (f"groups {groups} only; samples_per_batch {QUICK['samples_per_batch']} for every arm instead of the "
                  f"product's default {e29.DEFAULTS['samples_per_batch']}") if args.quick else None,
        "replaced_share": q, "problem": problem_facts(problem, facts), "product": e29.require_product(),
        "lucj_circuit": exact["circuit"], "lucj_circuit_check": exact["circuit_check"],
        "offline_files": [exact_path().name] + [sim_path(k).name for k in groups], **result,
        "wall_s": round(time.time() - started, 1)})


# --------------------------------------------------------------------------- the device


def devices() -> list:
    """The devices the rule chooses from, with the median of their reported two-qubit errors; the smallest first."""
    out = []
    for backend in hj.service().backends(simulator=False, operational=True):
        if backend.num_qubits < NQ:
            continue
        gate = next(name for name in ("cz", "ecr", "cx") if name in backend.target.operation_names)
        errors = [props.error for props in backend.target[gate].values() if props is not None and props.error is not None]
        out.append({"device": backend.name, "qubits": backend.num_qubits, "pending_jobs": backend.status().pending_jobs,
                    "two_qubit_gate": gate, "median_two_qubit_error": float(np.median(errors)),
                    "calibration_date": str(backend.properties().last_update_date)})
    return sorted(out, key=lambda d: (d["median_two_qubit_error"], d["device"]))


def next_job(manifest: dict) -> int:
    """The index of the job to submit. Stops unless the listed jobs are the first kinds in order and all DONE."""
    jobs = manifest["jobs"]
    if len(jobs) >= len(KINDS):
        raise SystemExit(f"not submitted: the {len(KINDS)} jobs of E36 are listed; there is no further job")
    for j, entry in enumerate(jobs):
        if entry.get("kind") != KINDS[j]:
            raise SystemExit(f"not submitted: the manifest lists job {entry['job_id']} of kind {entry.get('kind')} where "
                             f"{KINDS[j]} is expected")
        if entry["state"] in ("ERROR", "CANCELLED"):
            raise SystemExit(f"not submitted: job {j} ({entry['job_id']}) ended in {entry['state']}; this plan has no "
                             "further job for its groups")
        if entry["state"] != "DONE":
            raise SystemExit(f"not submitted: job {j} ({entry['job_id']}) is {entry['state']}; job {len(jobs)} needs it "
                             "finished")
    return len(jobs)


def lucj_pubs(problem: MolecularProblem, backend) -> tuple:
    """(pubs, facts) of the LUCJ job: ten pubs of 5,000 shots of the one transpiled circuit, then the two calibration pubs."""
    circuit, _, identity = lucj_circuit(problem)
    seed, isa = hj.transpile_best(circuit, TRANSPILER_SEEDS, backend=backend)
    physical = e14.measured_physical(isa)
    if len(physical) != NQ:
        raise RuntimeError(f"the LUCJ circuit measures {len(physical)} qubits after transpilation")
    pubs = [(isa, None, GROUP_SHOTS)] * K
    pubs += [(calibration, None, e29.CAL_SHOTS) for calibration in e14.calibration_circuits(backend, sorted(physical))]
    facts = {"groups": list(range(K)), "shots": GROUP_SHOTS, "calibration_shots": e29.CAL_SHOTS,
             "calibration_physical_qubits": sorted(physical), "transpiler_seed": seed, "transpiler_seeds": TRANSPILER_SEEDS,
             "circuit": hj.circuit_facts(backend, isa), "lucj_circuit": identity, "problem": e29.problem_signature(problem)}
    return pubs, facts


def submit() -> None:
    manifest = hj.load_manifest(EXPERIMENT)
    if len(manifest["jobs"]) >= len(KINDS):
        raise SystemExit(f"not submitted: the {len(KINDS)} jobs of E36 are listed; there is no further job")
    e20.require_committed_code()
    opened, backend = hj.device()
    manifest = hj.load_manifest(EXPERIMENT)
    hj.refresh(manifest, opened)                         # the states of the listed jobs, from the service
    extra = {}
    if not manifest["jobs"]:
        extra["device_choice"] = devices()
        if not extra["device_choice"] or extra["device_choice"][0]["device"] != backend.name:
            raise SystemExit(f"not submitted: QFPO_IBM_BACKEND is {backend.name}; the rule chooses "
                             f"{extra['device_choice'][0]['device'] if extra['device_choice'] else 'no device'}")
    elif manifest["jobs"][0]["device"] != backend.name:
        raise SystemExit(f"not submitted: the jobs of E36 go to {manifest['jobs'][0]['device']}, the device of the first")
    j = next_job(manifest)
    estimate = hj.qpu_seconds(job_shots(j))
    if estimate["seconds"] > e29.MAX_ESTIMATE_S:
        raise SystemExit(f"not submitted: {estimate['seconds']:.0f} QPU seconds estimated, above {e29.MAX_ESTIMATE_S:.0f} s")
    problem, _ = the_problem()
    pubs, facts = lucj_pubs(problem, backend) if j == 0 else e29.job_pubs(problem, j - 1, backend)
    hj.submit(EXPERIMENT, __file__, opened, backend, pubs, e29.MAX_JOB_SECONDS, {**facts, **extra, "kind": KINDS[j], "job": j})
    print(f"job {j} of E36 ({KINDS[j]}) is submitted. Next: --collect", flush=True)


def collect() -> None:
    if not hj.load_manifest(EXPERIMENT)["jobs"]:
        raise SystemExit("E36: no job is listed")
    hj.collect(EXPERIMENT, hj.service())
    analyse()


def job_record(entry: dict, record: dict, circuits: list) -> dict:
    """What a result says about one job. circuits: the manifest's facts of its transpiled circuits."""
    returned = [pub[0] for pub in record["shots"][:-2]]
    zero, one = record["counts"][-2][0], record["counts"][-1][0]
    return {"kind": entry["kind"], "groups": entry["groups"], **hj.job_summary(EXPERIMENT, entry, __file__)["job"],
            "timestamps": entry.get("timestamps"), "max_execution_s": entry["max_execution_s"],
            "two_qubit_gates_min_median_max": e29.three([c["two_qubit_gates"] for c in circuits]),
            "depth_min_median_max": e29.three([c["depth"] for c in circuits]),
            "shots_returned_per_pub": [min(returned), max(returned)],
            "readout": {"physical_qubits": entry["calibration_physical_qubits"],
                        **e29.readout_errors(zero, one, len(entry["calibration_physical_qubits"]))}}


def analyse() -> None:
    entries = hj.load_manifest(EXPERIMENT)["jobs"]
    archived = [entry for entry in entries if entry.get("archive")]
    if len(archived) < len(KINDS):
        print(f"E36: {len(archived)} of {len(KINDS)} jobs are archived; the analysis runs once all are", flush=True)
        print_files()
        return
    name = f"{STEM}_{entries[-1]['tag']}"
    if (hj.OUT / f"{name}.json").exists():
        print(f"E36: the result {name}.json exists and is not replaced")
        return
    missing = missing_files(list(range(K)))
    if missing:
        raise SystemExit(f"not analysed: the offline files {missing} are missing. Run --simulate")
    e20.require_committed_code()
    started = time.time()
    problem, facts = the_problem()
    signature = e29.problem_signature(problem)
    exact, sims = load_offline(list(range(K)), signature)
    records = {entry["job_id"]: record for entry, record in hj.to_analyse(EXPERIMENT, STEM)}
    device, jobs = {family: {} for family in FAMILIES}, []
    for j, entry in enumerate(entries):
        record = records[entry["job_id"]]
        groups = list(range(K)) if j == 0 else e29.JOB_GROUPS[j - 1]
        pubs = (K if j == 0 else e29.CIRCUITS * len(groups)) + 2
        if (entry.get("kind") != KINDS[j] or entry["groups"] != groups or entry["device"] != entries[0]["device"]
                or not e29.same_problem(entry["problem"], signature) or len(record["counts"]) != pubs):
            raise SystemExit(f"job {entry['job_id']} not analysed: it is not job {j} of this plan and this problem")
        if j == 0:
            if not same_circuit(entry["lucj_circuit"], exact["circuit"]):
                raise SystemExit(f"job {entry['job_id']} not analysed: its LUCJ circuit is not the one of the exact samples")
            device["lucj"] = {k: dict(record["counts"][k][0]) for k in groups}
            jobs.append({**job_record(entry, record, [entry["circuit"]]), "transpiler_seed": entry["transpiler_seed"],
                         "circuit": entry["circuit"], "device_choice": entry.get("device_choice")})
            continue
        for at, k in enumerate(groups):
            if entry["as_built"][str(k)] != sims[k]["as_built"]:
                raise SystemExit(f"job {entry['job_id']} not analysed: the circuits of group {k} differ from the simulated ones")
            combined = Counter()
            for pub in record["counts"][e29.CIRCUITS * at:e29.CIRCUITS * (at + 1)]:
                combined.update(pub[0])
            device["sqdrift"][k] = dict(combined)
        jobs.append({**job_record(entry, record, entry["circuits"]), "first_circuits": entry["first_circuits"]})
    result = analyse_arms(problem, device, offline_counts(exact, sims, list(range(K))), None, "the device's samples",
                          exact["circuit"]["hf_weight"])
    report(f"{entries[0]['device']}, jobs {[entry['job_id'] for entry in entries]}", result)
    for job in jobs:
        print(f"  job {job['job_id']} ({job['kind']}): QPU seconds {job['usage_s'] or 'not reported'}, two-qubit gates "
              f"{e29.slashes(job['two_qubit_gates_min_median_max'])}, depth {e29.slashes(job['depth_min_median_max'])} (min / "
              f"median / max), shots per pub {job['shots_returned_per_pub']}, mean measured readout error "
              f"{job['readout']['mean_assignment_error']:.4f}")
    hj.save_result(name, {
        "design": DESIGN, "execution": entries[0]["device"], "shots_per_group": GROUP_SHOTS, "calibration_shots": e29.CAL_SHOTS,
        "jobs": jobs, "submissions": hj.job_summary(EXPERIMENT, entries[-1], __file__)["submissions"],
        "qpu_seconds": {"reported_s": float(sum(job["usage_s"] or 0 for job in jobs)),
                        "jobs_without_report": sum(not job["usage_s"] for job in jobs)},
        "problem": problem_facts(problem, facts), "product": e29.require_product(),
        "lucj_circuit": exact["circuit"], "lucj_circuit_check": exact["circuit_check"],
        "offline_files": [exact_path().name] + [sim_path(k).name for k in range(K)], **result,
        "wall_s": round(time.time() - started, 1)})


def status() -> None:
    opened, backend = hj.device()
    hj.status(EXPERIMENT, opened, backend)
    print_files()


def main(argv=None) -> None:
    p = hj.parser(__doc__, {"simulate": "offline: the exact LUCJ samples and the noiseless SqDRIFT samples that have no file yet",
                            "devices": "the devices of the rule with their median two-qubit error, the smallest first"})
    for action in p._actions:                            # hj.parser words these for other experiments
        if action.dest == "noise":
            action.metavar, action.help = "Q", "with --dry-run: share of the samples replaced by uniform bitstrings (default 0.9)"
        if action.dest == "again":
            action.help = "refused: E36 has four jobs, one of each kind"
    args = p.parse_args(argv)
    if (args.noise is not None or args.quick) and not args.dry_run:
        p.error("--noise and --quick belong to --dry-run")
    if args.noise is not None and not 0.0 <= args.noise <= 1.0:
        p.error("--noise Q: a share between 0 and 1")
    if args.again:
        p.error("E36 has no --again: four jobs, one of each kind")
    e29.require_product()
    if args.plan:
        plan()
    elif args.simulate:
        simulate()
    elif args.dry_run:
        dry_run(args)
    elif args.devices:
        for row in devices():
            print(json.dumps(row))
    elif args.status:
        status()
    elif args.submit:
        submit()
    elif args.collect:
        collect()
    else:
        analyse()


if __name__ == "__main__":
    main()
