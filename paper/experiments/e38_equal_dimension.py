"""E38 (planned experiment P1): hardware rounds 7 and 11 at equal subspace dimension. No device time.

Rounds 7 (E29) and 11 (E36) put a device's samples of N2 on 24 qubits through the product's sample-based
diagonalization, next to strings that keep only each qubit's marginal, uniform bits, and exact or noiseless
samples. An input that builds a larger subspace gets a smaller error from the size alone, and the inputs built
subspaces of 0.002% to 35% of the space. Round 11 divided every error by that of a selected CI of the run's own
dimension; that ratio rose with the dimension and did not take it out. E38 holds every input to one dimension
and asks which input gives the smaller error there. It reads the stored samples. No job is sent.

Plan, fixed and committed before the device samples of rounds 7 and 11 were read again
=======================================================================================
The design phase read offline samples only: exact samples of the LUCJ circuit, noiseless samples of the SqDRIFT
circuits, strings drawn from their marginals, uniform bits, and the stand-in for a device of the dry runs of
rounds 7 and 11 (offline samples of which nine in ten are replaced by uniform bitstrings).

1. The rule that brings an input to a dimension
   The limit that the vendor's add-on has for this purpose (qiskit-addon-sqd, argument max_dim), reached through
   the product's diagonalize, which passes it on. With the limit d a batch holds at most d strings of each spin,
   so a subspace has at most d * d determinants. Every other setting is the product's default, as in the rounds:
   300 samples per batch, 3 batches, 5 iterations. The order in which strings enter a batch is the add-on's and
   not ours: first the strings carried over from the best solution of the iteration before, by their weight in
   it, then the strings of the batch by how often they occur in it. Among strings of equal count the add-on's
   sort decides.

2. Dimensions
   d = 25, 50, 100, 150, 200, 250, 300: subspaces of 625 to 90,000 determinants, 0.1% to 14.3% of the 627,264.
   A run is at the dimension if the subspace it returns has exactly d * d determinants. An input is at the
   dimension d if every one of its runs with that limit is, in every group.

3. Runs
   Sample sets: round 11 with the LUCJ circuit, round 11 with the SqDRIFT circuits (both ibm_kingston, in the
   orbitals the product fixes), and round 7 with the SqDRIFT circuits (ibm_marrakesh, in the orbitals of round 7).
   Inputs, built as in the rounds and with their seeds: H the device's samples, HS strings drawn from their
   marginals, N exact samples (LUCJ) or noiseless samples (SqDRIFT), NS strings drawn from the marginals of
   those, U uniform bits (one set per group and round). Ten groups of 5,000 samples.
   Every input of every group runs at every dimension with five seeds of the diagonalization: k, the seed of the
   rounds for group k, and k + 1000 s for s = 1 to 4. The error of an input in a group at a dimension is the
   mean of the five absolute errors against FCI, in mHa.
   Read-outs next to it, with no test on them:
   (a) every input once without a limit and with seed k. This is the run of the round;
   (b) every input at every dimension with one iteration in place of five and with seed k. One iteration has
       no carry-over;
   (c) the error of a selected CI of d * d determinants, read from the curve of the problem as the rounds
       computed it.

4. Tests
   For a pair of inputs the tested dimension is the largest d of the list at which both are at the dimension.
   If there is none, there is no test. The test is the exact two-sided sign test on the ten differences of the
   group errors; a difference of exactly zero is left out.
   Primary, family-wise level 0.01 over three tests (0.0033 each): H against HS in each sample set.
   Secondary, unadjusted, at 0.01 each: H against U and H against N in each sample set.
   With ten groups the two-sided sign test gives p = 0.002 when one input is ahead in all ten groups and
   p = 0.021 when it is ahead in nine. Every test of this plan therefore rejects at ten of ten and not below.
   Control of the method, descriptive: N against NS in each sample set. These are offline samples.
   Next to every comparison: the counts, the median difference, and the ratio of the geometric means of the two
   errors with its 95% interval (Student t on the differences of the logarithms).

5. How the result is to be read
   - Rejected with the device's samples ahead: at this dimension the pipeline gets more from the device's
     samples than from the other input.
   - Rejected with the other input ahead: the reverse.
   - Not rejected: ten groups do not decide. The ratio with its interval says how large a difference they leave
     room for.
   - What the design phase showed and no test removes: under a limit the add-on's loop selects. It keeps the
     strings that had weight in its last solution and fills the batch up with new ones. An input that proposes
     more distinct strings gives it more to choose from. E38 answers what the pipeline returns at a fixed
     dimension. It does not isolate what one sampled determinant is worth; read-out (b) is the closest this plan
     comes to that.

6. The problem of round 7
   Round 7 took the orbitals as the solver returned them. Nothing fixes the orientation of its three pairs of
   orbitals of equal energy (E35). Built today, after updates of the libraries below it, the same code returns
   another orientation of two of the pairs. The jobs of round 7 stored the one-body integrals and four
   projections of the two-body integrals. Today's build is turned inside its pairs until all 150 stored numbers
   agree to 1e-8, the tolerance of round 7 itself. If they do not, nothing is analysed.

7. Checks before anything is compared; if one fails, nothing is compared
   - the product's diagonalize has the defaults of the rounds and passes max_dim on;
   - the offline files and the archived jobs are those of the two problems, by the checks of the rounds;
   - the selected-CI curve of each problem, computed again, is the stored one of its round (to 1e-8 Ha);
   - the runs without a limit return the stored energies of both rounds to 1e-8 Ha. For round 7 this also
     checks the recovered problem: in the dry run it returned the energies stored on 21 November.

What the design phase showed (--dry-run --quick: groups 0 and 1, two seeds; the numbers are in its result)
   With five iterations the inputs that are close to noise (uniform bits, the stand-in, strings from its
   marginals) are at every dimension of the list. Noiseless samples of the SqDRIFT circuits are at d = 25 and 50
   in both groups of both rounds and at d = 100 in one group of round 11 only. Exact samples of the LUCJ circuit
   hold fewer than 100 determinants and are at no dimension, so H against N has no test for the LUCJ circuit.
   With one iteration the inputs close to noise are at the dimension up to d = 150 or 200 and not above. At
   one dimension the error of one input differed between the two groups by a factor of up to 1.8, which is why
   a group error is a mean over five seeds. The errors of the pipeline under a limit were 2.4 to 31 times those
   of a selected CI of the same dimension, and the factor grew with the dimension: 2.4 to 4.7 at d = 25 and
   18 to 31 at d = 300.

Limits
   One molecule, one active space, one geometry; two devices, one round each; ten groups. The rule is one
   rule: another order of the strings can give another answer. A dimension is tested only if both inputs
   reach it, so pairs are tested at different dimensions.

Amendment 1 (29 December 2026), made before any comparison of this plan was seen
================================================================================
What happened. The analysis was started once, from the commit of this plan, on 28 December. It ran all 6,020
runs and then stopped at check 7: "the runs of round 11 without a limit do not return its stored energies"
(largest difference 0.047 Ha). As the plan demands, nothing was compared. The run printed no comparison and
wrote no file, and its runs were not kept.

The cause. On 28 December, after the analysis of round 11 and before this plan, the environment of the
experiments was refreshed together with the product's: numpy 2.4.1 to 2.4.6, scipy 1.17.0 to 1.17.1 and pyscf
2.14.0 to 2.15.1 (the package list saved before the refresh is data/e38_environment_before_refresh.txt). This
plan, its dry run and its first run used the refreshed libraries. A diagnosis that repeats only the 140 runs
without a limit, which are the runs of the rounds, and compares each with its stored run found:
   - with the refreshed libraries 131 runs agree with the stored ones to 6.2e-10 Ha and nine do not: in round
     11 the strings from the marginals of the device's LUCJ samples in three groups (0.2, 7.0 and 0.9 mHa),
     those of the exact LUCJ samples in one group (47.1 mHa, a subspace of 14 determinants in place of 4) and
     the device's SqDRIFT samples in one group (0.09 mHa); in round 7 the device's samples in one group
     (0.5 mHa) and the strings from their marginals in three (5.5, 1.0 and 0.8 mHa). In all nine the subspace
     differs: the loop took another path;
   - with the libraries from before the refresh all 140 runs return the stored energies exactly (largest
     difference 0.0 Ha), so the inputs and the problems are those of the rounds, and the code builds the
     problem of round 7 as it was, with no turn (item 6): the other orientation seen in the design phase came
     from the refreshed libraries.
The diagnosis made no run with a limit and compared no inputs with each other.

The change. The runs of this plan are made with the libraries from before the refresh, with which the runs of
the rounds are returned, and the script refuses to run with others (ROUNDS_SOFTWARE). Nothing else changes:
the rule, the dimensions, the seeds, the tests and their levels, the read-outs and the checks, with their
tolerances, are as above. Check 7 is kept as it is.

What this leaves. The dry run of the design phase was made with the refreshed libraries and stays as it is;
it carries no information about hardware. The result of this plan describes the pipeline with the libraries
named here. With other versions of these libraries single runs can come out differently, as the nine runs
above did; whether a comparison of this plan depends on that is not tested here.

Usage (from this directory, with the platform's solver package on PYTHONPATH):
    python e38_equal_dimension.py --plan               # the runs, the checks that need no device samples
    python e38_equal_dimension.py --dry-run [--quick]  # offline samples; H is the stand-in of the rounds' dry runs
    python e38_equal_dimension.py                      # the analysis of the stored device samples; runs once
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import inspect
import itertools
import json
import math
import time
from collections import Counter

import hardware_jobs as hj
import numpy as np
from common import pool_workers
from scipy.optimize import minimize
from scipy.stats import binomtest
from scipy.stats import t as student_t

from core.optimizers.chemistry import sqdrift

e36 = hj._import_script("e36_hardware_lucj_active_space")    # round 11: problem, inputs, offline files
e29, e20 = e36.e29, hj.e20                                    # round 7; require_committed_code
e12 = e29.e12                                                 # interp_err

EXPERIMENT = "e38"
STEM = "e38_equal_dimension"
DIMENSIONS = (25, 50, 100, 150, 200, 250, 300)
SEEDS = 5
SEED_STEP = 1000
ALPHA = 0.01
K = e29.K
ROUNDS = {"round 11": ("lucj", "sqdrift"), "round 7": ("sqdrift",)}
SOURCE = {"round 11": e36, "round 7": e29}
FAMILY = {"lucj": "LUCJ", "sqdrift": "SqDRIFT"}
SETS = [(name, family) for name, families in ROUNDS.items() for family in families]
PRIMARY = [("H", "HS")]
SECONDARY = [("H", "U"), ("H", "N")]
CONTROL = [("N", "NS")]
OFFLINE_ARMS = ("N", "NS", "U")
ENERGY_TOL = 1e-8                                             # Ha: the runs without a limit against the stored ones
CURVE_TOL = 1e-5                                              # mHa (1e-8 Ha): the selected-CI curve against the stored one
QUICK = {"groups": [0, 1], "seeds": 2}
DRY_NOISE = e36.DRY_NOISE
PACKAGES = ("qiskit-addon-sqd", "pyscf", "numpy", "scipy", "qiskit")
#: Amendment 1: the libraries from before the refresh of 28 December; with them the runs of rounds 7 and 11 are returned.
ROUNDS_SOFTWARE = {"qiskit-addon-sqd": "0.13.1", "pyscf": "2.14.0", "numpy": "2.4.1", "scipy": "1.17.0", "qiskit": "2.5.2"}
LIMITS = ("One molecule, one active space, one geometry; two devices, one round each; ten groups. The rule is one rule: "
          "another order of the strings can give another answer. A dimension is tested only if both inputs reach it, so "
          "pairs are tested at different dimensions. Under a limit the add-on's loop selects among the strings an input "
          "proposes; the result says what the pipeline returns at a fixed dimension.")
DESIGN = __doc__.split("\nUsage (")[0].strip()


def label(family: str, arm: str) -> str:
    return "U" if arm == "U" else f"{family}:{arm}"


def labels(name: str) -> list:
    return [f"{family}:{arm}" for family in ROUNDS[name] for arm in ("H", "HS", "N", "NS")] + ["U"]


def require_product() -> dict:
    """Stops unless the product's diagonalize has the defaults of the rounds and passes the add-on's limit on."""
    facts = e29.require_product()
    source = inspect.getsource(sqdrift.diagonalize)
    facts["limit_passed_on"] = "max_dim" in inspect.signature(sqdrift.diagonalize).parameters and "max_dim=max_dim" in source
    if not facts["limit_passed_on"]:
        raise SystemExit("refused: the product's sqdrift.diagonalize does not pass max_dim to the add-on")
    return facts


# --------------------------------------------------------------------------- the problem of round 7


def turn(pair: tuple, angle: float, mirror: bool, n: int) -> np.ndarray:
    u = np.eye(n)
    c, s = math.cos(angle), math.sin(angle)
    i, j = pair
    u[np.ix_([i, j], [i, j])] = [[c, -s], [s, c]]
    if mirror:
        u[:, j] *= -1
    return u


def round7_problem() -> tuple:
    """(problem, how): the problem of round 7. Today's build, turned inside its pairs of orbitals of equal energy
    until its integrals have the signature that the jobs of round 7 stored. Stops if they cannot be made to agree."""
    problem, _ = e29.the_problem()
    stored = hj.load_manifest(e29.EXPERIMENT)["jobs"][0]["problem"]

    def distance(signature: dict) -> float:
        flat = lambda s: np.array([s["hf_energy"], s["fci_energy"], *s["h1e"], *s["h2e_projections"]])  # noqa: E731
        return float(np.abs(flat(signature) - flat(stored)).max())

    before = distance(e29.problem_signature(problem))
    numbers = 2 + len(stored["h1e"]) + len(stored["h2e_projections"])
    if e29.same_problem(e29.problem_signature(problem), stored):
        return problem, {"turned": False, "numbers_compared": numbers, "largest_difference": before}
    n = problem.norb
    h1, h2 = np.asarray(problem.h1e), np.asarray(problem.h2e)
    t1, t2 = np.array(stored["h1e"]).reshape(n, n), np.array(stored["h2e_projections"])
    rng = np.random.default_rng(29)                           # the projections of e29.problem_signature
    weights = [rng.standard_normal(h2.shape) for _ in t2]

    def one_body(u: np.ndarray) -> np.ndarray:
        return (u.T @ h1 @ u - t1).ravel()

    def two_body(u: np.ndarray) -> np.ndarray:
        turned = np.einsum("pqrs,pa,qb,rc,sd->abcd", h2, u, u, u, u, optimize=True)
        return np.array([float((turned * w).sum()) for w in weights]) - t2

    diagonal = np.diag(h1)
    pairs = [(i, i + 1) for i in range(n - 1) if abs(diagonal[i] - diagonal[i + 1]) < 1e-6]
    outside = lambda p: [q for q in range(n) if q not in p]   # noqa: E731
    seen = [p for p in pairs if np.abs(h1[np.ix_(p, outside(p))]).max() > 1e-6]   # pairs the one-body integrals see
    unseen = [p for p in pairs if p not in seen]
    singles, sets = {i for i in range(n) if all(i not in p for p in pairs)}, []
    while singles:                                            # single orbitals joined by one-body elements share a sign
        group, frontier = {min(singles)}, [min(singles)]
        while frontier:
            i = frontier.pop()
            for j in sorted(singles - group):
                if abs(h1[i, j]) > 1e-6:
                    group.add(j)
                    frontier.append(j)
        sets.append(sorted(group))
        singles -= group
    # the first seen pair is the frame; the one-body integrals fix the others, the projections the unseen pairs
    fixed, u = [], np.eye(n)
    for pair in seen[1:]:
        _, angle, mirror = min((float(np.abs(one_body(u @ turn(pair, a, m, n))).max()), a, m)
                               for a in np.linspace(0, 2 * math.pi, 7200, endpoint=False) for m in (False, True))
        fixed.append((pair, angle, mirror))
        u = u @ turn(pair, angle, mirror, n)
    best = (math.inf, None, None)
    for signs in itertools.product([1.0, -1.0], repeat=len(sets)):
        sign = np.eye(n)
        for group, value in zip(sets, signs):
            sign[group, group] = value
        base, found = sign @ u, []
        for pair in unseen:
            _, angle, mirror = min((float(np.abs(two_body(base @ turn(pair, a, m, n))).max()), a, m)
                                   for a in np.linspace(0, 2 * math.pi, 720, endpoint=False) for m in (False, True))
            found.append((pair, angle, mirror))
            base = base @ turn(pair, angle, mirror, n)
        score = float(np.abs(two_body(base)).max())
        if score < best[0]:
            best = (score, sign, found)
    _, sign, found = best
    turns = fixed + found

    def matrix(angles) -> np.ndarray:
        out = sign.copy()
        for (pair, _, mirror), angle in zip(turns, angles):
            out = out @ turn(pair, angle, mirror, n)
        return out

    fit = minimize(lambda x: float((one_body(matrix(x)) ** 2).sum() + (two_body(matrix(x)) ** 2).sum()),
                   [angle for _, angle, _ in turns], method="Nelder-Mead",
                   options={"xatol": 1e-13, "fatol": 1e-26, "maxiter": 4000})
    u = matrix(fit.x)
    recovered = dataclasses.replace(problem, h1e=u.T @ h1 @ u,
                                    h2e=np.einsum("pqrs,pa,qb,rc,sd->abcd", h2, u, u, u, u, optimize=True))
    after = distance(e29.problem_signature(recovered))
    if not e29.same_problem(e29.problem_signature(recovered), stored):
        raise SystemExit(f"refused: the problem of round 7 could not be recovered from its stored integrals "
                         f"(largest difference {after:.2e}, allowed {e29.SIGNATURE_TOL})")
    return recovered, {"turned": True, "numbers_compared": numbers, "largest_difference_before": before,
                       "largest_difference": after, "pairs_of_equal_energy": [list(p) for p in pairs],
                       "frame": list(seen[0]),
                       "turns_degrees": {str(list(pair)): float(np.degrees(angle) % 360.0)
                                         for (pair, _, _), angle in zip(turns, fit.x)},
                       "mirrored": [list(pair) for pair, _, mirror in turns if mirror],
                       "signs_of_single_orbitals": {str(group): float(sign[group[0], group[0]]) for group in sets}}


# --------------------------------------------------------------------------- samples


def offline() -> dict:
    """Problems and offline samples of both rounds, with the checks of the rounds. Reads no device sample."""
    p11, _ = e36.the_problem()
    s11 = e29.problem_signature(p11)
    exact, sims11 = e36.load_offline(list(range(K)), s11)
    p7, how = round7_problem()
    s7 = e29.problem_signature(p7)
    sims7 = e29.load_sim(list(range(K)), s7)
    return {"round 11": {"problem": p11, "signature": s11, "exact": exact, "sims": sims11,
                         "noiseless": e36.offline_counts(exact, sims11, list(range(K)))},
            "round 7": {"problem": p7, "signature": s7, "sims": sims7, "how": how,
                        "noiseless": {"sqdrift": {k: sims7[k]["counts"] for k in range(K)}}}}


def stored_jobs(module) -> list:
    return [(entry, hj.read_archive(hj.OUT / "raw" / entry["archive"])) for entry in hj.load_manifest(module.EXPERIMENT)["jobs"]]


def pooled(record: dict, at: int) -> dict:
    """The outcomes of the 50 circuits of one group of a SqDRIFT job."""
    combined = Counter()
    for pub in record["counts"][e29.CIRCUITS * at:e29.CIRCUITS * (at + 1)]:
        combined.update(pub[0])
    return dict(combined)


def device_samples(data: dict) -> dict:
    """{round: {family: {group: {outcome: count}}}} from the archived jobs, with the checks of the rounds' analyses."""
    out = {"round 11": {"lucj": {}, "sqdrift": {}}, "round 7": {"sqdrift": {}}}
    r11, r7 = data["round 11"], data["round 7"]
    jobs11 = stored_jobs(e36)
    for j, (entry, record) in enumerate(jobs11):
        groups = list(range(K)) if j == 0 else e29.JOB_GROUPS[j - 1]
        pubs = (K if j == 0 else e29.CIRCUITS * len(groups)) + 2
        if (entry.get("kind") != e36.KINDS[j] or entry["groups"] != groups or len(record["counts"]) != pubs
                or entry["device"] != jobs11[0][0]["device"] or not e29.same_problem(entry["problem"], r11["signature"])):
            raise SystemExit(f"refused: job {entry['job_id']} is not job {j} of round 11 and its problem")
        if j == 0:
            if not e36.same_circuit(entry["lucj_circuit"], r11["exact"]["circuit"]):
                raise SystemExit(f"refused: the LUCJ circuit of job {entry['job_id']} is not the one of the exact samples")
            out["round 11"]["lucj"] = {k: dict(record["counts"][k][0]) for k in groups}
            continue
        for at, k in enumerate(groups):
            if entry["as_built"][str(k)] != r11["sims"][k]["as_built"]:
                raise SystemExit(f"refused: the circuits of group {k} of job {entry['job_id']} differ from the simulated ones")
            out["round 11"]["sqdrift"][k] = pooled(record, at)
    for j, (entry, record) in enumerate(stored_jobs(e29)):
        groups = e29.JOB_GROUPS[j]
        if (entry.get("kind") != e29.KINDS[j] or entry["groups"] != groups or entry["device"] != e29.DEVICE
                or len(record["counts"]) != e29.CIRCUITS * len(groups) + 2
                or not e29.same_problem(entry["problem"], r7["signature"])):
            raise SystemExit(f"refused: job {entry['job_id']} is not job {j} of round 7 and its problem")
        for at, k in enumerate(groups):
            if entry["as_built"][str(k)] != r7["sims"][k]["as_built"]:
                raise SystemExit(f"refused: the circuits of group {k} of job {entry['job_id']} differ from the simulated ones")
            out["round 7"]["sqdrift"][k] = pooled(record, at)
    return out


def stand_in(data: dict, groups: list, q: float) -> dict:
    """In place of device samples: the offline samples with a share q replaced by uniform bitstrings."""
    r11, r7 = data["round 11"]["noiseless"], data["round 7"]["noiseless"]
    return {"round 11": {family: {k: e36.stand_in_counts(r11[family][k], q, index, k) for k in groups}
                         for index, family in enumerate(e36.FAMILIES)},
            "round 7": {"sqdrift": {k: e29.stand_in_counts(r7["sqdrift"][k], q, k) for k in groups}}}


def inputs_of(data: dict, device: dict, groups: list) -> dict:
    """{round: {input: {group: counts}}}: the inputs of the rounds, built by the rounds' own functions."""
    out = {name: {which: {} for which in labels(name)} for name in ROUNDS}
    for k in groups:
        for index, family in enumerate(e36.FAMILIES):
            arms = e36.family_inputs(index, device["round 11"][family][k], data["round 11"]["noiseless"][family][k], k)
            for arm, counts in arms.items():
                out["round 11"][label(family, arm)][k] = counts
        out["round 11"]["U"][k] = e36.uniform_counts(k)
        for arm, counts in e29.arm_inputs(device["round 7"]["sqdrift"][k], data["round 7"]["noiseless"]["sqdrift"][k], k).items():
            out["round 7"][label("sqdrift", arm)][k] = counts
    return out


# --------------------------------------------------------------------------- runs


def cell(args) -> dict:
    """One run of the product's diagonalize. args: (problem, round, input, group, counts, d or None, seed, iterations)."""
    problem, name, which, k, counts, d, seed, iterations = args
    started = time.monotonic()
    out = sqdrift.diagonalize(problem, counts, seed=seed, max_dim=d, max_iterations=iterations)
    return {"round": name, "input": which, "group": k, "d": d, "seed": seed, "iterations": iterations,
            "energy": out["energy"], "error_mha": abs(1000.0 * (out["energy"] - problem.fci_energy)),
            "dimension": out["subspace_dimension"], "ran": len(out["iterations"]),
            "seconds": round(time.monotonic() - started, 1)}


def run_all(data: dict, inputs: dict, groups: list, seeds: int) -> tuple:
    """(rows, curves): every run of the plan and the selected-CI curve of each problem."""
    default = e29.DEFAULTS["max_iterations"]
    tasks = []
    for name in ROUNDS:
        problem = data[name]["problem"]
        for which, by_group in inputs[name].items():
            for k in groups:
                tasks.append((problem, name, which, k, by_group[k], None, k, default))
                for d in DIMENSIONS:
                    tasks += [(problem, name, which, k, by_group[k], d, k + SEED_STEP * s, default) for s in range(seeds)]
                    tasks.append((problem, name, which, k, by_group[k], d, k, 1))
    tasks.sort(key=lambda task: -(task[5] or 1000) * task[7])                 # the long runs first
    rows, started = [], time.time()
    with e29.spawn_pool(min(pool_workers(), len(tasks))) as pool:
        curves = {name: [pool.submit(e29.sci_cell, (data[name]["problem"], cut)) for cut in e29.SCI_CUTOFFS] for name in ROUNDS}
        for row in pool.map(cell, tasks):
            rows.append(row)
            if len(rows) % 250 == 0 or len(rows) == len(tasks):
                print(f"  {len(rows)} of {len(tasks)} runs, {time.time() - started:.0f} s", flush=True)
        curves = {name: [future.result() for future in futures] for name, futures in curves.items()}
    return rows, curves


# --------------------------------------------------------------------------- analysis (the same for device and dry run)


def spread(values) -> dict:
    return {"mean": float(np.mean(values)), "min": float(min(values)), "max": float(max(values))}


def sign_test(first: list, second: list, level) -> dict:
    """Exact two-sided sign test on first_k - second_k, zeros left out, and the ratio of the geometric means."""
    a, b = np.asarray(first, float), np.asarray(second, float)
    diff = a - b
    smaller, larger = int((diff < 0).sum()), int((diff > 0).sum())
    p = float(binomtest(smaller, smaller + larger, 0.5, alternative="two-sided").pvalue) if smaller + larger else None
    out = {"groups": len(diff), "first_smaller": smaller, "first_larger": larger, "zero": len(diff) - smaller - larger,
           "median_difference_mha": float(np.median(diff)), "p": p,
           "method": "exact two-sided sign test (scipy.stats.binomtest), zero differences left out"}
    if level is not None:
        out.update(level=level, rejects=bool(p is not None and p <= level))
    if len(diff) > 1 and (a > 0).all() and (b > 0).all():
        logs = np.log(a / b)
        half = float(student_t.ppf(0.975, len(logs) - 1) * logs.std(ddof=1) / math.sqrt(len(logs)))
        out.update(ratio_of_geometric_means=float(np.exp(logs.mean())),
                   ratio_ci95=[float(np.exp(logs.mean() - half)), float(np.exp(logs.mean() + half))])
    return out


def summarise(rows: list, curves: dict, groups: list, compared: tuple) -> dict:
    """The tables and the comparisons of the plan. compared: the arms whose runs without a limit are checked."""
    default = e29.DEFAULTS["max_iterations"]
    index = {}
    for r in rows:
        index.setdefault((r["round"], r["input"], r["d"], r["iterations"]), {}).setdefault(r["group"], []).append(r)

    def groups_at(name, which, d, iterations=default) -> int:
        return sum(all(r["dimension"] == d * d for r in index[(name, which, d, iterations)][k]) for k in groups)

    def errors(name, which, d, iterations=default) -> list:
        return [float(np.mean([r["error_mha"] for r in index[(name, which, d, iterations)][k]])) for k in groups]

    table = {}
    for name in ROUNDS:
        for which in labels(name):
            free = [index[(name, which, None, default)][k][0] for k in groups]
            by_dimension = {}
            for d in DIMENSIONS:
                runs = [r for k in groups for r in index[(name, which, d, default)][k]]
                by_dimension[str(d)] = {
                    "groups_at_the_dimension": groups_at(name, which, d), "error_mha": spread(errors(name, which, d)),
                    "smallest_dimension_returned": min(r["dimension"] for r in runs),
                    "one_iteration": {"groups_at_the_dimension": groups_at(name, which, d, 1),
                                      "error_mha": spread(errors(name, which, d, 1))}}
            table[f"{name}, {which}"] = {
                "no_limit": {"error_mha": spread([r["error_mha"] for r in free]),
                             "dimension": spread([r["dimension"] for r in free])},
                "by_dimension": by_dimension}

    def comparison(name, family, a, b, level, role) -> dict:
        first, second = label(family, a), label(family, b)
        reached = [d for d in DIMENSIONS if groups_at(name, first, d) == groups_at(name, second, d) == len(groups)]
        out = {"sample_set": f"{name}, {FAMILY[family]}", "first": a, "second": b, "role": role,
               "dimensions_reached_by_both": reached}
        if not reached:
            return {**out, "tested_d": None, "p": None, "rejects": False,
                    "method": "no test: both inputs are at no dimension of the list in all groups"}
        d = max(reached)
        one = groups_at(name, first, d, 1) == groups_at(name, second, d, 1) == len(groups)
        return {**out, "tested_d": d, "tested_dimension": d * d,
                "selected_ci_error_mha": e12.interp_err(curves[name], d * d),
                "first_error_mha": spread(errors(name, first, d)), "second_error_mha": spread(errors(name, second, d)),
                **sign_test(errors(name, first, d), errors(name, second, d), level),
                "one_iteration": sign_test(errors(name, first, d, 1), errors(name, second, d, 1), None) if one else None,
                "descriptive_by_dimension": [{"d": x, **{key: value for key, value in
                                                       sign_test(errors(name, first, x), errors(name, second, x), None).items()
                                                       if key != "method"}} for x in reached]}

    comparisons = {
        "primary": [comparison(name, family, a, b, ALPHA / len(SETS), "primary") for name, family in SETS for a, b in PRIMARY],
        "secondary": [comparison(name, family, a, b, ALPHA, "secondary, unadjusted") for a, b in SECONDARY for name, family in SETS],
        "control": [comparison(name, family, a, b, None, "descriptive: offline samples") for name, family in SETS for a, b in CONTROL]}

    checks = {}
    for name, module in SOURCE.items():
        tag = hj.load_manifest(module.EXPERIMENT)["jobs"][-1]["tag"]
        stored = json.loads((hj.OUT / f"{module.STEM}_{tag}.json").read_text())
        energy = {(r["arm"] if ":" in r["arm"] or r["arm"] == "U" else f"sqdrift:{r['arm']}", r["group"]): r["energy"]
                  for r in stored["rows"]}
        mine = {(which, k): index[(name, which, None, default)][k][0]["energy"] for which in labels(name) for k in groups
                if which.split(":")[-1] in compared}
        curve, old = curves[name], stored["descriptive"]["selected_ci_curve"]
        checks[name] = {
            "runs_without_a_limit_compared": len(mine), "inputs_compared": sorted({which for which, _ in mine}),
            "largest_energy_difference_ha": max(abs(value - energy[key]) for key, value in mine.items()),
            "selected_ci_dimensions_agree": [c["dim"] for c in curve] == [c["dim"] for c in old],
            "selected_ci_largest_difference_mha": max(abs(c["err"] - o["err"]) for c, o in zip(curve, old))}
    selected = {name: {str(d): e12.interp_err(curves[name], d * d) for d in DIMENSIONS} for name in ROUNDS}
    return {"alpha": ALPHA, "groups": groups, "dimensions": list(DIMENSIONS), "comparisons": comparisons, "inputs": table,
            "selected_ci_error_mha": selected, "selected_ci_curve": curves, "checks": checks, "limits": LIMITS}


def refuse_failed_checks(checks: dict) -> None:
    """The conditions of the plan: the selected-CI curve and the runs without a limit are the stored ones of each round."""
    for name, check in checks.items():
        if not check["selected_ci_dimensions_agree"] or check["selected_ci_largest_difference_mha"] > CURVE_TOL:
            raise SystemExit(f"refused: the selected-CI curve of {name} is not the stored one: {json.dumps(check)}")
        if check["largest_energy_difference_ha"] > ENERGY_TOL:
            raise SystemExit(f"refused: the runs of {name} without a limit do not return its stored energies: "
                             + json.dumps(check))


def report(title: str, result: dict) -> None:
    print(f"\nE38, {title}")
    for name, check in result["checks"].items():
        print(f"  check, {name}: {check['runs_without_a_limit_compared']} runs without a limit against the stored ones, "
              f"largest difference {check['largest_energy_difference_ha']:.2e} Ha; selected-CI curve: largest difference "
              f"{check['selected_ci_largest_difference_mha']:.2e} mHa")
    print("  mean error in mHa over the groups (groups at the dimension, if not all); last column: no limit")
    print(f"  {'input':26s}" + "".join(f"{'d=' + str(d):>14s}" for d in DIMENSIONS) + f"{'no limit':>20s}")
    for key, entry in result["inputs"].items():
        cells = []
        for d in DIMENSIONS:
            at = entry["by_dimension"][str(d)]
            note = "" if at["groups_at_the_dimension"] == len(result["groups"]) else f" ({at['groups_at_the_dimension']})"
            cells.append(f"{at['error_mha']['mean']:.1f}{note}")
        free = entry["no_limit"]
        print(f"  {key:26s}" + "".join(f"{c:>14s}" for c in cells)
              + f"{free['error_mha']['mean']:9.1f} at {100 * free['dimension']['mean'] / e29.FULL:4.1f}%")
    for name in ROUNDS:
        print(f"  {name + ', selected CI':26s}" + "".join(
            f"{'-' if result['selected_ci_error_mha'][name][str(d)] is None else format(result['selected_ci_error_mha'][name][str(d)], '.1f'):>14s}"
            for d in DIMENSIONS))
    for role, rows in result["comparisons"].items():
        for c in rows:
            head = f"  {role}: {c['sample_set']}, {c['first']} against {c['second']}"
            if c["tested_d"] is None:
                print(f"{head}: no test, no dimension is reached by both")
                continue
            ratio = (f", ratio {c['ratio_of_geometric_means']:.2f} ({c['ratio_ci95'][0]:.2f} to {c['ratio_ci95'][1]:.2f})"
                     if "ratio_of_geometric_means" in c else "")
            verdict = "" if "rejects" not in c else (", rejects" if c["rejects"] else ", does not reject")
            one = c["one_iteration"]
            print(f"{head} at d = {c['tested_d']}: {c['first_error_mha']['mean']:.1f} against {c['second_error_mha']['mean']:.1f} "
                  f"mHa, smaller in {c['first_smaller']} and larger in {c['first_larger']}, p = {c['p']:.4f}{verdict}{ratio}; "
                  f"one iteration: " + ("not at the dimension" if one is None else f"{one['first_smaller']} / {one['first_larger']}"))


def software() -> dict:
    return {name: importlib.metadata.version(name) for name in PACKAGES}


def require_software() -> dict:
    """Stops unless the libraries are those that return the stored runs of rounds 7 and 11 (amendment 1)."""
    found = software()
    if found != ROUNDS_SOFTWARE:
        raise SystemExit(f"refused: the libraries are {json.dumps(found)}; the runs of rounds 7 and 11 are returned with "
                         f"{json.dumps(ROUNDS_SOFTWARE)} (amendment 1)")
    return found


def problems(data: dict) -> dict:
    return {"round 11": "E36: the orbitals the product fixes; built by e36.the_problem()",
            "round 7": {"note": "E29: the orbitals of round 7, recovered from the integrals its jobs stored",
                        **data["round 7"]["how"]}}


# --------------------------------------------------------------------------- modes


def plan() -> None:
    data = offline()
    runs = sum(len(labels(name)) for name in ROUNDS) * K * (1 + len(DIMENSIONS) * (SEEDS + 1))
    print(DESIGN)
    print(f"\nE38: {runs} runs of the product's diagonalize and {2 * len(e29.SCI_CUTOFFS)} of the selected CI; no job is sent")
    print(f"  product: {json.dumps(require_product())}")
    print(f"  software: {json.dumps(software())}; that of the rounds: {software() == ROUNDS_SOFTWARE}")
    print(f"  the problem of round 7: {json.dumps(data['round 7']['how'])}")
    for module in (e36, e29):
        entries = hj.load_manifest(module.EXPERIMENT)["jobs"]
        print(f"  {module.EXPERIMENT}: {len(entries)} archived jobs listed, not read: {[entry['archive'] for entry in entries]}")
    done = hj.OUT / f"{STEM}.json"
    print(f"  result: results/{done.name} {'exists' if done.exists() else 'does not exist yet'}")


def dry_run(args) -> None:
    require_software()
    started = time.time()
    groups, seeds = (QUICK["groups"], QUICK["seeds"]) if args.quick else (list(range(K)), SEEDS)
    data = offline()
    inputs = inputs_of(data, stand_in(data, groups, DRY_NOISE), groups)
    rows, curves = run_all(data, inputs, groups, seeds)
    result = summarise(rows, curves, groups, OFFLINE_ARMS)
    refuse_failed_checks(result["checks"])
    execution = f"no device sample is read: H is the offline samples with a share {DRY_NOISE} replaced by uniform bitstrings"
    report(f"dry run ({execution}; groups {groups}, {seeds} seeds)", result)
    hj.save_result(STEM + ("_quick" if args.quick else "") + "_dryrun", {
        "design": DESIGN, "execution": execution,
        "note": "dry run: it validates the pipeline and the analysis and carries no information about hardware",
        "quick": f"groups {groups} and {seeds} seeds per run in place of {K} groups and {SEEDS} seeds" if args.quick else None,
        "seeds": seeds, "product": require_product(), "software": software(), "problems": problems(data),
        "runs": len(rows), **result, "wall_s": round(time.time() - started, 1)})


def analyse() -> None:
    if (hj.OUT / f"{STEM}.json").exists():
        print(f"E38: the result {STEM}.json exists and is not replaced")
        return
    require_software()
    e20.require_committed_code()
    started = time.time()
    groups = list(range(K))
    data = offline()
    inputs = inputs_of(data, device_samples(data), groups)
    rows, curves = run_all(data, inputs, groups, SEEDS)
    result = summarise(rows, curves, groups, ("H", "HS") + OFFLINE_ARMS)
    refuse_failed_checks(result["checks"])
    report("the stored device samples of rounds 7 and 11", result)
    archive = hj.write_archive(hj.OUT / "raw" / f"{EXPERIMENT}_runs.json.gz", {"experiment": EXPERIMENT, "rows": rows})
    hj.save_result(STEM, {
        "design": DESIGN, "execution": "the stored device samples of rounds 7 (ibm_marrakesh) and 11 (ibm_kingston); no job",
        "seeds": SEEDS, "product": require_product(), "software": software(), "problems": problems(data),
        "runs": len(rows), "runs_archive": archive.name, **result, "wall_s": round(time.time() - started, 1)})


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", action="store_true", help="the runs and the checks that need no device samples")
    p.add_argument("--dry-run", action="store_true", help="offline samples only; H is the stand-in of the rounds' dry runs")
    p.add_argument("--quick", action="store_true", help="with --dry-run: groups 0 and 1, two seeds")
    args = p.parse_args(argv)
    if args.quick and not args.dry_run:
        p.error("--quick belongs to --dry-run")
    require_product()
    if args.plan:
        plan()
    elif args.dry_run:
        dry_run(args)
    else:
        analyse()


if __name__ == "__main__":
    main()
