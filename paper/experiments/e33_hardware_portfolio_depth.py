"""E33 - Portfolio QAOA on IBM hardware from 8 to 24 assets, with one layer and with two. Hardware round 9.

Analysis plan fixed before the submission.

Questions
 1. Round 3 (E22, ibm_marrakesh) found that the product's rule returned better selections from the
    device samples of the trained circuit than from the device samples of its null circuits, at 8,
    12 and 16 assets with two layers (213, 465 and 827 two-qubit gates). Does that hold on a second
    device?
 2. Up to which size does it hold? 20 and 24 assets are new. 24 qubits is the product's limit for
    a circuit that runs on a device.
 3. A circuit with one layer has half the gates and a weaker exact state. Does it give the better
    result on the device at some size?

What is run
 - Sizes: 8, 12, 16, 20 and 24 assets. Ten instances per size from the generator of E19 with the
   seeds 1000 + 100 (n // 4) + i, i = 10..19. At 8, 12 and 16 assets these are the instances of
   E21 and E22.
 - Two circuits per instance: the product's ansatz with its measurements (QAOAAnsatz of the
   product's Hamiltonian, measure_all) with one layer and with two layers. Each is transpiled once
   for the device with free angles (optimisation level 3, the best of eight seeds by two-qubit
   gate count) and bound seven ways, as in E22. On the device every angle is a virtual Z rotation,
   so the seven bindings of a circuit run the same physical gate sequence:
     qaoa        the angles trained by seeds 0..4                        (5 bindings)
     null_gamma  every gamma = 0, the betas of seed 0            exact output uniform
     null_beta   every beta = 0, the gammas of seed 0            exact output uniform
 - Angles: trained beforehand by the product's simulator path with its defaults (15 iterations of
   100 shots), by --train, and stored with the exact values of every binding in
   results/e33_trained.json. That file is committed before the first submission and a job records
   its checksum. Two layers use the seed rule of E21 at every size, and --train stops unless every
   run at 8, 12 and 16 assets equals its E21 record. One layer: point_seed(33, 0, n, instance, rep).
 - Shots: 4 000 per binding. One job per size: 20 circuits x 7 bindings x 4 000 = 560 000 shots.
   Sampler settings of hardware_jobs.submit (XY4 dynamical decoupling, gate twirling).
 - Device: one device for all five jobs, and not ibm_marrakesh. Of the other devices of the plan
   with at least 24 qubits it is the one with the smallest median two-qubit error in its reported
   calibration data when the first job is submitted (--devices prints them).
 - Order: the job of 8 assets first. A larger size is submitted only after every smaller one has
   finished, and only if the job of 8 assets recorded at most 1.5 times its estimated QPU seconds.

Amendment of 26 December 2026, made after the jobs of 8, 12 and 16 assets had run and before any
count of this experiment was fetched or read. The job of 20 assets could not be sent. A transpiled
circuit carries a global phase that is a symbolic expression in its angles, and for the circuits
with two layers at 20 and 24 assets this expression is longer than the 65 535 bytes that the
circuit format of the service allows for it. The error was raised while the request was encoded;
no job was created. From the job of 20 assets on, prepare() sets the global phase of every
transpiled circuit to zero. A global phase does not change the probability of any measurement
outcome. The gates of the circuits, the bindings, the shots and the analysis are unchanged. The
three earlier jobs ran with their global phases.

Benchmark. The minimum over all 2^n selections of the product's QUBO, by the product's enumeration
(core.portfolio_benchmark.enumerate_costs). The product offers its exact benchmark up to 20 assets
and every returned selection is checked against it there. At 24 assets the same enumeration is
called from here.

Outcomes, per binding
 gap    g = (c - c_min) / (c_mean - c_min) of the selection that the product's rule returns
        (qaoa_circuit._select_sample: the cheapest sampled selection). 0 at the optimum, 1 for the
        average selection. On batches of 200 shots as in E22: the shots of a binding, sorted by
        outcome, are permuted with a fixed seed and cut into 20 disjoint batches; the binding's
        value is the mean over its batches. Also on all 4 000 shots.
 ratio  (c_mean - mean cost of the sampled selections) / (c_mean - c_min). 0 for uniform bits, 1
        if every sample is an optimum.

Hypotheses. A cell is a size with a number of layers: ten cells. Every test is a Wilcoxon
signed-rank test over the ten instances of a cell, two-sided, with scipy's default method. With
ten instances its smallest p-value is 2 / 1024.
 H1 (primary; the product's rule). Per instance, the mean batch gap of the five qaoa bindings
    against the mean batch gap of the two nulls. Ten comparisons, threshold 0.05 / 10.
 H2 (secondary; the signal in the samples). Per instance, the mean ratio of the five qaoa bindings
    against the mean ratio of the two nulls. Ten comparisons, threshold 0.05 / 10.
 H3 (secondary; one layer against two). Per instance, the mean batch gap of the qaoa bindings with
    one layer against that with two layers. Five comparisons, threshold 0.05 / 5. The two circuits
    of an instance run in the same job, each on the qubits the transpiler chose for it.

Described, not tested
 - per cell, against the number of two-qubit gates: the retained fraction
   (ratio_qaoa - ratio_null) / ratio_exact, where ratio_exact is the exact ratio of the trained
   states, and the same for the probability of an optimum,
   (p_qaoa - p_null) / (p_exact - p_uniform); both with a bootstrap interval over instances;
 - the gap on batches and on all shots for qaoa and for the nulls, next to its exact expectation
   for uniform sampling and for sampling the trained state without error; the share of batches
   that return an optimum;
 - whether the nulls differ from uniform sampling (their ratio against 0) and from each other;
 - the simulator record of the training runs: the selection the product returned from its own 200
   samples, at each size and number of layers;
 - per circuit: two-qubit gates, depth, physical qubits, reported errors, calibration date; QPU
   seconds per job, estimated and recorded;
 - for the cells of round 3 (two layers at 8, 12 and 16 assets): its values next to these.

What this round cannot show. An advantage over classical computing: the benchmark of every
instance is an enumeration that takes seconds. The comparison is between the device samples of a
trained circuit and the device samples of its nulls.

Exact state. The cost operator is diagonal, so the state of a binding is computed directly: the
uniform superposition, then per layer the phases exp(-i gamma c) on the enumerated costs c and the
rotation exp(-i beta X) on every qubit. --dry-run --quick compares these probabilities with the
simulated circuit (Statevector) at 8 and 12 assets, and --train compares the probability of an
optimum with the E21 record for every run at 8, 12 and 16 assets with two layers.

Batches are subsets of one run of a binding, not separate jobs of 200 shots: the comparison
assumes that the device's distribution is stable over a job.

No run is excluded. A job that ends in an error is submitted once more and both are listed. Raw
counts are archived before any analysis, and the result of a job is never replaced.

Usage
  e33_hardware_portfolio_depth.py --plan      offline: gate counts on packaged device models, shots,
                                              QPU-seconds estimate, the simulator record if trained
  e33_hardware_portfolio_depth.py --train     simulator: train the angles, compute the exact values,
                                              write results/e33_trained.json (refused once a job exists)
  e33_hardware_portfolio_depth.py --dry-run [--noise P] [--quick]
        all sizes: samples drawn from the exact state of every stored binding; with --noise each
        shot is replaced by uniform bits with probability 1 - (1 - P)^G, G the two-qubit gates of
        the circuit on the packaged model. This is white noise, not a device model.
        --quick: 8 and 12 assets, two harness instances, trained here, circuits simulated on Aer
        (P: depolarising error of every two-qubit gate), exact state checked against Statevector.
  e33_hardware_portfolio_depth.py --devices   the devices of the plan and the one the rule selects
  e33_hardware_portfolio_depth.py --status    device, account usage, jobs
  e33_hardware_portfolio_depth.py --submit --size N     submit the job of N assets
  e33_hardware_portfolio_depth.py --collect   archive the counts of finished jobs, then analyse them
  e33_hardware_portfolio_depth.py --analyse   analyse archived counts that have no result yet
  e33_hardware_portfolio_depth.py --summary   the ten cells of all analysed jobs in one table
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import hardware_jobs as hj
import numpy as np
from common import RESULTS, mean_ci, point_seed, pool_workers, provenance, save
from scipy.stats import wilcoxon

e19 = hj._import_script("e19_portfolio")                 # instances
e20 = hj.e20                                             # defaults, guards
e22 = hj._import_script("e22_hardware_portfolio_qaoa")   # the E21 record check

EXPERIMENT = "e33"
STEM = "e33_hardware_portfolio_depth"
SIZES = [8, 12, 16, 20, 24]
DEPTHS = [1, 2]
INSTANCES = list(range(10, 20))
HARNESS = [90, 91]
SEEDS = 5
SHOTS = 4_000
BATCH = 200
BOOT = 2000
H1_THRESHOLD = 0.05 / 10
H2_THRESHOLD = 0.05 / 10
H3_THRESHOLD = 0.05 / 5
TRANSPILER_SEEDS = range(8)
MAX_JOB_SECONDS = 600
FIRST_JOB_FACTOR = 1.5
ROUND_3_DEVICE = "ibm_marrakesh"
ROUND_3_SIZES = [8, 12, 16]
D = e20.DEFAULTS["qaoa"]
TRAINED = RESULTS / "e33_trained.json"
DESIGN = __doc__.split("\nUsage\n")[0].strip()


# --------------------------------------------------------------------------- the problem, its benchmark and its exact state

_PROBLEM: dict = {}


def problem(n: int, instance: int) -> dict:
    """The product's QUBO of an instance and the cost of every selection (asset i is bit i of the index)."""
    if (n, instance) not in _PROBLEM:
        import core.optimizers.quantum.ibm.qaoa_circuit as qaoa
        from core.portfolio_benchmark import enumerate_costs

        prices = e19.make_prices(n, 1000 + 100 * (n // 4) + instance)
        linear, quadratic, _ = qaoa._build_qubo(prices, D["risk_aversion"])
        cost = enumerate_costs(linear, quadratic)
        lo, order = float(cost.min()), np.argsort(cost, kind="stable")
        _PROBLEM.clear()                                 # one instance at a time: 134 MB of costs at 24 assets
        _PROBLEM[(n, instance)] = {"prices": prices, "linear": linear, "quadratic": quadratic, "cost": cost, "lo": lo,
                                   "mean": float(cost.mean()), "tol": 1e-9 * max(1.0, abs(lo)), "order": order,
                                   "sorted": cost[order]}
    return _PROBLEM[(n, instance)]


def ansatz(n: int, instance: int, depth: int):
    """The circuit the product samples, with `depth` layers."""
    import core.optimizers.quantum.ibm.qaoa_circuit as qaoa
    from qiskit.circuit.library import QAOAAnsatz

    p = problem(n, instance)
    circuit = QAOAAnsatz(cost_operator=qaoa._build_hamiltonian(p["linear"], p["quadratic"], n), reps=depth)
    circuit.measure_all()
    return circuit


def names(depth: int) -> list:
    """Parameter names of the ansatz in its own order."""
    return [f"β[{k}]" for k in range(depth)] + [f"γ[{k}]" for k in range(depth)]


def score(p: dict, key: int) -> dict:
    """Where a selection stands among all 2^n: the definitions of e19.score."""
    c = float(p["cost"][key])
    return {"gap": (c - p["lo"]) / (p["mean"] - p["lo"]), "optimal": bool(c <= p["lo"] + p["tol"]),
            "rank_pct": 100.0 * float(np.searchsorted(p["sorted"], c - p["tol"], side="left")) / len(p["cost"])}


def expected_min_gap(p: dict, samples: int, prob=None) -> float:
    """Exact expectation of the gap of the cheapest of `samples` selections drawn from prob (uniform if None).

    With the selections in the order of their cost and F_t the probability of the first t of them, the
    cheapest sample is selection t with probability (1 - F_t)^samples - (1 - F_(t+1))^samples.
    """
    gap = (p["sorted"] - p["lo"]) / (p["mean"] - p["lo"])
    cum = np.arange(1, len(gap) + 1) / len(gap) if prob is None else np.cumsum(prob[p["order"]])
    survive = np.concatenate([[1.0], np.clip(1.0 - cum, 0.0, 1.0) ** samples])
    return float(gap @ (survive[:-1] - survive[1:]))


def exact_probabilities(p: dict, n: int, values: dict, depth: int) -> np.ndarray:
    """Probabilities of the state of a binding: see "Exact state" in the module docstring."""
    psi = np.full(2 ** n, 2.0 ** (-n / 2), dtype=complex)
    for k in range(depth):
        psi *= np.exp(-1j * values[f"γ[{k}]"] * p["cost"])
        psi = psi.reshape([2] * n)
        c, s = math.cos(values[f"β[{k}]"]), -1j * math.sin(values[f"β[{k}]"])
        for axis in range(n):
            psi = c * psi + s * np.flip(psi, axis)
        psi = psi.reshape(-1)
    return np.abs(psi) ** 2


def exact_values(p: dict, prob: np.ndarray) -> dict:
    best = p["cost"] <= p["lo"] + p["tol"]
    return {"p_optimum": float(prob[best].sum()), "ratio": float((p["mean"] - prob @ p["cost"]) / (p["mean"] - p["lo"])),
            "batch_gap": expected_min_gap(p, BATCH, prob), "full_gap": expected_min_gap(p, SHOTS, prob),
            "deviation_from_uniform": float(np.abs(prob * len(prob) - 1.0).max())}


def instance_facts(p: dict) -> dict:
    """What uniform sampling gives on this instance, exactly."""
    share = float((p["cost"] <= p["lo"] + p["tol"]).mean())
    return {"optimal_selections": int(round(share * len(p["cost"]))), "p_optimum": share,
            "batch_gap": expected_min_gap(p, BATCH), "full_gap": expected_min_gap(p, SHOTS),
            "batch_p_optimum": -math.expm1(BATCH * math.log1p(-share)),
            "full_p_optimum": -math.expm1(SHOTS * math.log1p(-share))}


# --------------------------------------------------------------------------- training on the simulator (--train)


def train(task) -> dict:
    """One run of the product's simulator path: the trained angles and the score of the selection it returned."""
    import core.optimizers.quantum.ibm.qaoa_circuit as qaoa

    n, instance, rep, depth = task
    logging.disable(logging.CRITICAL)
    p = problem(n, instance)
    seed = int((point_seed(21, 0, n, instance, rep, 0) if depth == 2 else point_seed(33, 0, n, instance, rep)) % (2 ** 31 - 1))
    started = time.time()
    with e20.quiet():
        result = qaoa.quantum_optimize(p["prices"], risk_aversion=D["risk_aversion"], qc_simulator_mode=True,
                                       estimator_shots=D["estimator_shots"], sampler_shots=D["sampler_shots"],
                                       max_iterations=D["max_iterations"], reps=depth, seed=seed)
    out = score(p, e19.index_of(result["solution"]))
    out.update(n=n, instance=instance, rep=rep, depth=depth, seed=seed, wall_s=round(time.time() - started, 1),
               final_parameters=[float(x) for x in result["final_parameters"]])
    return out


def bindings_for(runs: dict, n: int, instance: int, depth: int) -> list:
    out = [{"arm": "qaoa", "rep": rep, "values": dict(zip(names(depth), runs[(n, instance, rep, depth)]["final_parameters"]))}
           for rep in range(SEEDS)]
    base = out[0]["values"]
    out.append({"arm": "null_gamma", "rep": 0, "values": {k: (0.0 if k.startswith("γ") else v) for k, v in base.items()}})
    out.append({"arm": "null_beta", "rep": 0, "values": {k: (0.0 if k.startswith("β") else v) for k, v in base.items()}})
    return out


def exact_task(task) -> tuple:
    """Exact values of the seven bindings of a circuit, and of uniform sampling on its instance."""
    n, instance, depth, bindings = task
    p = problem(n, instance)
    values = [exact_values(p, exact_probabilities(p, n, b["values"], depth)) for b in bindings]
    for binding, value in zip(bindings, values):
        if binding["arm"] != "qaoa" and value["deviation_from_uniform"] > 1e-9:
            raise RuntimeError(f"{binding['arm']} is not uniform in the exact state")
    return values, instance_facts(p)


def trained_circuits(sizes: list, instances: list) -> tuple:
    """Train every run of the given cells and attach the exact values. Returns (runs, circuits)."""
    tasks = [(n, i, rep, depth) for n in reversed(sizes) for depth in reversed(DEPTHS) for i in instances for rep in range(SEEDS)]
    with ProcessPoolExecutor(max_workers=pool_workers()) as pool:
        runs = {(r["n"], r["instance"], r["rep"], r["depth"]): r for r in pool.map(train, tasks)}
    circuits = [{"n": n, "instance": i, "depth": depth, "bindings": bindings_for(runs, n, i, depth)}
                for n in sizes for i in instances for depth in DEPTHS]
    with ProcessPoolExecutor(max_workers=min(pool_workers(), 8)) as pool:
        for circuit, (values, facts) in zip(circuits, pool.map(
                exact_task, [(c["n"], c["instance"], c["depth"], c["bindings"]) for c in circuits])):
            for binding, value in zip(circuit["bindings"], values):
                binding["exact"] = value
            circuit["uniform"] = facts
    return runs, circuits


def simulator_record(runs: list, circuits: list) -> list:
    """Per cell: what the product returned from its own samples, next to the exact expectations."""
    table = []
    for n in sorted({r["n"] for r in runs}):
        for depth in DEPTHS:
            mine = [r for r in runs if r["n"] == n and r["depth"] == depth]
            cs = [c for c in circuits if c["n"] == n and c["depth"] == depth]
            q = [b["exact"] for c in cs for b in c["bindings"] if b["arm"] == "qaoa"]
            table.append({"n": n, "depth": depth, "runs": len(mine),
                          "returned_gap": mean_ci(list(e19.per_instance(mine, "gap").values())),
                          "returned_optimal_runs": int(sum(r["optimal"] for r in mine)),
                          "exact_batch_gap": float(np.mean([v["batch_gap"] for v in q])),
                          "uniform_batch_gap": float(np.mean([c["uniform"]["batch_gap"] for c in cs])),
                          "exact_ratio": float(np.mean([v["ratio"] for v in q])),
                          "exact_p_optimum": float(np.mean([v["p_optimum"] for v in q])),
                          "uniform_p_optimum": float(np.mean([c["uniform"]["p_optimum"] for c in cs])),
                          "wall_s_per_run": float(np.mean([r["wall_s"] for r in mine]))})
    return table


def print_simulator_record(table: list) -> None:
    print("Simulator record of the training runs (gap of the selection the product returned from 200 samples):")
    for t in table:
        print(f"  {t['n']:>2} assets, {t['depth']} layer(s): returned gap {t['returned_gap']['mean']:.4f}±{t['returned_gap']['ci95']:.4f}, "
              f"optimal in {t['returned_optimal_runs']}/{t['runs']} runs | exact expectation {t['exact_batch_gap']:.4f}, uniform "
              f"{t['uniform_batch_gap']:.4f} | exact ratio {t['exact_ratio']:.3f} | P(optimum) {t['exact_p_optimum']:.2e} "
              f"(uniform {t['uniform_p_optimum']:.2e})", flush=True)


def train_stage() -> None:
    e20.check_defaults()
    if hj.load_manifest(EXPERIMENT)["jobs"]:
        raise SystemExit("not trained: a job of E33 exists, and its angles are those of the stored file")
    started = time.time()
    runs, circuits = trained_circuits(SIZES, INSTANCES)
    check = e22.check_against_e21({(n, i, rep): r for (n, i, rep, depth), r in runs.items() if depth == 2 and n in ROUND_3_SIZES})
    stored = {(r["n"], r["instance"], r["rep"]): r["state"]["p_optimum"]
              for r in json.loads((RESULTS / "e21_qaoa_fresh.json").read_text())["rows"] if not r["null"]}
    differs = max(abs(b["exact"]["p_optimum"] - stored[(c["n"], c["instance"], b["rep"])])
                  for c in circuits if c["depth"] == 2 and c["n"] in ROUND_3_SIZES for b in c["bindings"] if b["arm"] == "qaoa")
    if differs > 1e-9:
        raise SystemExit(f"the exact state differs from the E21 record by {differs:.2e}; nothing written")
    rows = [runs[key] for key in sorted(runs)]
    table = simulator_record(rows, circuits)
    print_simulator_record(table)
    save("e33_trained", {"design": DESIGN, "defaults": D, "regenerated_e21_runs": check, "exact_state_differs_from_e21": differs,
                         "simulator_record": table, "runs": rows, "circuits": circuits, "wall_s": round(time.time() - started, 1)})


def load_trained() -> tuple:
    """The stored circuits by (n, instance, depth), and the checksum of the file."""
    if not TRAINED.exists():
        raise SystemExit(f"{TRAINED.name} is missing: run --train first")
    data = TRAINED.read_bytes()
    stored = json.loads(data)
    return {(c["n"], c["instance"], c["depth"]): c for c in stored["circuits"]}, hashlib.sha256(data).hexdigest(), stored


# --------------------------------------------------------------------------- analysis (the same for device and dry run)


def analyse_circuit(task) -> list:
    """One circuit: the counts of its seven bindings -> one row per binding."""
    import core.optimizers.quantum.ibm.qaoa_circuit as qaoa
    from core.portfolio_benchmark import MAX_ASSETS, benchmark

    n, instance, depth, bindings, counts = task
    logging.disable(logging.CRITICAL)
    p = problem(n, instance)
    cost = p["cost"]

    def cost_of(key: int) -> float:
        return float(cost[key])

    rows = []
    for index, (binding, count) in enumerate(zip(bindings, counts)):
        count = {int(k, 2): int(v) for k, v in count.items()}
        shots = sum(count.values())
        key, _ = qaoa._select_sample(count, cost_of)
        full = score(p, key)
        agrees = None
        if n <= MAX_ASSETS:
            agrees = e20.benchmark_agrees(benchmark(p["linear"], p["quadratic"], [(key >> i) & 1 for i in range(n)],
                                                    sampled_shots=shots), full)
        keys = np.array(sorted(count))
        order = np.repeat(keys, [count[int(k)] for k in keys])
        np.random.default_rng(point_seed(33, 1, n, instance, depth, index)).shuffle(order)
        batches = [score(p, qaoa._select_sample(Counter(order[b * BATCH:(b + 1) * BATCH].tolist()), cost_of)[0])
                   for b in range(shots // BATCH)]
        optimum_shots = int(sum(c for k, c in count.items() if cost[k] <= p["lo"] + p["tol"]))
        rows.append({
            "n": n, "depth": depth, "instance": instance, "arm": binding["arm"], "rep": binding["rep"], "binding": index,
            "shots": shots, "full_gap": full["gap"], "full_optimal": full["optimal"], "full_rank_pct": full["rank_pct"],
            "benchmark_agrees": agrees, "batches": len(batches),
            "batch_gap": float(np.mean([b["gap"] for b in batches])),
            "batch_optimal": float(np.mean([b["optimal"] for b in batches])),
            "batch_rank_pct": float(np.mean([b["rank_pct"] for b in batches])),
            "optimum_shots": optimum_shots, "p_optimum": optimum_shots / shots,
            "ratio": float((p["mean"] - sum(cost[k] * c for k, c in count.items()) / shots) / (p["mean"] - p["lo"])),
        })
    return rows


def analyse(entries: list) -> list:
    """entries: dicts with n, instance, depth, bindings, counts."""
    tasks = [(e["n"], e["instance"], e["depth"], e["bindings"], e["counts"]) for e in entries]
    with ProcessPoolExecutor(max_workers=min(pool_workers(), 8)) as pool:
        return [row for rows in pool.map(analyse_circuit, tasks) for row in rows]


def paired(a: dict, b: dict) -> dict:
    """a - b per instance: mean with interval, signs, and the two-sided Wilcoxon signed-rank p-value."""
    diff = [a[i] - b[i] for i in sorted(set(a) & set(b))]
    return {"instances": len(diff), "difference": mean_ci(diff), "negative": int(sum(d < -1e-12 for d in diff)),
            "positive": int(sum(d > 1e-12 for d in diff)), "ties": int(sum(abs(d) <= 1e-12 for d in diff)),
            "wilcoxon_p": float(wilcoxon(diff).pvalue) if any(abs(d) > 1e-12 for d in diff) else None}


def tested(a: dict, b: dict, threshold: float) -> dict:
    out = paired(a, b)
    out.update(threshold=threshold, rejects=bool(out["wilcoxon_p"] is not None and out["wilcoxon_p"] <= threshold))
    return out


def retained(top: dict, top_null: dict, bottom: dict, bottom_null: dict | None, seed: int) -> dict:
    """(mean top - mean top_null) / (mean bottom - mean bottom_null) over instances, bootstrap interval over instances."""
    ids = sorted(top)

    def value(draw) -> float:
        low = np.mean([bottom[i] for i in draw]) - (np.mean([bottom_null[i] for i in draw]) if bottom_null else 0.0)
        return float((np.mean([top[i] for i in draw]) - np.mean([top_null[i] for i in draw])) / low)

    rng = np.random.default_rng(seed)
    boot = [value(rng.choice(ids, len(ids))) for _ in range(BOOT)]
    return {"estimate": value(ids), "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])]}


def summarise(rows: list, circuits: dict, n: int) -> dict:
    """The two cells of a size and the comparison of their depths. circuits: stored circuits by (n, instance, depth)."""
    out = {"cells": {}}
    for depth in DEPTHS:
        sel = [r for r in rows if r["depth"] == depth]
        q, u = [r for r in sel if r["arm"] == "qaoa"], [r for r in sel if r["arm"] != "qaoa"]
        ids = sorted({r["instance"] for r in sel})
        exact = {f: {i: float(np.mean([b["exact"][f] for b in circuits[(n, i, depth)]["bindings"] if b["arm"] == "qaoa"]))
                     for i in ids} for f in ("ratio", "p_optimum", "batch_gap", "full_gap")}
        uniform = {f: {i: circuits[(n, i, depth)]["uniform"][f] for i in ids}
                   for f in ("p_optimum", "batch_gap", "full_gap", "batch_p_optimum", "full_p_optimum")}
        per = {f: (e19.per_instance(q, f), e19.per_instance(u, f)) for f in ("batch_gap", "full_gap", "ratio", "p_optimum")}
        checked = [r["benchmark_agrees"] for r in sel if r["benchmark_agrees"] is not None]
        cell = {"instances": len(ids), "bindings": {"qaoa": len(q), "null": len(u)},
                "shots": {"qaoa": sum(r["shots"] for r in q), "null": sum(r["shots"] for r in u)},
                "benchmark_checked": len(checked), "benchmark_disagreements": int(sum(not c for c in checked))}
        for rule in ("batch", "full"):
            gq, gu = per[f"{rule}_gap"]
            cell[f"{rule}_gap"] = {"qaoa": mean_ci(list(gq.values())), "null": mean_ci(list(gu.values())),
                                   "uniform_exact": float(np.mean(list(uniform[f"{rule}_gap"].values()))),
                                   "trained_state_exact": float(np.mean(list(exact[f"{rule}_gap"].values()))),
                                   "optimal_share": {"qaoa": float(np.mean([r[f"{rule}_optimal"] for r in q])),
                                                     "null": float(np.mean([r[f"{rule}_optimal"] for r in u])),
                                                     "uniform_exact": float(np.mean(list(uniform[f"{rule}_p_optimum"].values())))}}
        rq, ru = per["ratio"]
        rg = e19.per_instance([r for r in u if r["arm"] == "null_gamma"], "ratio")
        rb = e19.per_instance([r for r in u if r["arm"] == "null_beta"], "ratio")
        cell["ratio"] = {"qaoa": mean_ci(list(rq.values())), "null": mean_ci(list(ru.values())),
                         "exact": mean_ci(list(exact["ratio"].values())),
                         "retained": retained(rq, ru, exact["ratio"], None, point_seed(33, 3, n, depth)),
                         "null_against_zero_wilcoxon_p": float(wilcoxon(list(ru.values())).pvalue),
                         "null_gamma_minus_null_beta": paired(rg, rb)}
        pq, pu = per["p_optimum"]
        cell["p_optimum"] = {"qaoa": mean_ci(list(pq.values())), "null": mean_ci(list(pu.values())),
                             "uniform": float(np.mean(list(uniform["p_optimum"].values()))),
                             "exact": mean_ci(list(exact["p_optimum"].values())),
                             "qaoa_optimum_shots": int(sum(r["optimum_shots"] for r in q)),
                             "null_optimum_shots": int(sum(r["optimum_shots"] for r in u)),
                             "retained": retained(pq, pu, exact["p_optimum"], uniform["p_optimum"], point_seed(33, 4, n, depth))}
        cell["h1"] = tested(*per["batch_gap"], H1_THRESHOLD)
        cell["h2"] = tested(rq, ru, H2_THRESHOLD)
        out["cells"][str(depth)] = cell
    one = e19.per_instance([r for r in rows if r["depth"] == 1 and r["arm"] == "qaoa"], "batch_gap")
    two = e19.per_instance([r for r in rows if r["depth"] == 2 and r["arm"] == "qaoa"], "batch_gap")
    out["h3_one_layer_minus_two"] = tested(one, two, H3_THRESHOLD)
    return out


def report(n: int, summary: dict) -> None:
    for depth, cell in summary["cells"].items():
        g, r, p, h1, h2 = cell["batch_gap"], cell["ratio"], cell["p_optimum"], cell["h1"], cell["h2"]
        print(f"{n:>2} assets, {depth} layer(s): batch gap {g['qaoa']['mean']:.4f}±{g['qaoa']['ci95']:.4f} vs null "
              f"{g['null']['mean']:.4f}±{g['null']['ci95']:.4f} (uniform {g['uniform_exact']:.4f}, trained state "
              f"{g['trained_state_exact']:.4f}); H1 lower/higher/tied {h1['negative']}/{h1['positive']}/{h1['ties']} "
              f"p={h1['wilcoxon_p']} rejects={h1['rejects']}", flush=True)
        print(f"   ratio {r['qaoa']['mean']:.4f} vs null {r['null']['mean']:+.4f} (exact {r['exact']['mean']:.4f}); retained "
              f"{r['retained']['estimate']:.3f} [{r['retained']['ci95'][0]:.3f}, {r['retained']['ci95'][1]:.3f}]; H2 "
              f"p={h2['wilcoxon_p']} rejects={h2['rejects']} | P(optimum) {p['qaoa']['mean']:.2e} vs null {p['null']['mean']:.2e} "
              f"(uniform {p['uniform']:.2e}, exact {p['exact']['mean']:.2e}) | benchmark disagreements "
              f"{cell['benchmark_disagreements']} of {cell['benchmark_checked']}", flush=True)
    h3 = summary["h3_one_layer_minus_two"]
    print(f"   H3 one layer minus two: {h3['difference']['mean']:+.4f}±{h3['difference']['ci95']:.4f}, lower/higher/tied "
          f"{h3['negative']}/{h3['positive']}/{h3['ties']} p={h3['wilcoxon_p']} rejects={h3['rejects']}", flush=True)


# --------------------------------------------------------------------------- --plan


def model_gates(task) -> dict:
    """Size of one circuit (first instance of its size) on a packaged device model."""
    n, depth, which = task
    logging.disable(logging.CRITICAL)
    model = hj.device_models()[which]
    seed, isa = hj.transpile_best(ansatz(n, INSTANCES[0], depth), TRANSPILER_SEEDS, backend=model)
    return {"n": n, "depth": depth, "model": model.name, "transpiler_seed": seed,
            "two_qubit_gates": hj.e14.two_qubit_gates(isa), "circuit_depth": isa.depth()}


def model_table(models=(0, 1)) -> list:
    tasks = [(n, depth, which) for n in SIZES for depth in DEPTHS for which in models]
    with ProcessPoolExecutor(max_workers=min(pool_workers(), len(tasks))) as pool:
        return list(pool.map(model_gates, tasks))


def plan() -> None:
    basis = hj.usage_basis()
    print("E33, hardware round 9: five jobs, one per size; each holds 20 circuits (ten instances, one and two layers) "
          f"with 7 bindings of {SHOTS:,} shots")
    for row in model_table():
        print(f"  {row['n']:>2} assets, {row['depth']} layer(s) on {row['model']}: {row['two_qubit_gates']} two-qubit gates, "
              f"depth {row['circuit_depth']} (transpiler seed {row['transpiler_seed']}, instance {INSTANCES[0]})")
    job = {"pubs": 2 * len(INSTANCES), "shots": 2 * len(INSTANCES) * 7 * SHOTS}
    job["seconds"] = basis["seconds_per_shot"] * job["shots"]
    hj.print_estimate(job, basis)
    print(f"  all five jobs: {len(SIZES) * job['shots']:,} shots, {len(SIZES) * job['seconds']:.0f} s estimated; "
          f"at most {MAX_JOB_SECONDS} s of execution allowed per job")
    print(f"Tests: Wilcoxon signed-rank over ten instances, two-sided. H1 and H2: ten cells each, threshold {H1_THRESHOLD}; "
          f"H3: five sizes, threshold {H3_THRESHOLD}. Smallest possible p-value {2 / 1024:.5f}.")
    if TRAINED.exists():
        print_simulator_record(load_trained()[2]["simulator_record"])
    else:
        print(f"{TRAINED.name} does not exist yet: run --train")


# --------------------------------------------------------------------------- --dry-run


def sampled_counts(task) -> list:
    """Counts of the seven bindings of a circuit, drawn from their exact states (see Usage for --noise)."""
    n, instance, depth, bindings, keep = task
    p = problem(n, instance)
    out = []
    for index, binding in enumerate(bindings):
        prob = keep * exact_probabilities(p, n, binding["values"], depth) + (1.0 - keep) / 2 ** n
        rng = np.random.default_rng(point_seed(33, 2, n, instance, depth, index))
        keys, counts = np.unique(rng.choice(2 ** n, size=SHOTS, p=prob / prob.sum()), return_counts=True)
        out.append({format(int(k), f"0{n}b"): int(c) for k, c in zip(keys, counts)})
    return out


def statevector_difference(task) -> float:
    """Largest difference between the directly computed probabilities and those of the simulated circuit."""
    n, instance, depth, bindings = task
    p = problem(n, instance)
    circuit = hj.logical(ansatz(n, instance, depth))
    return float(max(np.abs(exact_probabilities(p, n, b["values"], depth) - e19.exact_probabilities(
        circuit.assign_parameters({q: b["values"][q.name] for q in circuit.parameters}))).max() for b in bindings))


def dry_run(args) -> None:
    e20.check_defaults()
    started = time.time()
    extra = {}
    if args.quick:
        sizes = [8, 12]
        _, stored = trained_circuits(sizes, HARNESS)
        circuits = {(c["n"], c["instance"], c["depth"]): c for c in stored}
        tasks = [(c["n"], c["instance"], c["depth"], c["bindings"]) for c in stored]
        with ProcessPoolExecutor(max_workers=min(pool_workers(), len(tasks))) as pool:
            extra["exact_state_differs_from_statevector"] = max(pool.map(statevector_difference, tasks))
        if extra["exact_state_differs_from_statevector"] > 1e-9:
            raise SystemExit(f"the exact state differs from the simulated circuit by {extra['exact_state_differs_from_statevector']:.2e}")
        pubs = [(hj.logical(ansatz(c["n"], c["instance"], c["depth"])), [b["values"] for b in c["bindings"]], SHOTS)
                for c in stored]
        counts = hj.run_aer(pubs, 33, args.noise)
        execution = f"Aer on the logical circuits, two-qubit depolarising error {args.noise or 0}"
    else:
        sizes = SIZES
        circuits, extra["trained_sha256"], _ = load_trained()
        stored = [circuits[(n, i, depth)] for n in sizes for i in INSTANCES for depth in DEPTHS]
        gates = {(row["n"], row["depth"]): row["two_qubit_gates"] for row in model_table(models=(0,))}
        keep = {key: (1.0 - args.noise) ** g if args.noise else 1.0 for key, g in gates.items()}
        extra["share_of_shots_from_the_exact_state"] = {f"{n}_{depth}": keep[(n, depth)] for n, depth in sorted(keep)}
        with ProcessPoolExecutor(max_workers=min(pool_workers(), 8)) as pool:
            counts = list(pool.map(sampled_counts, [(c["n"], c["instance"], c["depth"], c["bindings"], keep[(c["n"], c["depth"])])
                                                    for c in stored]))
        execution = f"samples of the exact states, white noise at two-qubit error {args.noise or 0}"
    rows = analyse([{**{k: c[k] for k in ("n", "instance", "depth", "bindings")}, "counts": k} for c, k in zip(stored, counts)])
    summary = {}
    print(f"{execution}: {len(rows)} bindings, {time.time() - started:.0f} s", flush=True)
    for n in sizes:
        summary[str(n)] = summarise([r for r in rows if r["n"] == n], circuits, n)
        report(n, summary[str(n)])
    hj.save_result(hj.dry_run_name(STEM, args), {"design": DESIGN, "execution": execution, "defaults": D, "shots": SHOTS,
                                                 "batch": BATCH, **extra, "summary": summary, "rows": rows,
                                                 "wall_s": round(time.time() - started, 1)})


# --------------------------------------------------------------------------- the device


def devices() -> list:
    """The devices the rule chooses from, with the median of their reported two-qubit errors; the smallest first."""
    out = []
    for backend in hj.service().backends(simulator=False, operational=True):
        if backend.name == ROUND_3_DEVICE or backend.num_qubits < max(SIZES):
            continue
        gate = next(name for name in ("cz", "ecr", "cx") if name in backend.target.operation_names)
        errors = [props.error for props in backend.target[gate].values() if props is not None and props.error is not None]
        out.append({"device": backend.name, "qubits": backend.num_qubits, "pending_jobs": backend.status().pending_jobs,
                    "two_qubit_gate": gate, "median_two_qubit_error": float(np.median(errors)),
                    "calibration_date": str(backend.properties().last_update_date)})
    return sorted(out, key=lambda d: (d["median_two_qubit_error"], d["device"]))


def prepare(n: int, backend, circuits: dict) -> tuple:
    """The pubs of the job of a size and what the manifest keeps of its circuits."""
    pubs, facts = [], []
    for i in INSTANCES:
        for depth in DEPTHS:
            circuit = ansatz(n, i, depth)
            if [q.name for q in circuit.parameters] != names(depth):
                raise SystemExit(f"unexpected ansatz parameters {[q.name for q in circuit.parameters]}")
            seed, isa = hj.transpile_best(circuit, TRANSPILER_SEEDS, backend=backend)
            isa.global_phase = 0                         # see the amendment in the module docstring
            bindings = [{k: b[k] for k in ("arm", "rep", "values")} for b in circuits[(n, i, depth)]["bindings"]]
            pubs.append((isa, [b["values"] for b in bindings], SHOTS))
            facts.append({"instance": i, "layers": depth, "bindings": bindings, "transpiler_seed": seed,
                          **hj.circuit_facts(backend, isa)})
    return pubs, facts


def submit(args) -> None:
    if args.size is None:
        raise SystemExit("not submitted: --submit needs --size")
    n, name = args.size, os.environ.get("QFPO_IBM_BACKEND")
    e20.check_defaults()
    e20.require_committed_code()
    circuits, checksum, _ = load_trained()
    opened, backend = hj.device()
    manifest = hj.load_manifest(EXPERIMENT)
    hj.refresh(manifest, opened)
    facts = {"kind": f"n{n}", "n": n, "shots": SHOTS, "trained_sha256": checksum}
    if not manifest["jobs"]:
        if n != SIZES[0]:
            raise SystemExit(f"not submitted: the job of {SIZES[0]} assets goes first")
        facts["device_choice"] = devices()
        if facts["device_choice"][0]["device"] != name:
            raise SystemExit(f"not submitted: the rule selects {facts['device_choice'][0]['device']}, QFPO_IBM_BACKEND is {name}")
    else:
        if manifest["jobs"][0]["device"] != name:
            raise SystemExit(f"not submitted: the jobs of E33 run on {manifest['jobs'][0]['device']}")
        done = {e["n"]: e for e in manifest["jobs"] if e["state"] == "DONE" and e["usage_s"]}
        missing = [m for m in SIZES if m < n and m not in done]
        if missing:
            raise SystemExit(f"not submitted: no finished job with recorded QPU seconds for {missing} assets")
        first = done.get(SIZES[0])
        if first and first["usage_s"] > FIRST_JOB_FACTOR * first["estimate"]["seconds"]:
            raise SystemExit(f"not submitted: the job of {SIZES[0]} assets used {first['usage_s']:.0f} s, more than "
                             f"{FIRST_JOB_FACTOR} times its estimate of {first['estimate']['seconds']:.0f} s; stopping to reassess")
    pubs, facts["circuits"] = prepare(n, backend, circuits)
    print(f"{n} assets on {backend.name}: two-qubit gates {sorted({(c['layers'], c['two_qubit_gates']) for c in facts['circuits']})}",
          flush=True)
    hj.submit(EXPERIMENT, __file__, opened, backend, pubs, MAX_JOB_SECONDS, facts, again=args.again)


def analyse_jobs() -> None:
    todo = hj.to_analyse(EXPERIMENT, STEM)
    if not todo:
        print("E33: no archived job is without a result")
        return
    e20.check_defaults()
    e20.require_committed_code()
    circuits, checksum, _ = load_trained()
    for entry, record in todo:
        started = time.time()
        if entry["trained_sha256"] != checksum:
            raise SystemExit(f"job {entry['job_id']} not analysed: {TRAINED.name} is not the file it was submitted with")
        if any(shots != SHOTS for pub in record["shots"] for shots in pub):
            raise SystemExit(f"job {entry['job_id']} not analysed: shots per binding {record['shots']}, requested {SHOTS}")
        n = entry["n"]
        rows = analyse([{"n": n, "instance": c["instance"], "depth": c["layers"], "bindings": c["bindings"], "counts": counts}
                        for c, counts in zip(entry["circuits"], record["counts"])])
        summary = summarise(rows, circuits, n)
        for depth in DEPTHS:
            mine = [c for c in entry["circuits"] if c["layers"] == depth]
            summary["cells"][str(depth)]["circuits"] = {
                "two_qubit_gates": [min(c["two_qubit_gates"] for c in mine), max(c["two_qubit_gates"] for c in mine)],
                "depth": mean_ci([c["depth"] for c in mine]),
                "p_no_two_qubit_error": mean_ci([c["p_no_two_qubit_error"] for c in mine])}
        print(f"{entry['device']}, job {entry['job_id']}: {len(rows)} bindings, QPU seconds {entry['usage_s']}", flush=True)
        report(n, summary)
        hj.save_result(f"{STEM}_{entry['tag']}", {
            "design": DESIGN, "execution": entry["device"], "n": n, "defaults": D, "shots": SHOTS, "batch": BATCH,
            "thresholds": {"h1": H1_THRESHOLD, "h2": H2_THRESHOLD, "h3": H3_THRESHOLD},
            "device_choice": entry.get("device_choice"), "trained_sha256": checksum, **summary,
            "circuits": [{k: v for k, v in c.items() if k != "bindings"} for c in entry["circuits"]], "rows": rows,
            **hj.job_summary(EXPERIMENT, entry, __file__), "wall_s": round(time.time() - started, 1)})


def summary_table() -> None:
    """The ten cells of the first analysed job of every size, next to round 3 where it has the cell."""
    manifest = hj.load_manifest(EXPERIMENT)
    round_3 = json.loads((RESULTS / "e22_hardware_portfolio_qaoa.json").read_text())
    table, h3, jobs = [], [], []
    for n in SIZES:
        entry = next((e for e in manifest["jobs"] if e["n"] == n and (hj.OUT / f"{STEM}_{e['tag']}.json").exists()), None)
        if entry is None:
            print(f"{n} assets: no analysed job")
            continue
        result = json.loads((hj.OUT / f"{STEM}_{entry['tag']}.json").read_text())
        jobs.append({"n": n, **result["job"]})
        h3.append({"n": n, **result["h3_one_layer_minus_two"]})
        for depth in DEPTHS:
            cell = result["cells"][str(depth)]
            row = {"n": n, "depth": depth, "two_qubit_gates": cell["circuits"]["two_qubit_gates"],
                   "circuit_depth": cell["circuits"]["depth"]["mean"], "batch_gap": cell["batch_gap"], "full_gap": cell["full_gap"],
                   "ratio": cell["ratio"], "p_optimum": cell["p_optimum"], "h1": cell["h1"], "h2": cell["h2"]}
            if depth == 2 and str(n) in round_3["summary"]:
                old = round_3["summary"][str(n)]
                row["round_3"] = {"device": round_3["execution"], "two_qubit_gates": old["circuits"]["two_qubit_gates_range"],
                                  "batch_gap_qaoa": old["batch"]["qaoa"]["gap"]["mean"],
                                  "batch_gap_null": old["batch"]["null"]["gap"]["mean"],
                                  "h1_wilcoxon_p": old["batch"]["qaoa_vs_null"]["wilcoxon_p"],
                                  "ratio_qaoa": old["approx_ratio"]["qaoa"]["mean"], "ratio_null": old["approx_ratio"]["null"]["mean"],
                                  "ratio_exact": old["approx_ratio"]["ideal"]["mean"],
                                  "p_optimum_retained": old["p_optimum"]["retained_fraction"]["estimate"]}
            table.append(row)
            print(f"{n:>2} assets, {depth} layer(s), {row['two_qubit_gates'][0]}..{row['two_qubit_gates'][1]} two-qubit gates: "
                  f"batch gap {row['batch_gap']['qaoa']['mean']:.4f} vs {row['batch_gap']['null']['mean']:.4f}, H1 p="
                  f"{row['h1']['wilcoxon_p']} rejects={row['h1']['rejects']}; ratio retained "
                  f"{row['ratio']['retained']['estimate']:.3f}, H2 p={row['h2']['wilcoxon_p']} rejects={row['h2']['rejects']}")
    for row in h3:
        print(f"{row['n']:>2} assets, one layer minus two: {row['difference']['mean']:+.4f}, p={row['wilcoxon_p']} "
              f"rejects={row['rejects']}")
    seconds = [job["usage_s"] for job in jobs if job["usage_s"]]
    path = hj.OUT / "e33_summary.json"             # derived from the job results; written again after a further job
    path.write_text(json.dumps({
        "provenance": provenance(), "design": DESIGN, "thresholds": {"h1": H1_THRESHOLD, "h2": H2_THRESHOLD, "h3": H3_THRESHOLD},
        "table": table, "h3_one_layer_minus_two": h3, "jobs": jobs,
        "qpu_seconds": {"recorded": float(sum(seconds)), "estimated": float(sum(job["estimate"]["seconds"] for job in jobs))},
        "submissions": [{k: e.get(k) for k in ("job_id", "device", "submitted_utc", "state", "n")} for e in manifest["jobs"]]},
        indent=2, default=float))
    print(f"wrote {path}")


def main(argv=None) -> None:
    p = hj.parser(__doc__, {"train": "simulator: train the angles and write results/e33_trained.json",
                            "devices": "the devices of the plan and the one the rule selects",
                            "summary": "the ten cells of all analysed jobs in one table"})
    p.add_argument("--size", type=int, choices=SIZES, help="with --submit: the number of assets of the job")
    args = hj.parse(p, argv)
    if args.size is not None and not args.submit:
        p.error("--size belongs to --submit")
    if args.plan:
        plan()
    elif args.train:
        train_stage()
    elif args.dry_run:
        dry_run(args)
    elif args.devices:
        for d in devices():
            print(d)
    elif args.status:
        hj.status(EXPERIMENT, *hj.device())
    elif args.submit:
        submit(args)
    elif args.collect:
        if not hj.load_manifest(EXPERIMENT)["jobs"]:
            raise SystemExit("E33: no job has been submitted")
        hj.collect(EXPERIMENT, hj.service())
        analyse_jobs()
    elif args.summary:
        summary_table()
    else:
        analyse_jobs()


if __name__ == "__main__":
    main()
