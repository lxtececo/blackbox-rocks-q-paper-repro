"""E47 - Vehicle routing: random words in the place of the annealer. Simulation only, no device.

Why. E5 and E44 compare the annealed plans with classical methods and have no control. Since version 0.12.0 the
platform can run one next to a plan, and in a check of that version random words ended at a cheaper plan than the
annealer on one scenario. This script runs that control for all 200 annealing runs of E5. It was written after that
check and after the results of E5 and E44 were known; it describes, it tests nothing that was fixed in advance.

What is replaced. The answer to each QUBO of a plan, and nothing else. The groups of stops, and with them the
coefficients, come from the seed of the run in both arms; the words have a seed of their own. A later QUBO depends on
the stops and trucks that the answers before it left over, so the arms can part after the first one. Each QUBO has a
fingerprint (trucks, groups, coefficients), and the result counts how many QUBOs of the control are those of the run.

  same number  The best of as many uniformly random words as the annealer has reads (neal, 200) or as its starts have
               sweeps (NumPy, 5 x 500). A sweep is not an independent sample: for the NumPy annealer this is a budget.
  same time    The cheapest of the plans from random words that are finished within the time of the annealing run.
               Both clocks run from the same start, the problem with all distances computed, to the same finish, the
               evaluated plan. A plan that is finished later is stored and does not count. The first plan is the one
               of the arm above. The number of plans depends on the machine.

Before the clock starts the annealing run is made once without being timed. Each annealed plan has to be the one that
E5 stored. Cost is the objective of the workspace: kilometres, trucks in use and 500 for each stop left out.
Differences are relative to the random plan: means over instances of the mean over the seeds, with a 95% interval over
the ten instances. The best known plans are those of E44.

Usage: e47_fleet_null.py
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from common import RESULTS, mean_ci, pool_workers, save  # noqa: E402

from core.optimizers.fleet.evaluate import build_oracle, finalise_solution  # noqa: E402
from core.optimizers.fleet.scenario import build_scenario  # noqa: E402
from core.optimizers.fleet.service import build_solver  # noqa: E402
from core.run_checks import passes_in_time  # noqa: E402

import e5_fleet as e5  # noqa: E402

NAME = "e47_fleet_null"
ARMS = ("annealed", "same_number", "same_time")


def figures(plan) -> dict:
    stages = plan.diagnostics["stages"]
    return {"objective": round(plan.objective, 4), "km": plan.metrics["total_distance_km"], "left_out": plan.metrics["stops_unassigned"],
            "after_repair": round(stages["repaired_objective"], 4), "groups": stages["groups"], "groups_on_one_truck": stages["groups_on_one_truck"],
            "qubos": [b["fingerprint"] for b in plan.diagnostics["batches"]]}


def _cell(stored: dict) -> dict:
    preset, instance, method, seed = (stored[k] for k in ("preset", "instance_seed", "method", "solver_seed"))
    problem = build_scenario(preset, seed=instance)
    oracle = build_oracle(problem)
    oracle.fill()
    solver = build_solver(method, platform="cpu", execution_mode="simulator", config={"seed": seed})

    def plan(**options):
        started = time.monotonic()
        routes, left, diagnostics = solver(problem, oracle=oracle, **options)
        made = finalise_solution(problem, routes, left, method="-", platform="cpu", execution_mode="-", diagnostics=diagnostics)
        return made, time.monotonic() - started

    plan()
    annealed, seconds = plan()
    words = annealed.diagnostics["batches"][0]["reads"]

    def control(number: int):
        return plan(words=words, words_seed=seed + 7919 * (number + 1))      # the seeds of the control in the product

    first, first_s = control(0)
    timed = passes_in_time(seconds, first, first_s, lambda number: control(number)[0], lambda p: p.objective)
    counted = [cost for at, cost in timed.made if at <= seconds]
    return {"preset": preset, "instance_seed": instance, "method": method, "solver_seed": seed, "words": words,
            "annealed": figures(annealed), "same_number": figures(first), "same_time": None if timed.best is None else figures(timed.best),
            "seconds": round(seconds, 4), "finished_at": [round(at, 4) for at, _ in timed.made], "costs": [round(cost, 4) for _, cost in timed.made],
            "finished_in_time": timed.finished, "winning_pass": counted.index(min(counted)) if counted else None,
            "as_stored": abs(annealed.metrics["total_distance_km"] - stored["distance_km"]) < 0.01
            and annealed.metrics["stops_unassigned"] == stored["unassigned"]}


def shared(row: dict) -> int:
    """QUBOs of the control that are those of the run, in order."""
    return sum(a == b for a, b in zip(row["annealed"]["qubos"], row["same_number"]["qubos"]))


def main() -> None:
    started = time.time()
    tasks = json.loads((RESULTS / f"{e5.RESULT}.json").read_text())["rows"]
    best = {(b["preset"], b["instance_seed"]): b["objective"] for b in json.loads((RESULTS / "e44_fleet_specialist.json").read_text())["plans"]["best_known"]}
    with ProcessPoolExecutor(max_workers=pool_workers()) as pool:
        rows = list(pool.map(_cell, tasks))
    assert all(r["as_stored"] for r in rows), "an annealed plan is not the one that E5 stored"
    assert all(r["annealed"]["qubos"][0] == r["same_number"]["qubos"][0] for r in rows), "the arms do not begin with the same QUBO"

    summary = {}
    for preset in e5.PRESETS:
        for method in e5.METHODS:
            mine = [r for r in rows if (r["preset"], r["method"]) == (preset, method)]

            def over_instances(value, of=mine) -> dict:
                per = [[value(r) for r in of if r["instance_seed"] == i] for i in e5.INSTANCE_SEEDS]
                return mean_ci([float(np.mean(values)) for values in per if values])

            cell = {"runs": len(mine), "words": sorted({r["words"] for r in mine}), "seconds_median": float(np.median([r["seconds"] for r in mine])),
                    "qubos": sum(len(r["same_number"]["qubos"]) for r in mine), "qubos_of_the_run": sum(shared(r) for r in mine),
                    "runs_with_the_same_qubos": sum(r["annealed"]["qubos"] == r["same_number"]["qubos"] for r in mine),
                    "first_plan_over_run_time": float(np.median([r["finished_at"][0] / r["seconds"] for r in mine])),
                    "plans_in_time": {str(k): sum(r["finished_in_time"] == k for r in mine) for k in sorted({r["finished_in_time"] for r in mine})}}
            for arm in ARMS:
                have = [r for r in mine if r[arm] is not None]
                cell[arm] = {
                    "runs": len(have),
                    "above_best_known_pct": over_instances(lambda r: 100.0 * (r[arm]["objective"] / best[(preset, r["instance_seed"])] - 1.0), have),
                    "left_out": over_instances(lambda r: r[arm]["left_out"], have),
                    "groups_on_one_truck": over_instances(lambda r: r[arm]["groups_on_one_truck"] / r[arm]["groups"], have),
                    "after_repair_above_best_known_pct": over_instances(lambda r: 100.0 * (r[arm]["after_repair"] / best[(preset, r["instance_seed"])] - 1.0), have)}
                if arm == "annealed":
                    continue
                difference = {i: [100.0 * (r["annealed"]["objective"] / r[arm]["objective"] - 1.0) for r in have if r["instance_seed"] == i] for i in e5.INSTANCE_SEEDS}
                cell[arm]["annealed_above_it_pct"] = mean_ci([float(np.mean(v)) for v in difference.values() if v])
                cell[arm]["instances_annealed_cheaper"] = sum(float(np.mean(v)) < 0 for v in difference.values() if v)
                cell[arm]["annealed_cheaper"] = sum(r["annealed"]["objective"] < r[arm]["objective"] - 0.01 for r in have)
                cell[arm]["level"] = sum(abs(r["annealed"]["objective"] - r[arm]["objective"]) <= 0.01 for r in have)
                cell[arm]["random_cheaper"] = len(have) - cell[arm]["annealed_cheaper"] - cell[arm]["level"]
            summary[f"{preset}|{method}"] = cell
    save(NAME, {"summary": summary, "rows": rows, "wall_s": round(time.time() - started, 1)})
    for key, cell in summary.items():
        print(key, json.dumps({k: v for k, v in cell.items() if k not in ARMS}))
        for arm in ARMS:
            print(f"    {arm:12s} {json.dumps(cell[arm])}")


if __name__ == "__main__":
    main()
