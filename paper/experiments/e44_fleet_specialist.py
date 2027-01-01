"""E44 - Vehicle routing against a specialist solver. Simulation only, no device.

Why. The benchmark of E5 is a construction heuristic of the platform. A gap to a heuristic is no gap to a good
plan. The review of 31 December 2026 proposed a specialist solver under the same rules. PyVRP (Wouda, Lan and
Kool 2024) plans the same trucks for the same stops: load, time windows, shift, opening hours and service radius
of a depot, the same cost for a kilometre and for a truck, and the same penalty for a stop left out. Every plan
is then read by the evaluation of the platform. Written after the results of E5 were known; it describes, it
tests nothing that was fixed in advance.

  plans      The 20 instances of E5. PyVRP with five seeds, once with 5,000 iterations (the setting of the
             product) and once with 50,000. The cheapest plan of these ten runs is the best known plan of an
             instance. Against it: the construction, and the 200 annealed plans stored by E5.
  equal time Each annealing run of E5 once more, and PyVRP for as long as that run took, in the same process.
             The times depend on the machine; the stored annealed plans have to come out again.
  exact      40 small instances of the same two kinds (8 stops, 3 trucks, loads that need more than one truck).
             The optimum comes from a complete search, written here without code of a solver. It shows whether
             PyVRP was given the same problem, and how far each method is from a proven optimum.

Cost is the objective of the workspace: kilometres, trucks in use and 500 for each stop left out. Gaps are means
over instances of the mean over seeds, with a 95% interval over instances.

Usage: e44_fleet_specialist.py [PART ...]     a part that is not named keeps its stored value
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from common import RESULTS, mean_ci, pool_workers, save  # noqa: E402

from core.optimizers.fleet.classical_solver import solve_classical  # noqa: E402
from core.optimizers.fleet.evaluate import UNASSIGNED_PENALTY, build_oracle, finalise_solution  # noqa: E402
from core.optimizers.fleet.scenario import build_scenario  # noqa: E402
from core.optimizers.fleet.service import build_solver  # noqa: E402
from core.optimizers.fleet.specialist_solver import DEFAULT_ITERATIONS, solve_specialist  # noqa: E402

import e5_fleet as e5  # noqa: E402

NAME = "e44_fleet_specialist"
SEEDS = [0, 1, 2, 3, 4]
LONG = 50_000
NO_LIMIT_S = 3600.0
SMALL = {"stops": 8, "vehicles": 3, "vehicle_capacity": 15.0}
SMALL_SEEDS = range(20)


def figures(problem, routes, unassigned, diagnostics=None) -> dict:
    """What the platform states about a plan. A plan with a trip that cannot be driven is refused here."""
    s = finalise_solution(problem, routes, unassigned, method="-", platform="cpu", execution_mode="-", diagnostics=diagnostics)
    assert "refused_trips" not in s.diagnostics, s.diagnostics["refused_trips"]
    m = s.metrics
    return {"objective": round(s.objective, 4), "km": m["total_distance_km"], "trucks": m["routes_used"],
            "served": m["stops_served"], "left_out": m["stops_unassigned"]}


def specialist(problem, oracle, **options) -> dict:
    routes, left, d = solve_specialist(problem, oracle=oracle, **options)
    return {**figures(problem, routes, left), "iterations": d["iterations"], "seconds": d["elapsed_s"], "stopped_by": d["stopped_by"]}


# ------------------------------------------------------------------------------------------------ plans


def _plans_cell(task) -> dict:
    preset, instance, seed, iterations = task
    problem = build_scenario(preset, seed=instance)
    oracle = build_oracle(problem)
    return {"preset": preset, "instance_seed": instance, "solver_seed": seed, "limit": iterations,
            **specialist(problem, oracle, iterations=iterations, time_budget_s=NO_LIMIT_S, seed=seed)}


def _construction(task) -> dict:
    preset, instance = task
    problem = build_scenario(preset, seed=instance)
    oracle = build_oracle(problem)
    routes, left, d = solve_classical(problem, oracle=oracle)
    return {"preset": preset, "instance_seed": instance, **figures(problem, routes, left), "seconds": d["elapsed_s"]}


def gap(value: float, best: float) -> float:
    return 100.0 * (value / best - 1.0)


def annealed_objectives() -> list:
    """The 200 plans of E5 with their full objective: the stored difference to the construction plus its cost."""
    rows = json.loads((RESULTS / f"{e5.RESULT}.json").read_text())["rows"]
    return [{k: r[k] for k in ("preset", "instance_seed", "method", "solver_seed", "objective_delta", "distance_km", "unassigned")} for r in rows]


def plans(pool) -> dict:
    instances = [(p, i) for p in e5.PRESETS for i in e5.INSTANCE_SEEDS]
    construction = list(pool.map(_construction, instances))
    runs = list(pool.map(_plans_cell, [(p, i, s, n) for n in (LONG, DEFAULT_ITERATIONS) for p, i in instances for s in SEEDS]))
    annealed = annealed_objectives()
    base = {(c["preset"], c["instance_seed"]): c for c in construction}
    for row in annealed:
        row["objective"] = round(base[(row["preset"], row["instance_seed"])]["objective"] + row["objective_delta"], 4)
    best = {key: min(r["objective"] for r in runs if (r["preset"], r["instance_seed"]) == key) for key in instances}

    def summary(preset: str, rows: list) -> dict:
        """Gap to the best known plan in percent: mean over the instances of the mean over the seeds."""
        per = [float(np.mean([gap(r["objective"], best[(preset, i)]) for r in rows if (r["preset"], r["instance_seed"]) == (preset, i)]))
               for i in e5.INSTANCE_SEEDS]
        mine = [r for r in rows if r["preset"] == preset]
        return {"gap_pct": mean_ci(per), "instances": [round(v, 4) for v in per], "runs": len(mine),
                "left_out": float(np.mean([r.get("left_out", r.get("unassigned")) for r in mine])),
                "best_gap_pct": min(gap(r["objective"], best[(preset, r["instance_seed"])]) for r in mine),
                "worst_gap_pct": max(gap(r["objective"], best[(preset, r["instance_seed"])]) for r in mine)}

    out = {}
    for preset in e5.PRESETS:
        out[preset] = {
            f"pyvrp_{DEFAULT_ITERATIONS}": summary(preset, [r for r in runs if r["limit"] == DEFAULT_ITERATIONS]),
            f"pyvrp_{LONG}": summary(preset, [r for r in runs if r["limit"] == LONG]),
            "construction": summary(preset, construction),
            **{m: summary(preset, [r for r in annealed if r["method"] == m]) for m in e5.METHODS}}
        for arm, s in out[preset].items():
            print(f"{preset[:20]:20s} {arm:22s} {s['gap_pct']['mean']:+7.2f} ± {s['gap_pct']['ci95']:.2f}%  "
                  f"{s['best_gap_pct']:+.2f} to {s['worst_gap_pct']:+.2f}  left out {s['left_out']:.2f}")
    return {"long_iterations": LONG, "product_iterations": DEFAULT_ITERATIONS, "solver_seeds": SEEDS, "summary": out,
            "best_known": [{"preset": p, "instance_seed": i, "objective": v} for (p, i), v in best.items()],
            "construction": construction, "pyvrp": runs, "annealed": annealed}


# ------------------------------------------------------------------------------------------- equal time


def _time_cell(task) -> dict:
    preset, instance, method, seed, stored = task
    problem = build_scenario(preset, seed=instance)
    oracle = build_oracle(problem)
    solver = build_solver(method, platform="cpu", execution_mode="simulator", config={"seed": seed})
    started = time.monotonic()
    routes, left, _ = solver(problem, oracle=oracle)
    seconds = time.monotonic() - started
    plan = figures(problem, routes, left)
    other = specialist(problem, build_oracle(problem), iterations=10**9, time_budget_s=seconds, seed=seed)
    return {"preset": preset, "instance_seed": instance, "method": method, "solver_seed": seed, "annealed": {**plan, "seconds": round(seconds, 3)},
            "pyvrp": other, "as_stored": abs(plan["km"] - stored["distance_km"]) < 0.01 and plan["left_out"] == stored["unassigned"]}


def equal_time(pool) -> dict:
    tasks = [(r["preset"], r["instance_seed"], r["method"], r["solver_seed"], r) for r in annealed_objectives()]
    rows = list(pool.map(_time_cell, tasks))
    out = {}
    for preset in e5.PRESETS:
        for method in e5.METHODS:
            mine = [r for r in rows if (r["preset"], r["method"]) == (preset, method)]
            per = [float(np.mean([gap(r["annealed"]["objective"], r["pyvrp"]["objective"]) for r in mine if r["instance_seed"] == i]))
                   for i in e5.INSTANCE_SEEDS]
            out[f"{preset}|{method}"] = {
                "runs": len(mine), "annealed_above_pyvrp_pct": mean_ci(per),
                "pyvrp_cheaper": sum(r["pyvrp"]["objective"] < r["annealed"]["objective"] for r in mine),
                "pyvrp_without_a_plan": sum(r["pyvrp"]["served"] == 0 for r in mine),
                "seconds": {"median": float(np.median([r["annealed"]["seconds"] for r in mine])), "max": max(r["annealed"]["seconds"] for r in mine)},
                "iterations_median": float(np.median([r["pyvrp"]["iterations"] for r in mine]))}
            print(f"equal time {preset[:20]:20s} {method:20s} {out[f'{preset}|{method}']}")
    return {"summary": out, "runs_as_stored": sum(r["as_stored"] for r in rows), "rows": rows}


# ------------------------------------------------------------------------------------------------ exact


def exact_optimum(problem, oracle) -> float:
    """The cheapest plan by complete search: every order of every set of stops for every truck, then every split."""
    stops = problem.active_stops
    n, full = len(stops), (1 << len(stops)) - 1
    per_minute = problem.average_speed_kmh / 60.0 / problem.traffic_factor
    plan = [UNASSIGNED_PENALTY * bin(full & ~mask).count("1") for mask in range(full + 1)]   # stops in the mask are served
    served = [0.0] + [float("inf")] * full
    for truck in problem.usable_vehicles:
        depot = problem.depot(truck.depot_id)
        begin = max(truck.shift_start_min, depot.open_min)
        end = min(truck.shift_end_min, begin + truck.shift_minutes, depot.close_min)
        out = [oracle.km(depot.id, s.id) for s in stops]
        tour = [0.0] + [float("inf")] * full                                                  # kilometres of the best order of a set

        def extend(last: int, mask: int, clock: float, km: float, load: float) -> None:
            back = km + (out[last] if mask else 0.0)
            if mask and clock + out[last] / per_minute <= end + 1e-9:
                tour[mask] = min(tour[mask], back)
            for k in range(n):
                stop = stops[k]
                if mask >> k & 1 or load + stop.demand > truck.capacity + 1e-9 or out[k] > problem.service_radius_km:
                    continue
                leg = oracle.km(stops[last].id, stop.id) if mask else out[k]
                arrival = max(clock + leg / per_minute, stop.tw_start)
                if arrival <= stop.tw_end + 1e-9:
                    extend(k, mask | 1 << k, arrival + stop.service_min, km + leg, load + stop.demand)

        extend(-1, 0, float(begin), 0.0, 0.0)
        trip = [0.0] + [t * truck.cost_per_km + truck.fixed_cost for t in tour[1:]]
        following = list(served)
        for mask in range(1, full + 1):
            part = mask
            while part:                                                                       # this truck serves `part` of the mask
                following[mask] = min(following[mask], served[mask & ~part] + trip[part])
                part = (part - 1) & mask
        served = following
    return min(served[mask] + plan[mask] for mask in range(full + 1))


def _exact_cell(task) -> dict:
    preset, instance = task
    problem = build_scenario(preset, seed=instance, **SMALL)
    oracle = build_oracle(problem)
    best = exact_optimum(problem, oracle)
    routes, left, _ = solve_classical(problem, oracle=oracle)
    row = {"preset": preset, "instance_seed": instance, "optimum": round(best, 4), "construction": figures(problem, routes, left),
           "pyvrp": [specialist(problem, oracle, iterations=DEFAULT_ITERATIONS, time_budget_s=NO_LIMIT_S, seed=s) for s in SEEDS]}
    for method in e5.METHODS:
        row[method] = []
        for seed in SEEDS:
            routes, left, _ = build_solver(method, platform="cpu", execution_mode="simulator", config={"seed": seed})(problem, oracle=oracle)
            row[method].append(figures(problem, routes, left))
    return row


def exact(pool) -> dict:
    rows = list(pool.map(_exact_cell, [(p, i) for p in e5.PRESETS for i in SMALL_SEEDS]))
    out = {}
    for arm in ("pyvrp", "construction", *e5.METHODS):
        runs = [(r["optimum"], p["objective"]) for r in rows for p in (r[arm] if isinstance(r[arm], list) else [r[arm]])]
        assert all(value > best - 0.01 for best, value in runs), f"{arm} is below the optimum: the two problems differ"
        per = [float(np.mean([gap(p["objective"], r["optimum"]) for p in (r[arm] if isinstance(r[arm], list) else [r[arm]])])) for r in rows]
        out[arm] = {"runs": len(runs), "optimal_runs": sum(value <= best + 0.01 for best, value in runs), "gap_pct": mean_ci(per)}
        print(f"exact {arm:20s} {out[arm]}")
    return {"size": {k: v for k, v in SMALL.items()}, "instances": len(rows), "summary": out, "rows": rows}


PARTS = {"plans": plans, "equal_time": equal_time, "exact": exact}


def main() -> None:
    names = [a for a in sys.argv[1:] if not a.startswith("-")] or list(PARTS)
    path = RESULTS / f"{NAME}.json"
    stored = json.loads(path.read_text()) if path.exists() else {}
    seconds = dict(stored.get("wall_s") or {})
    result = {k: stored[k] for k in PARTS if k in stored}
    with ProcessPoolExecutor(max_workers=pool_workers()) as pool:
        for name in names:
            started = time.time()
            result[name] = PARTS[name](pool)
            seconds[name] = round(time.time() - started, 1)
    save(NAME, {**result, "wall_s": seconds})


if __name__ == "__main__":
    main()
