"""Specialist routing solver: PyVRP, an iterated local search for routing problems with time windows.

It is the benchmark of the workspace. It plans the same trucks for the same stops under the
same rules as every other method (load, time windows, shift, opening hours and service radius
of a depot) and minimises the same cost: kilometres, trucks in use and ``UNASSIGNED_PENALTY``
for a stop left out. Its plan is then read by :func:`evaluate_route` like any other.

PyVRP computes with integers. A drive enters as its cost in thousandths of a unit, which keeps
the cost of a plan in the range its penalties for broken rules are made for. Times are seconds,
and a drive is rounded up, so a plan it accepts also holds on the exact clock. Loads enter in
the coarsest parts that hold every amount exactly, so a load that fits a truck fits it here too.

The search runs in two halves. In the first one a stop left out counts ``EAGER`` times as much. A
long trip can pay for two stops and not for either of them alone, and a search that moves one stop
at a time does not see that. The second half starts from that plan and counts the true cost.
"""

from __future__ import annotations

import math
import time
from importlib import metadata
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.optimizers.fleet.classical_solver import with_vehicles
from core.optimizers.fleet.evaluate import UNASSIGNED_PENALTY, _edge_delay, evaluate_route
from core.optimizers.fleet.geo import DistanceOracle, travel_minutes
from core.optimizers.fleet.models import FleetProblem, Route, Vehicle

#: The search stops after this many iterations, later if it has no valid plan yet, and at the time limit in any case.
DEFAULT_ITERATIONS = 5_000
DEFAULT_TIME_BUDGET_S = 20.0
#: The most a request can ask for.
MAX_ITERATIONS, MAX_TIME_BUDGET_S = 200_000, 120.0
EAGER = 4

_MONEY = 1_000  # parts of one unit of cost
_LOADS = (100, 1_000, 10_000, 100_000, 1_000_000)  # parts of one unit of load; an import keeps six decimals
_TOO_FAR = 10**7  # cost and seconds of a drive that a rule forbids
_NO_PLAN = 2**62  # PyVRP gives a plan that breaks a rule the largest integer as its cost


def _seconds(minutes: float) -> int:
    return math.ceil(float(minutes) * 60.0 - 1e-6)


def _working_hours(problem: FleetProblem, vehicle: Vehicle) -> Tuple[int, int]:
    """First departure and latest return of a truck in seconds, as :func:`evaluate_route` reads them."""
    depot = problem.depot(vehicle.depot_id)
    start = max(vehicle.shift_start_min, depot.open_min)
    end = min(vehicle.shift_end_min, start + vehicle.shift_minutes, depot.close_min)
    return int(start * 60), int(end * 60)


def _load_parts(amounts: Sequence[float]) -> int:
    """Parts of one unit of load that make each of these amounts a whole number."""
    return next((parts for parts in _LOADS if all(abs(a * parts - round(a * parts)) < 5e-5 for a in amounts)), _LOADS[-1])


def _build(problem: FleetProblem, oracle: DistanceOracle, stop_ids: Sequence[str]):
    """``(data, eager, stops, trucks)``: the instance, the same with dearer missed stops, its stops, the trucks of each type."""
    from pyvrp import Client, Depot, Location, ProblemData, VehicleType  # noqa: PLC0415

    kinds: Dict[tuple, List[Vehicle]] = {}
    for vehicle in problem.usable_vehicles:
        start, end = _working_hours(problem, vehicle)
        if end > start:
            kinds.setdefault((vehicle.depot_id, vehicle.capacity, start, end, vehicle.cost_per_km, vehicle.fixed_cost), []).append(vehicle)
    depots = sorted({key[0] for key in kinds})
    tariffs = sorted({(key[0], key[4]) for key in kinds})  # one matrix of costs for each depot and price of a kilometre
    stops = [sid for sid in stop_ids if any(oracle.km(d, sid) <= problem.service_radius_km for d in depots)]
    if not stops:
        return None, None, [], []

    load = _load_parts([problem.stop(sid).demand for sid in stops] + [key[1] for key in kinds])
    points = [*depots, *stops]
    n, first = len(points), len(depots)
    km, drive = np.zeros((n, n)), np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(i):
            km[i, j] = km[j, i] = oracle.km(points[i], points[j])
            minutes = travel_minutes(km[i, j], problem.average_speed_kmh, problem.traffic_factor)
            for a, b in ((i, j), (j, i)):
                drive[a, b] = _seconds(minutes + _edge_delay(problem, points[a], points[b]))

    costs, times = [], []
    for depot, per_km in tariffs:
        far = first + np.flatnonzero(km[depots.index(depot), first:] > problem.service_radius_km)
        for matrix, out in ((np.rint(km * per_km * _MONEY).astype(np.int64), costs), (drive.copy(), times)):
            matrix[:, far] = _TOO_FAR  # a depot does not serve a stop outside its radius
            np.fill_diagonal(matrix, 0)
            out.append(matrix)

    def clients(penalty: float) -> List[Any]:
        return [
            Client(
                location=first + k, delivery=[math.ceil(stop.demand * load - 1e-3)], service_duration=_seconds(stop.service_min),
                tw_early=int(stop.tw_start * 60), tw_late=int(stop.tw_end * 60), required=False, prize=round(penalty * _MONEY),
            )
            for k, stop in enumerate(problem.stop(sid) for sid in stops)
        ]

    types = [
        VehicleType(
            num_available=len(trucks), capacity=[math.floor(capacity * load + 1e-3)], start_depot=depots.index(depot), end_depot=depots.index(depot),
            tw_early=start, tw_late=end, fixed_cost=round(fixed * _MONEY), profile=tariffs.index((depot, per_km)),
        )
        for (depot, capacity, start, end, per_km, fixed), trucks in kinds.items()
    ]
    data = ProblemData(
        locations=[Location(*reversed(oracle.coords(p))) for p in points], clients=clients(UNASSIGNED_PENALTY),
        depots=[Depot(location=i) for i in range(first)], vehicle_types=types,
        distance_matrices=costs, duration_matrices=times,
    )
    return data, data.replace(clients=clients(EAGER * UNASSIGNED_PENALTY)), stops, list(kinds.values())


def _trips(solution: Any) -> List[Tuple[int, List[int]]]:
    """Vehicle type and clients, in order, of every trip of a PyVRP plan."""
    trips = [(route.vehicle_type(), [a.idx for a in route.schedule() if a.is_client()]) for route in solution.routes()]
    return [trip for trip in trips if trip[1]]


class _Stop:
    """The stopping rule of the search, as PyVRP asks for it once per iteration."""

    def __init__(self, iterations: int, deadline: float) -> None:
        self.iterations, self.deadline, self.calls, self.reason = iterations, deadline, 0, "iterations"

    def __call__(self, best_cost: float) -> bool:
        if time.monotonic() > self.deadline:
            self.reason = "time"
            return True
        self.calls += 1
        return self.calls > self.iterations and best_cost < _NO_PLAN


def _trace(data: Sequence[Any], before: int, points: int = 40) -> List[Dict[str, Any]]:
    """Cost of the best plan that keeps every rule, at the iterations of the second half where it fell."""
    steps = []
    for number, entry in enumerate(data, before + 1):
        cost = round(entry.best_cost / _MONEY, 3)
        if entry.best_feas and (not steps or cost < steps[-1]["objective"]):
            steps.append({"phase": number, "objective": cost})
    if len(steps) > points:
        keep = {round(i * (len(steps) - 1) / (points - 1)) for i in range(points)}
        steps = [step for i, step in enumerate(steps) if i in keep]
    return steps


def solve_specialist(
    problem: FleetProblem,
    *,
    oracle: DistanceOracle,
    stop_ids: Optional[Sequence[str]] = None,
    vehicles: Optional[Sequence[Vehicle]] = None,
    iterations: int = DEFAULT_ITERATIONS,
    time_budget_s: float = DEFAULT_TIME_BUDGET_S,
    seed: int = 42,
) -> Tuple[List[Route], List[str], Dict[str, Any]]:
    """``(routes, unassigned_stop_ids, diagnostics)`` of the best plan found."""
    from pyvrp import Route as Trip, Solution, solve  # noqa: PLC0415

    started = time.monotonic()
    budget = max(time_budget_s, 0.5)
    problem = with_vehicles(problem, vehicles)
    wanted = [s.id for s in problem.active_stops] if stop_ids is None else [s for s in stop_ids if problem.stop(s).active]
    data, eager, stops, trucks = _build(problem, oracle, wanted)
    diagnostics: Dict[str, Any] = {
        "algorithm": "pyvrp_iterated_local_search", "solver_version": metadata.version("pyvrp"), "seed": seed,
        "iteration_limit": iterations, "time_budget_s": time_budget_s, "iterations": 0, "stopped_by": "nothing to plan", "found_a_plan": False,
    }
    routes: List[Route] = []
    if data is not None:
        opening = solve(eager, stop=_Stop(iterations // 2, started + budget / 2), seed=seed, collect_stats=False)
        start = Solution(data, [Trip(data, visits, kind) for kind, visits in _trips(opening.best)]) if opening.is_feasible() else None
        stop = _Stop(iterations - iterations // 2, started + budget)
        result = solve(data, stop=stop, seed=seed, initial_solution=start)
        free = [list(group) for group in trucks]
        if result.is_feasible():
            routes = [evaluate_route(problem, oracle, free[kind].pop(0), [stops[i] for i in visits]) for kind, visits in _trips(result.best)]
        diagnostics.update(
            iterations=opening.num_iterations + result.num_iterations, stopped_by=stop.reason, found_a_plan=bool(result.is_feasible()),
            objective_trace=_trace(result.stats.data, opening.num_iterations),
        )
    served = {sid for r in routes for sid in r.stop_ids}
    diagnostics["elapsed_s"] = round(time.monotonic() - started, 3)
    return routes, [sid for sid in wanted if sid not in served], diagnostics
