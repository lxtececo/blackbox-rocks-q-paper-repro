"""Quantum-assisted fleet solver (cluster-first / route-second).

The QUBO decides the globally-coupled part - which truck serves which
micro-cluster - and the classical improver sequences each truck's stops.
Large fleets are handled by **batched decomposition**: the depot partition
and the vehicle/cluster batching keep every individual QUBO inside the
width a real device (or a simulator) can actually take, while the plan as
a whole still covers all 600+ delivery points.

Every batch is a genuine QUBO solve; the diagnostics block reports how
many were issued, the total binaries and the per-batch energies so the UI
can show the quantum workload honestly rather than implying one giant
QPU call.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.optimizers.fleet.evaluate import solution_objective
from core.optimizers.fleet.classical_solver import (
    _insert_unassigned,
    _inter_route_relocate,
    _eliminate_routes,
    _repair_route,
    _serve_with_spare_vehicles,
    assign_stops_to_depots,
    with_vehicles,
)
from core.optimizers.fleet.geo import DistanceOracle
from core.optimizers.fleet.models import FleetProblem, Route, Vehicle
from core.optimizers.fleet.qubo import (
    MAX_QUBO_VARS,
    TARGET_FILL,
    FleetQubo,
    build_clusters,
    build_cluster_qubo,
)
from core.optimizers.fleet.samplers import (
    gate_qubit_cap,
    random_words,
    sample_gate_batches,
    sample_qubo,
)

logger = logging.getLogger(__name__)

#: Vehicles considered in a single QUBO batch. Small enough that the
#: cluster axis stays wide (assignment freedom is what we want on the
#: device), large enough that batches genuinely compete for load.
DEFAULT_VEHICLES_PER_BATCH = 8

#: Micro-clusters offered per vehicle inside a batch. More clusters means
#: finer assignment granularity on the device at the cost of QUBO width.
DEFAULT_CLUSTERS_PER_VEHICLE = 3

#: Assignment freedom a gate batch must keep. One cluster per vehicle makes
#: the QUBO trivial - there is nothing to choose - so a batch narrow enough
#: to fit the qubit cap only at that ratio is not worth a circuit.
MIN_GATE_CLUSTERS_PER_VEHICLE = 2


def _gate_batch_geometry(
    max_vars: int, vehicles_per_batch: int, execution_mode: str, platform: Optional[str] = None
) -> Tuple[int, int]:
    """Clamp ``(max_vars, vehicles_per_batch)`` to what QAOA can actually run.

    The batching layer exists so each QUBO stays inside the width a device or
    a simulator can take, but it used to size batches purely from capacity and
    then hand a 52-binary QUBO to a sampler capped at 20. In simulator mode
    that fell back to CPU annealing on every batch; in real mode it raised.
    Deriving the width from the cap keeps the scenario unbounded - it just
    costs more batches - which is the whole point of decomposing. A device
    narrower than the cap narrows the batches with it.
    """
    # Wider batches only slow the training on the simulator: 24 qubits take 16 times as long as 20.
    cap = min(gate_qubit_cap(execution_mode, platform), gate_qubit_cap("simulator"))
    # n_c * n_v + n_v <= cap, so n_v alone costs a binary per vehicle.
    max_vehicles = max(1, cap // (MIN_GATE_CLUSTERS_PER_VEHICLE + 1))
    return min(max_vars, cap), min(vehicles_per_batch, max_vehicles)


@dataclass
class _Batch:
    """One QUBO of the plan and the trucks it was offered."""

    depot_id: str
    vehicles: List[Vehicle]
    qubo: FleetQubo
    seed: int


def _next_batch(
    problem: FleetProblem,
    oracle: DistanceOracle,
    pending: List[str],
    vehicles: List[Vehicle],
    *,
    max_vars: int,
    clusters_per_vehicle: int,
    seed: int,
    depot_id: str,
) -> Tuple[List[str], Optional[FleetQubo]]:
    """The next stops of a depot and their QUBO for these trucks; no QUBO where none can be built."""
    # The encoding spends one binary per vehicle on the "truck is open"
    # indicator, so only `max_vars - n_v` is left for the assignment block.
    # Dividing by n_v alone overshoots by a cluster and the batch is then
    # rejected outright by build_cluster_qubo.
    n_v = len(vehicles)
    width = max(1, (max_vars - n_v) // n_v)

    # Size the batch so its demand roughly fills the trucks offered.
    demand_budget = sum(v.capacity for v in vehicles) * TARGET_FILL
    stops: List[str] = []
    running = 0.0
    for sid in pending:
        demand = problem.stop(sid).demand
        if stops and running + demand > demand_budget:
            break
        stops.append(sid)
        running += demand

    try:
        return stops, build_cluster_qubo(
            problem,
            oracle,
            stops,
            vehicles,
            n_clusters=min(width, max(1, n_v * clusters_per_vehicle), len(stops)),
            max_vars=max_vars,
            seed=seed,
        )
    except ValueError as exc:
        logger.warning("[fleet-quantum] batch skipped at depot=%s: %s", depot_id, exc)
        return stops, None


def _fingerprint(batch: "_Batch") -> str:
    """The same text for the same trucks, groups of stops and coefficients."""
    digest = hashlib.sha256(repr((batch.qubo.vehicle_ids, [c.stop_ids for c in batch.qubo.clusters], float(batch.qubo.const))).encode())
    for block in (batch.qubo.q, batch.qubo.Q):
        digest.update(np.asarray(block, float).tobytes())
    return digest.hexdigest()[:16]


_Queues = Dict[str, Tuple[List[str], List[Vehicle]]]


def _queues(
    problem: FleetProblem, oracle: DistanceOracle, stop_ids: Optional[Sequence[str]], vehicles: Optional[Sequence[Vehicle]]
) -> Tuple[_Queues, List[str]]:
    """Open stops and free trucks of each depot, and the stops no depot with a truck can take."""
    by_depot, homeless = assign_stops_to_depots(problem, oracle, stop_ids)
    trucks: Dict[str, List[Vehicle]] = {}
    for vehicle in vehicles if vehicles is not None else problem.usable_vehicles:
        trucks.setdefault(vehicle.depot_id, []).append(vehicle)
    queues: _Queues = {}
    for depot_id, stops in by_depot.items():
        if stops and trucks.get(depot_id):
            queues[depot_id] = (list(stops), sorted(trucks[depot_id], key=lambda v: (-v.capacity, v.id)))
        else:
            homeless.extend(stops)
    return queues, homeless


def _plan_round(
    problem: FleetProblem,
    oracle: DistanceOracle,
    queues: _Queues,
    group: Sequence[str],
    *,
    every_batch: bool,
    max_vars: int,
    vehicles_per_batch: int,
    clusters_per_vehicle: int,
    seed: int,
) -> Tuple[List[_Batch], List[str]]:
    """The next batch of these depots, or all of them, and the stops no QUBO could be built for."""
    planned: List[_Batch] = []
    skipped: List[str] = []
    for depot_id in group:
        pending, free = queues[depot_id]
        while pending and free and (every_batch or not planned):
            offered = free[: max(1, vehicles_per_batch)]
            batch_seed = seed + len(planned)
            stops, qubo = _next_batch(
                problem, oracle, pending, offered,
                max_vars=max_vars, clusters_per_vehicle=clusters_per_vehicle,
                seed=batch_seed, depot_id=depot_id,
            )
            pending = pending[len(stops):]
            if qubo is None:
                skipped.extend(stops)
                continue
            planned.append(_Batch(depot_id, offered, qubo, batch_seed))
            free = free[len(offered):]
        queues[depot_id] = (pending, free)
    return planned, skipped


def device_circuits(problem: FleetProblem, *, oracle: DistanceOracle, platform: Optional[str],
                    config: Optional[Dict[str, Any]] = None) -> List[int]:
    """Qubits of every circuit a run of this plan measures on a gate device; nothing is sampled."""
    cfg = dict(config or {})
    max_vars, vehicles_per_batch = _gate_batch_geometry(
        int(cfg.get("max_qubo_vars", MAX_QUBO_VARS)), int(cfg.get("vehicles_per_batch", DEFAULT_VEHICLES_PER_BATCH)),
        "real", platform,
    )
    queues, _ = _queues(problem, oracle, None, None)
    planned, _ = _plan_round(
        problem, oracle, queues, list(queues), every_batch=True, max_vars=max_vars, vehicles_per_batch=vehicles_per_batch,
        clusters_per_vehicle=int(cfg.get("clusters_per_vehicle", DEFAULT_CLUSTERS_PER_VEHICLE)), seed=int(cfg.get("seed", 42)),
    )
    return [batch.qubo.n_vars for batch in planned]


def solve_quantum(
    problem: FleetProblem,
    *,
    oracle: DistanceOracle,
    backend: str = "numpy",
    platform: str = "cpu",
    execution_mode: str = "simulator",
    stop_ids: Optional[Sequence[str]] = None,
    vehicles: Optional[Sequence[Vehicle]] = None,
    max_vars: int = MAX_QUBO_VARS,
    vehicles_per_batch: int = DEFAULT_VEHICLES_PER_BATCH,
    clusters_per_vehicle: int = DEFAULT_CLUSTERS_PER_VEHICLE,
    sampler_options: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    sequence_budget_s: float = 1.0,
    classical_polish: bool = True,
    polish_budget_s: float = 5.0,
    words: Optional[int] = None,
    words_seed: int = 0,
) -> Tuple[List[Route], List[str], Dict[str, Any]]:
    """Solve the fleet problem with a QUBO assignment layer.

    ``words``: the control. Each QUBO is answered by the best of that many
    random words in place of the sampler. ``seed`` still groups the stops, so
    the control gets the QUBOs of the run for as long as both leave the same
    stops and trucks over; ``words_seed`` draws the words.

    Returns ``(routes, unassigned_stop_ids, diagnostics)`` - the same
    triple as :func:`core.optimizers.fleet.classical_solver.solve_classical`
    so the service layer can treat every method uniformly.
    """
    started = time.monotonic()
    options = dict(sampler_options or {})
    if backend == "gate":
        max_vars, vehicles_per_batch = _gate_batch_geometry(
            max_vars, vehicles_per_batch, execution_mode, platform
        )
    problem = with_vehicles(problem, vehicles)
    pool = problem.usable_vehicles

    routes: List[Route] = []
    batches: List[Dict[str, Any]] = []
    energy_trace: List[float] = []
    total_binaries = 0
    backend_names: List[str] = []
    vendor_runs: List[Dict[str, Any]] = []
    groups = groups_on_one_truck = 0
    device_cost: Optional[Dict[str, Any]] = None
    fallback_reasons: List[str] = []

    # Open stops and free trucks of each depot.
    queues, homeless = _queues(problem, oracle, stop_ids, vehicles)
    unassigned = list(homeless)

    # On a gate device every batch of the plan is prepared first and all circuits travel in one
    # submit: one wait in the queue and one task fee. Elsewhere the batches run one after another.
    one_submit = backend == "gate" and (execution_mode or "").strip().lower() == "real"
    for group in ([list(queues)] if one_submit else [[depot_id] for depot_id in queues]):
        while True:
            planned, skipped = _plan_round(
                problem, oracle, queues, group, every_batch=one_submit,
                max_vars=max_vars, vehicles_per_batch=vehicles_per_batch,
                clusters_per_vehicle=clusters_per_vehicle, seed=seed + len(batches),
            )
            unassigned.extend(skipped)
            if not planned:
                break

            if words is not None:
                outcomes = [random_words(batch.qubo, words=words, seed=words_seed + len(batches) + k) for k, batch in enumerate(planned)]
            elif one_submit:
                outcomes = sample_gate_batches(
                    [batch.qubo for batch in planned],
                    platform=platform,
                    execution_mode=execution_mode,
                    seeds=[batch.seed for batch in planned],
                    **{k: options[k] for k in ("shots", "reps", "max_cost_usd") if k in options},
                )
            else:
                outcomes = [
                    sample_qubo(
                        batch.qubo,
                        backend=backend,
                        platform=platform,
                        execution_mode=execution_mode,
                        seed=batch.seed,
                        **options,
                    )
                    for batch in planned
                ]

            for position, (batch, outcome) in enumerate(zip(planned, outcomes)):
                total_binaries += batch.qubo.n_vars
                backend_names.append(outcome.backend_name)
                if position == 0:  # the circuits of a round share one submit
                    vendor_runs.extend(outcome.extra.get("vendor_runs") or [])
                    device_cost = outcome.extra.get("device_cost") or device_cost
                if outcome.fallback_reason:
                    fallback_reasons.append(outcome.fallback_reason)
                energy_trace.extend(outcome.energy_trace)

                trucks_of = [
                    sum(int(outcome.bits[batch.qubo.index[(c, v)]]) for v in range(len(batch.qubo.vehicle_ids)))
                    for c in range(len(batch.qubo.clusters))
                ]
                groups += len(trucks_of)
                groups_on_one_truck += trucks_of.count(1)
                assignment, cluster_misses = batch.qubo.decode(outcome.bits)
                unassigned.extend(cluster_misses)

                used_vehicle_ids = set()
                for vehicle in batch.vehicles:
                    assigned = assignment.get(vehicle.id, [])
                    if not assigned:
                        continue
                    route, dropped = _repair_route(
                        problem,
                        oracle,
                        vehicle,
                        assigned,
                        sequence_budget_s=sequence_budget_s,
                    )
                    unassigned.extend(dropped)
                    if not route.is_empty:
                        routes.append(route)
                        used_vehicle_ids.add(vehicle.id)

                batches.append(
                    {
                        "depot_id": batch.depot_id,
                        "clusters": len(batch.qubo.clusters),
                        "vehicles": len(batch.vehicles),
                        "binaries": batch.qubo.n_vars,
                        "fingerprint": _fingerprint(batch),
                        "energy": round(float(outcome.energy), 4),
                        "backend": outcome.backend_name,
                        "reads": outcome.reads,
                        "elapsed_ms": outcome.elapsed_ms,
                        **{k: outcome.extra[k] for k in ("sweeps", "restarts", "shots", "reps", "optimizer_iterations") if k in outcome.extra},
                    }
                )

                # A truck the batch left empty is free again.
                pending, free = queues[batch.depot_id]
                free = [v for v in batch.vehicles if v.id not in used_vehicle_ids] + free
                queues[batch.depot_id] = (pending, sorted(free, key=lambda v: (-v.capacity, v.id)))
            if one_submit:
                break

        for depot_id in group:
            unassigned.extend(queues[depot_id][0])

    deadline = time.monotonic() + 5.0
    unassigned, inserted = _insert_unassigned(
        problem, oracle, routes, unassigned, deadline
    )

    # Stops the QUBO batches could not place still have to be delivered.
    # Spin up trucks that no batch used before declaring anything unserved.
    spare_routes = 0
    if unassigned:
        used = {r.vehicle_id for r in routes}
        spare = [v for v in pool if v.id not in used]
        unassigned, extra = _serve_with_spare_vehicles(
            problem,
            oracle,
            spare,
            unassigned,
            sequence_budget_s=sequence_budget_s,
        )
        routes.extend(extra)
        spare_routes = len(extra)

    repaired_objective = solution_objective([r for r in routes if not r.is_empty and r.feasible], unassigned)

    # Hybrid polish: production annealing pipelines always hand the device
    # output to a classical refiner. Reported in diagnostics so the UI can
    # state plainly that the plan is device-assigned, classically refined.
    polish_moves = 0
    routes_eliminated = 0
    if classical_polish and len(routes) > 1:
        deadline = time.monotonic() + max(polish_budget_s, 0.5)
        routes, polish_moves = _inter_route_relocate(
            problem,
            oracle,
            routes,
            deadline,
        )
        routes = [r for r in routes if not r.is_empty]

        # Relocation only moves stops between trucks, so on its own it can
        # never retire one. Batching hands each batch its full vehicle slice,
        # so without this sweep the plan is pinned at one route per vehicle
        # no matter what the device returned.
        routes, routes_eliminated = _eliminate_routes(
            problem, oracle, routes, deadline
        )
        routes = [r for r in routes if not r.is_empty]

        # The polish pass frees slack; give the leftovers one more shot.
        if unassigned:
            unassigned, late = _insert_unassigned(
                problem, oracle, routes, unassigned, time.monotonic() + 3.0
            )
            inserted += late

    diagnostics = {
        "algorithm": "cluster_qubo_assignment+classical_sequencing",
        "classical_polish": bool(classical_polish),
        "polish_moves": polish_moves,
        "routes_eliminated": routes_eliminated,
        "spare_vehicle_routes": spare_routes,
        "qubo_batches": len(batches),
        "qubo_total_binaries": total_binaries,
        "qubo_max_binaries": max((b["binaries"] for b in batches), default=0),
        "batches": batches,
        "energy_trace": [round(float(e), 6) for e in energy_trace[:400]],
        "backends": sorted(set(backend_names)),
        "vendor_runs": vendor_runs,
        "device_cost": device_cost,
        "fallbacks": sorted(set(fallback_reasons)),
        "late_insertions": inserted,
        "stages": {"groups": groups, "groups_on_one_truck": groups_on_one_truck, "repaired_objective": round(repaired_objective, 3)},
        "elapsed_s": round(time.monotonic() - started, 3),
    }
    return [r for r in routes if not r.is_empty], unassigned, diagnostics


def preview_clusters(    problem: FleetProblem,
    oracle: DistanceOracle,
    stop_ids: Sequence[str],
    *,
    n_clusters: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Cluster preview for the UI's 'what the QPU actually sees' panel."""
    return [
        cluster.to_dict()
        for cluster in build_clusters(
            problem, oracle, stop_ids, n_clusters=n_clusters, seed=seed
        )
    ]
