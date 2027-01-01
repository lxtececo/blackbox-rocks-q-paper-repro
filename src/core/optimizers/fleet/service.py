"""Fleet solve orchestration: method catalogue, execution and artifacts.

This is the fleet analogue of the portfolio executor layer. It owns:

* ``FLEET_METHODS`` - the method x paradigm x platform catalogue the UI
  and the API both read, so there is one source of truth.
* :func:`solve_fleet_problem` - runs a method, optionally runs the
  classical baseline alongside it for a like-for-like comparison, and
  emits ``execution_steps`` in the exact shape Job History already
  renders for portfolio runs.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from core import run_checks
from core.diagnostics.vendor_links import vendor_link_artifacts_from_runs
from core.optimizers.quantum.shared.circuit_runner import runs_on_vendor_cloud
from core.optimizers.fleet.classical_solver import solve_classical
from core.optimizers.fleet.evaluate import build_oracle, finalise_solution
from core.optimizers.fleet.geo import DistanceOracle
from core.optimizers.fleet.models import FleetProblem, FleetSolution, Route
from core.optimizers.fleet.quantum_solver import solve_quantum
from core.optimizers.fleet.specialist_solver import (
    DEFAULT_ITERATIONS,
    DEFAULT_TIME_BUDGET_S,
    MAX_ITERATIONS,
    MAX_TIME_BUDGET_S,
    solve_specialist,
)
from core.hardware_platforms import GATE_PLATFORMS

logger = logging.getLogger(__name__)

#: Diagnostics keys rendered as artifacts or charts rather than raw detail rows.
_NON_DETAIL_DIAGNOSTICS = frozenset(
    {"energy_trace", "objective_trace", "batches", "vendor_runs", "stages"}
)

#: Entitlement keys the fleet endpoints enforce.
VERTICAL_ENTITLEMENT = "fleet.routing"
QUANTUM_ENTITLEMENT = "fleet.quantum"


#: Method catalogue. ``backend`` selects the sampler in
#: :mod:`core.optimizers.fleet.samplers`; ``paradigm`` and ``platforms``
#: line up with the finance vertical's vocabulary so the UI can reuse its
#: provider chips. ``entitlement`` is the key the endpoint enforces.
FLEET_METHODS: Dict[str, Dict[str, Any]] = {
    "pyvrp": {
        "label": "PyVRP (specialist solver)",
        "paradigm": "classical",
        "family": "classical",
        "backend": "pyvrp",
        "platforms": ["cpu"],
        "execution_modes": ["classical"],
        "baseline": True,
        "description": (
            "PyVRP, an open-source solver made for routing with time windows. "
            "The benchmark: every other method is compared with its plan. In "
            "our measurements it found the proven optimum of all 40 small "
            "networks."
        ),
        "entitlement": VERTICAL_ENTITLEMENT,
    },
    "classical": {
        "label": "Savings + Local Search",
        "paradigm": "classical",
        "family": "classical",
        "backend": None,
        "platforms": ["cpu"],
        "execution_modes": ["classical"],
        "baseline": False,
        "description": (
            "Clarke-Wright savings construction refined by 2-opt, Or-opt and "
            "inter-route relocation, our own heuristic. The fastest method. In "
            "our measurements its plans cost 24% more than the best known ones "
            "with 90 stops and 6% more with 120."
        ),
        "entitlement": VERTICAL_ENTITLEMENT,
    },
    "simulated-annealing": {
        "label": "Simulated Annealing (quantum-inspired)",
        "paradigm": "classical",
        "family": "quantum_inspired",
        "backend": "numpy",
        "platforms": ["cpu"],
        "execution_modes": ["simulator"],
        "baseline": False,
        "description": (
            "Cluster-to-vehicle assignment QUBO annealed on CPU. Same "
            "encoding the annealer runs, without the device."
        ),
        "entitlement": QUANTUM_ENTITLEMENT,
    },
    "qubo-annealing": {
        "label": "QUBO Annealing",
        "paradigm": "dwave-quantum",
        "family": "annealing",
        "backend": "dwave",
        "platforms": ["dwave"],
        "execution_modes": ["simulator", "real"],
        "baseline": False,
        "description": (
            "Cluster-to-vehicle assignment QUBO solved with D-Wave Ocean: "
            "simulated annealing in simulator mode, Leap hybrid on hardware."
        ),
        "entitlement": QUANTUM_ENTITLEMENT,
    },
    "qaoa": {
        "label": "QAOA (gate-based)",
        "paradigm": "ibm-quantum",
        "family": "gate",
        "backend": "gate",
        "platforms": list(GATE_PLATFORMS),
        "execution_modes": ["simulator", "real"],
        "baseline": False,
        "description": (
            "The same assignment QUBO mapped to an Ising Hamiltonian and "
            "sampled with QAOA. Parameters train on a simulator; on real "
            "hardware the final circuits of all batches are measured on the "
            "chosen device in one job. The width of a batch follows the device."
        ),
        "entitlement": QUANTUM_ENTITLEMENT,
    },
}

#: Every other method is compared with the plan of this one, which is also the default.
BENCHMARK_METHOD = "pyvrp"
DEFAULT_METHOD = BENCHMARK_METHOD

#: Entitlement key required for any real-hardware fleet submit.
HARDWARE_ENTITLEMENT = "solver.quantum_hardware"


def list_methods() -> List[Dict[str, Any]]:
    """Method catalogue for the UI picker."""
    return [
        {
            "method": key,
            "label": spec["label"],
            "paradigm": spec["paradigm"],
            "family": spec["family"],
            "platforms": list(spec["platforms"]),
            "execution_modes": list(spec["execution_modes"]),
            "baseline": spec["baseline"],
            "description": spec["description"],
            "entitlement": spec["entitlement"],
            "default": key == DEFAULT_METHOD,
        }
        for key, spec in FLEET_METHODS.items()
    ]


def resolve_method(method: Optional[str]) -> Tuple[str, Dict[str, Any]]:
    """Validate a method name and return ``(method, spec)``."""
    key = (method or DEFAULT_METHOD).strip().lower()
    if key not in FLEET_METHODS:
        raise ValueError(
            f"unknown fleet method '{method}'; expected one of {sorted(FLEET_METHODS)}"
        )
    return key, FLEET_METHODS[key]


def where_it_runs(spec: Dict[str, Any], platform: str, execution_mode: str) -> str:
    """The platform a run is recorded under.

    Gate methods only dispatch on the vendor in ``real`` mode - or on a
    vendor-hosted simulator the tenant can submit to with their own key.
    Anything else executes locally whichever vendor was asked for, so a local
    Qiskit result is never attributed to IBM or IonQ.
    """
    local = spec.get("backend") == "gate" and not runs_on_vendor_cloud(platform, execution_mode)
    return "cpu" if local else platform


def build_solver(
    method: str,
    *,
    platform: str,
    execution_mode: str,
    config: Optional[Dict[str, Any]] = None,
) -> Callable[..., Tuple[List[Route], List[str], Dict[str, Any]]]:
    """Return a uniform ``solver(problem, oracle=..., ...)`` callable.

    The disruption replanner reuses this, so the stops that lost their truck
    are planned by the method of the original plan.
    """
    key, spec = resolve_method(method)
    cfg = dict(config or {})

    if spec["backend"] == "pyvrp":
        def _specialist(problem, **kwargs):
            return solve_specialist(
                problem,
                iterations=min(int(cfg.get("iterations", DEFAULT_ITERATIONS)), MAX_ITERATIONS),
                time_budget_s=min(float(cfg.get("time_budget_s", DEFAULT_TIME_BUDGET_S)), MAX_TIME_BUDGET_S),
                seed=int(cfg.get("seed", 42)),
                **kwargs,
            )

        return _specialist

    if spec["backend"] is None:
        def _classical(problem, **kwargs):
            return solve_classical(
                problem,
                neighbours=int(cfg.get("neighbours", 16)),
                time_budget_s=float(cfg.get("time_budget_s", 20.0)),
                local_search=bool(cfg.get("local_search", True)),
                **kwargs,
            )

        return _classical

    sampler_options = {
        k: v
        for k, v in {
            "shots": cfg.get("shots"),
            "reads": cfg.get("reads"),
            "reps": cfg.get("reps"),
            "sweeps": cfg.get("sweeps"),
            "restarts": cfg.get("restarts"),
            "max_cost_usd": cfg.get("max_cost_usd"),
        }.items()
        if v is not None
    }

    def _quantum(problem, **kwargs):
        return solve_quantum(
            problem,
            backend=spec["backend"],
            platform=platform,
            execution_mode=execution_mode,
            max_vars=int(cfg.get("max_qubo_vars", 512)),
            vehicles_per_batch=int(cfg.get("vehicles_per_batch", 8)),
            clusters_per_vehicle=int(cfg.get("clusters_per_vehicle", 3)),
            classical_polish=bool(cfg.get("classical_polish", True)),
            sampler_options=sampler_options,
            **{"seed": int(cfg.get("seed", 42)), **kwargs},
        )

    _quantum.__name__ = f"fleet_{key.replace('-', '_')}"
    return _quantum


def _step(
    name: str,
    description: str,
    stage: str,
    *,
    details: Optional[Dict[str, Any]] = None,
    artifacts: Optional[List[Dict[str, Any]]] = None,
    warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return {
        "step": name,
        "name": name,
        "description": description,
        "stage": stage,
        "status": "completed",
        "details": details or {},
        "artifacts": artifacts or [],
        "errors": [],
        "warnings": warnings or [],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _artifact(
    name: str,
    kind: str,
    title: str,
    spec: Dict[str, Any],
    *,
    stage: str = "post",
    fmt: str = "chartjs",
) -> Dict[str, Any]:
    """Wrap a chart spec in the envelope ``StepArtifact.jsx`` expects.

    The renderer keys off ``format``/``spec``; a bare Chart.js object
    (``{type, data, options}``) falls through to "No renderable content".
    """
    return {
        "name": name,
        "kind": kind,
        "title": title,
        "stage": stage,
        "format": fmt,
        "spec": spec,
    }


def _convergence_artifact(diagnostics: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Line chart of solver progress - energy for QUBO, cost for classical."""
    energies = diagnostics.get("energy_trace") or []
    if energies:
        return _artifact(
            "cost_vs_iter",
            "convergence",
            "QUBO energy per sample",
            {
                "type": "line",
                "data": {
                    "labels": [str(i) for i in range(len(energies))],
                    "datasets": [
                        {
                            "label": "QUBO energy (best so far)",
                            "data": [float(e) for e in energies],
                            "borderColor": "#7c3aed",
                            "backgroundColor": "rgba(124, 58, 237, 0.15)",
                            "tension": 0.25,
                            "pointRadius": 0,
                        }
                    ],
                },
                "options": {
                    "scales": {"y": {"title": {"display": True, "text": "Energy"}}}
                },
            },
            stage="process",
        )

    trace = diagnostics.get("objective_trace") or []
    if not trace:
        return None
    return _artifact(
        "cost_vs_iter",
        "convergence",
        "Plan cost per optimisation phase",
        {
            "type": "line",
            "data": {
                "labels": [str(entry.get("phase", i)) for i, entry in enumerate(trace)],
                "datasets": [
                    {
                        "label": "Plan cost",
                        "data": [float(entry.get("objective", 0.0)) for entry in trace],
                        "borderColor": "#10b981",
                        "backgroundColor": "rgba(16, 185, 129, 0.15)",
                        "tension": 0.25,
                    }
                ],
            },
            "options": {"scales": {"y": {"title": {"display": True, "text": "Cost"}}}},
        },
        stage="process",
    )


def _route_map_artifact(problem: FleetProblem, solution: FleetSolution) -> Dict[str, Any]:
    """Geographic payload consumed by the fleet map renderer."""
    stop_ids = {
        visit.stop_id for route in solution.routes for visit in route.visits
    }
    stop_ids.update(solution.unassigned_stop_ids)
    return _artifact(
        "route_map",
        "route-map",
        "Dispatch plan",
        {
            "average_speed_kmh": problem.average_speed_kmh,
            "traffic_factor": problem.traffic_factor,
            "depots": [d.to_dict() for d in problem.depots],
            "stops": [problem.stop(sid).to_dict() for sid in sorted(stop_ids)],
            "routes": [r.to_dict() for r in solution.routes],
            "unassigned_stop_ids": list(solution.unassigned_stop_ids),
        },
        fmt="route-map",
    )


def _route_load_artifact(solution: FleetSolution) -> Dict[str, Any]:
    routes = solution.routes[:40]
    return _artifact(
        "route_load",
        "utilisation",
        "Load and stop count per vehicle",
        {
            "type": "bar",
            "data": {
                "labels": [r.vehicle_id for r in routes],
                "datasets": [
                    {
                        "label": "Load",
                        "data": [round(r.load, 2) for r in routes],
                        "backgroundColor": "rgba(102, 126, 234, 0.7)",
                    },
                    {
                        "label": "Stops",
                        "data": [len(r.visits) for r in routes],
                        "backgroundColor": "rgba(16, 185, 129, 0.7)",
                    },
                ],
            },
            "options": {"scales": {"y": {"beginAtZero": True}}},
        },
    )


def _comparison_artifact(
    solution: FleetSolution, baseline: FleetSolution
) -> Dict[str, Any]:
    labels = ["Distance (km)", "Cost", "Routes", "Unassigned"]
    return _artifact(
        "baseline_comparison",
        "comparison",
        "This run and the benchmark",
        {
            "type": "bar",
            "data": {
                "labels": labels,
                "datasets": [
                    {
                        "label": solution.method,
                        "data": [
                            solution.metrics.get("total_distance_km", 0.0),
                            solution.metrics.get("total_cost", 0.0),
                            solution.metrics.get("routes_used", 0),
                            solution.metrics.get("stops_unassigned", 0),
                        ],
                        "backgroundColor": "rgba(124, 58, 237, 0.7)",
                    },
                    {
                        "label": f"{baseline.method} (benchmark)",
                        "data": [
                            baseline.metrics.get("total_distance_km", 0.0),
                            baseline.metrics.get("total_cost", 0.0),
                            baseline.metrics.get("routes_used", 0),
                            baseline.metrics.get("stops_unassigned", 0),
                        ],
                        "backgroundColor": "rgba(107, 114, 128, 0.7)",
                    },
                ],
            },
            "options": {"scales": {"y": {"beginAtZero": True}}},
        },
    )


def _replan_delta_artifact(
    before: Dict[str, Any], after: Dict[str, Any]
) -> Dict[str, Any]:
    keys = [
        ("total_distance_km", "Distance (km)"),
        ("total_cost", "Cost"),
        ("routes_used", "Routes"),
        ("stops_unassigned", "Unserved"),
    ]
    return _artifact(
        "replan_delta",
        "comparison",
        "Pre-event plan vs recovered plan",
        {
            "type": "bar",
            "data": {
                "labels": [label for _, label in keys],
                "datasets": [
                    {
                        "label": "Before disruption",
                        "data": [float(before.get(k, 0) or 0) for k, _ in keys],
                        "backgroundColor": "rgba(107, 114, 128, 0.7)",
                    },
                    {
                        "label": "After replan",
                        "data": [float(after.get(k, 0) or 0) for k, _ in keys],
                        "backgroundColor": "rgba(124, 58, 237, 0.7)",
                    },
                ],
            },
            "options": {"scales": {"y": {"beginAtZero": True}}},
        },
    )


def _disposition_artifact(replan: Dict[str, Any]) -> Dict[str, Any]:
    """Where every stop ended up once the disruption was absorbed."""
    delivered = len(replan.get("completed_stops") or [])
    reassigned = int((replan.get("delta") or {}).get("stops_reassigned", 0) or 0)
    unserved = int(
        ((replan.get("solution") or {}).get("metrics") or {}).get("stops_unassigned", 0) or 0
    )
    held = max((replan.get("open_stops") or 0) - reassigned - unserved, 0)
    return _artifact(
        "stop_disposition",
        "disposition",
        "Stop disposition after the event",
        {
            "type": "pie",
            "data": {
                "labels": [
                    "Delivered before event",
                    "Moved to another vehicle",
                    "Kept original vehicle",
                    "Could not be served",
                ],
                "datasets": [
                    {
                        "data": [delivered, reassigned, held, unserved],
                        "backgroundColor": [
                            "rgba(16, 185, 129, 0.75)",
                            "rgba(124, 58, 237, 0.75)",
                            "rgba(102, 126, 234, 0.75)",
                            "rgba(239, 68, 68, 0.75)",
                        ],
                    }
                ],
            },
            "options": {},
        },
    )


def _route_map_artifact_from_dicts(
    problem: Dict[str, Any], solution: Dict[str, Any]
) -> Dict[str, Any]:
    """``_route_map_artifact`` for the replan path, which only has dicts.

    It draws the whole trip of every truck, the deliveries before the event included.
    """
    routes = solution.get("day_routes") or solution.get("routes") or []
    keep = {sid for route in routes for sid in (route.get("stop_ids") or [])}
    keep.update(solution.get("unassigned_stop_ids") or [])
    return _artifact(
        "route_map",
        "route-map",
        "Recovered dispatch plan",
        {
            "average_speed_kmh": problem.get("average_speed_kmh"),
            "traffic_factor": problem.get("traffic_factor"),
            "depots": problem.get("depots") or [],
            "stops": [s for s in (problem.get("stops") or []) if s.get("id") in keep],
            "routes": routes,
            "unassigned_stop_ids": list(solution.get("unassigned_stop_ids") or []),
        },
        fmt="route-map",
    )


def build_replan_steps(
    replan: Dict[str, Any], *, method: str = DEFAULT_METHOD
) -> List[Dict[str, Any]]:
    """Execution steps for a disruption replan.

    A replan is a real solve, so Job History should show the same
    three-stage narrative a fresh optimise gets rather than an empty list.
    """
    event = replan.get("event") or {}
    impact = replan.get("impact") or {}
    delta = replan.get("delta") or {}
    solution = replan.get("solution") or {}
    problem = replan.get("problem") or {}
    metrics = solution.get("metrics") or {}
    baseline_metrics = replan.get("baseline_metrics") or {}
    diagnostics = solution.get("diagnostics") or {}
    label = FLEET_METHODS.get(method, {}).get("label", method)

    solve_artifacts = []
    convergence = _convergence_artifact(diagnostics)
    if convergence:
        solve_artifacts.append(convergence)
    solve_artifacts.extend(
        vendor_link_artifacts_from_runs(diagnostics.get("vendor_runs"))
    )

    unserved = int(metrics.get("stops_unassigned", 0) or 0)
    return [
        _step(
            "disruption_intake",
            f"Register the {str(event.get('kind', 'disruption')).replace('_', ' ')} "
            "and lock in completed deliveries",
            "pre",
            details={
                "kind": event.get("kind"),
                "at_min": replan.get("at_min"),
                "target_id": event.get("target_id"),
                "magnitude": event.get("magnitude"),
                "summary": impact.get("summary"),
                "delivered_before_event": len(replan.get("completed_stops") or []),
                "open_stops": replan.get("open_stops"),
                "vehicles_available": replan.get("vehicles_available"),
            },
        ),
        _step(
            "recovery_solve",
            f"Let the trucks that are out go on and plan the stops without a truck with {label}",
            "process",
            details={
                "method": method,
                "platform": solution.get("platform"),
                "execution_mode": solution.get("execution_mode"),
                **{
                    k: v
                    for k, v in diagnostics.items()
                    if k not in _NON_DETAIL_DIAGNOSTICS
                },
            },
            artifacts=solve_artifacts,
        ),
        _step(
            "replan_delta",
            "Compare the recovered plan against the pre-event plan",
            "post",
            details={
                "stops_reassigned": delta.get("stops_reassigned"),
                "distance_delta_km": delta.get("distance_km"),
                "cost_delta": delta.get("cost"),
                "routes_delta": delta.get("routes_used"),
                "unassigned_delta": delta.get("unassigned"),
                **metrics,
            },
            artifacts=[
                _replan_delta_artifact(baseline_metrics, metrics),
                _disposition_artifact(replan),
                _route_map_artifact_from_dicts(problem, solution),
            ],
            warnings=(
                [f"{unserved} stops could not be served after the event"]
                if unserved
                else []
            ),
        ),
    ]


def compare_to_baseline(
    solution: FleetSolution, baseline: FleetSolution
) -> Dict[str, Any]:
    """Percentage deltas of a run against the benchmark."""

    def _pct(key: str) -> float:
        base = float(baseline.metrics.get(key, 0.0))
        value = float(solution.metrics.get(key, 0.0))
        if abs(base) < 1e-9:
            return 0.0
        return round(100.0 * (value - base) / base, 2)

    return {
        "baseline_method": baseline.method,
        "baseline_label": FLEET_METHODS[baseline.method]["label"],
        "baseline_objective": round(baseline.objective, 3),
        "baseline_metrics": baseline.metrics,
        "objective_delta_pct": round(100.0 * (solution.objective / baseline.objective - 1.0), 2) if baseline.objective else 0.0,
        "distance_delta_pct": _pct("total_distance_km"),
        "cost_delta_pct": _pct("total_cost"),
        "routes_delta": solution.metrics.get("routes_used", 0)
        - baseline.metrics.get("routes_used", 0),
        "unassigned_delta": solution.metrics.get("stops_unassigned", 0)
        - baseline.metrics.get("stops_unassigned", 0),
        "objective_delta": round(solution.objective - baseline.objective, 3),
        "wins": solution.objective < baseline.objective,
    }


def _effort(solution: FleetSolution, baseline: Optional[FleetSolution], seconds_used: float) -> Dict[str, Any]:
    """What the run and the benchmark have counted."""
    d, other = solution.diagnostics, baseline.diagnostics if baseline else None

    def search(diagnostics: Dict[str, Any]) -> str:
        if "iterations" in diagnostics:
            over = diagnostics["iterations"] > diagnostics["iteration_limit"]
            return run_checks.plural(diagnostics["iterations"], "iteration") + (f", more than the {run_checks.count(diagnostics['iteration_limit'])} set: no valid plan before" if over else "")
        return "the steps above" if "qubo_batches" in diagnostics else "one construction, then local search"

    def rule(diagnostics: Dict[str, Any]) -> str:
        if "stopped_by" in diagnostics:
            return {
                "iterations": f"{run_checks.count(diagnostics['iteration_limit'])} iterations done",
                "time": f"time limit of {diagnostics['time_budget_s']:g} s",
            }.get(diagnostics["stopped_by"], diagnostics["stopped_by"])
        if "qubo_batches" in diagnostics:
            return "all samples drawn and every trip repaired"
        return f"time limit of {diagnostics['time_budget_s']:g} s" if diagnostics.get("hit_time_budget") else "no move lowers the cost any more"

    batches = d.get("batches") or []
    rows = []
    if batches:
        first, widths = batches[0], [b["binaries"] for b in batches]
        size = f"{min(widths)} to {max(widths)}" if min(widths) != max(widths) else str(widths[0])
        rows.append(run_checks.effort_row("Assignment problems", f"{run_checks.plural(len(batches), 'QUBO')} of {size} binaries"))
        if "optimizer_iterations" in first:
            evaluations = sum(b["optimizer_iterations"] for b in batches)
            rows.append(run_checks.effort_row(
                "Training", f"{run_checks.plural(evaluations, 'evaluation')} of {run_checks.count(first['shots'])} shots", note="On the simulator, for the angles of the circuits."))
            rows.append(run_checks.effort_row("Final samples", f"{run_checks.count(first['shots'])} shots for each of {run_checks.plural(len(batches), 'circuit')}"))
        elif "sweeps" in first:
            rows.append(run_checks.effort_row(
                "Samples", f"{run_checks.plural(first['restarts'], 'start')} of {run_checks.count(first['sweeps'])} sweeps for each QUBO",
                note="A sweep tries to flip every binary once."))
        else:
            rows.append(run_checks.effort_row("Samples", f"{run_checks.plural(first['reads'], 'read')} for each QUBO"))
        rows.append(run_checks.effort_row(
            "Classical steps", f"{run_checks.plural(d.get('late_insertions', 0), 'stop')} inserted, {run_checks.plural(d.get('polish_moves', 0), 'stop')} moved, "
                               f"{run_checks.plural(d.get('routes_eliminated', 0), 'truck')} saved"))
    rows += [
        run_checks.effort_row("Search", search(d), search(other)) if other else None if batches else run_checks.effort_row("Search", search(d)),
        run_checks.effort_row("Time", run_checks.seconds(seconds_used), run_checks.seconds(other["elapsed_s"]) if other else None),
        run_checks.effort_row("Stopped when", rule(d), rule(other) if other else None),
    ]
    return run_checks.effort_block(rows, FLEET_METHODS[baseline.method]["label"] if baseline else None)


def _controls(
    problem: FleetProblem,
    oracle: DistanceOracle,
    solution: FleetSolution,
    baseline: Optional[FleetSolution],
    solver: Callable[..., Tuple[List[Route], List[str], Dict[str, Any]]],
    seconds_used: float,
    seed: int,
) -> Dict[str, Any]:
    """The plan next to plans from random words, which take the same steps on the same groups of stops."""
    batches = solution.diagnostics["batches"]
    words = batches[0]["reads"]

    def once(number: int) -> FleetSolution:
        routes, unassigned, diagnostics = solver(problem, oracle=oracle, words=words, words_seed=seed + 7919 * (number + 1))
        return finalise_solution(problem, routes, unassigned, method="random-words", platform="cpu", execution_mode="simulator", diagnostics=diagnostics)

    started = time.monotonic()
    first = once(0)
    spent = time.monotonic() - started
    budget = min(seconds_used, run_checks.CONTROL_SECONDS)
    timed = run_checks.passes_in_time(budget, first, spent, once, lambda plan: plan.objective)
    plans = {"run": solution, "number": first, "time": timed.best}

    def row(label: str, value: Callable[[FleetSolution], Dict[str, Any]]) -> Dict[str, Any]:
        return {"label": label, "cells": {k: run_checks.cell(text="-") if p is None else value(p) for k, p in plans.items()}}

    def sampled(plan: FleetSolution) -> Dict[str, Any]:
        stage = plan.diagnostics["stages"]
        return run_checks.cell(text=f"{stage['groups_on_one_truck']} of {stage['groups']}", valid=stage["groups_on_one_truck"] == stage["groups"])

    def shared(plan: FleetSolution) -> Dict[str, Any]:
        same = sum(a["fingerprint"] == b["fingerprint"] for a, b in zip(batches, plan.diagnostics["batches"]))
        return run_checks.cell(text=f"{same} of {len(plan.diagnostics['batches'])}")

    return run_checks.controls_block(
        measure="Plan cost", better="lower", digits=1,
        columns=[
            {"key": "run", "label": "This run", "sub": ""},
            {"key": "number", "label": "Random words", "sub": f"same number, {run_checks.count(words)} for each QUBO"},
            {"key": "time", "label": "Random words", "sub": run_checks.time_label(budget, seconds_used, timed)},
        ],
        rows=[
            row("QUBOs that are those of this run", shared),
            row("As sampled: groups of stops on exactly one truck", sampled),
            row("After repair", lambda p: run_checks.cell(p.diagnostics["stages"]["repaired_objective"])),
            row("Returned plan, after local search", lambda p: run_checks.cell(p.objective)),
        ],
        reference={"label": FLEET_METHODS[baseline.method]["label"], "value": round(baseline.objective, 3)} if baseline else None,
        reading=run_checks.reading_of(solution.objective, first.objective, None if timed.best is None else timed.best.objective, what="plan cost"),
    )


def solve_fleet_problem(
    problem: FleetProblem,
    *,
    method: str = DEFAULT_METHOD,
    platform: Optional[str] = None,
    execution_mode: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    with_baseline: bool = True,
    with_controls: bool = False,
    benchmark: str = BENCHMARK_METHOD,
    oracle: Optional[DistanceOracle] = None,
) -> Dict[str, Any]:
    """Solve ``problem`` with ``method`` and return a job-shaped result.

    ``with_baseline`` adds the plan of ``benchmark``, ``with_controls`` the
    plans that random words give through the same steps.

    The return value is a plain dict so it can be persisted straight into
    ``OptimizationLog.optimization_result`` and re-rendered by the SPA:
    ``{solution, baseline, comparison, execution_steps, metrics, ...}``.
    """
    started = time.monotonic()
    key, spec = resolve_method(method)
    resolved_platform = (platform or spec["platforms"][0]).strip().lower()
    if resolved_platform not in spec["platforms"]:
        raise ValueError(
            f"platform '{resolved_platform}' is not supported by method '{key}'; "
            f"expected one of {spec['platforms']}"
        )
    resolved_mode = (execution_mode or spec["execution_modes"][0]).strip().lower()
    if resolved_mode not in spec["execution_modes"]:
        raise ValueError(
            f"execution_mode '{resolved_mode}' is not supported by method '{key}'; "
            f"expected one of {spec['execution_modes']}"
        )

    resolved_platform = where_it_runs(spec, resolved_platform, resolved_mode)

    oracle = oracle or build_oracle(problem)
    steps: List[Dict[str, Any]] = [
        _step(
            "problem_setup",
            "Load the delivery network and build the distance model",
            "pre",
            details={
                "scenario": problem.name,
                "depots": len(problem.depots),
                "stops": len(problem.active_stops),
                "vehicles": len(problem.usable_vehicles),
                "service_radius_km": round(problem.service_radius_km, 1),
                "traffic_factor": problem.traffic_factor,
            },
        )
    ]

    solver = build_solver(
        key, platform=resolved_platform, execution_mode=resolved_mode, config=config
    )
    if with_controls:
        oracle.fill()  # the run and its controls are timed against each other
    solve_started = time.monotonic()
    routes, unassigned, diagnostics = solver(problem, oracle=oracle)
    solution = finalise_solution(
        problem,
        routes,
        unassigned,
        method=key,
        platform=resolved_platform,
        execution_mode=resolved_mode,
        diagnostics=diagnostics,
    )
    solve_seconds = time.monotonic() - solve_started

    solve_artifacts = []
    convergence = _convergence_artifact(diagnostics)
    if convergence:
        solve_artifacts.append(convergence)
    solve_artifacts.extend(
        vendor_link_artifacts_from_runs(diagnostics.get("vendor_runs"))
    )
    steps.append(
        _step(
            "solve",
            f"Optimise routes with {spec['label']}",
            "process",
            details={
                "method": key,
                "platform": resolved_platform,
                "execution_mode": resolved_mode,
                **{
                    k: v
                    for k, v in diagnostics.items()
                    if k not in _NON_DETAIL_DIAGNOSTICS
                },
            },
            artifacts=solve_artifacts,
            warnings=list(diagnostics.get("fallbacks") or []),
        )
    )

    baseline: Optional[FleetSolution] = None
    comparison: Optional[Dict[str, Any]] = None
    controls: Optional[Dict[str, Any]] = None
    check_warnings: List[str] = []
    if with_baseline and key != benchmark:
        # A finished run is worth keeping, so a check that fails leaves a note and not an error.
        try:
            limit = (config or {}).get("baseline_time_budget_s")
            base_routes, base_unassigned, base_diag = build_solver(
                benchmark, platform="cpu", execution_mode="classical", config={} if limit is None else {"time_budget_s": limit}
            )(problem, oracle=oracle)
            baseline = finalise_solution(
                problem,
                base_routes,
                base_unassigned,
                method=benchmark,
                platform="cpu",
                execution_mode="classical",
                diagnostics=base_diag,
            )
            comparison = compare_to_baseline(solution, baseline)
        except Exception as exc:  # noqa: BLE001
            logger.exception("[fleet] the benchmark failed")
            check_warnings.append(f"The benchmark could not be computed: {exc}")
    if with_controls and diagnostics.get("batches"):
        try:
            controls = _controls(problem, oracle, solution, baseline, solver, solve_seconds, int((config or {}).get("seed", 42)))
        except Exception as exc:  # noqa: BLE001
            logger.exception("[fleet] the control failed")
            check_warnings.append(f"The control with random words could not be computed: {exc}")
    effort = _effort(solution, baseline, solve_seconds)

    result_artifacts = [
        _route_map_artifact(problem, solution),
        _route_load_artifact(solution),
    ]
    if baseline is not None:
        result_artifacts.append(_comparison_artifact(solution, baseline))

    steps.append(
        _step(
            "route_plan",
            "Assemble the dispatch plan and service KPIs",
            "post",
            details=solution.metrics,
            artifacts=result_artifacts,
            warnings=(
                [f"{len(solution.unassigned_stop_ids)} stops could not be served"]
                if solution.unassigned_stop_ids
                else []
            ),
        )
    )

    chart = run_checks.artifact_of(controls) if controls else None
    steps.append(
        _step(
            "checks",
            "Compare with the benchmark and with random words" if controls else "What the run has counted",
            "post",
            details={
                **({"benchmark": comparison["baseline_label"], "cost_against_benchmark_pct": comparison["objective_delta_pct"]} if comparison else {}),
                **({"reading": controls["reading"]} if controls else {}),
                **run_checks.lines_of(effort),
            },
            artifacts=[chart] if chart else [],
            warnings=check_warnings,
        )
    )

    return {
        "vertical": "fleet_routing",
        "scenario": problem.name,
        "method": key,
        "platform": resolved_platform,
        "execution_mode": resolved_mode,
        "solution": solution.to_dict(),
        "baseline": baseline.to_dict() if baseline else None,
        "comparison": comparison,
        "controls": controls,
        "effort": effort,
        "metrics": solution.metrics,
        "objective": solution.objective,
        "problem": problem.to_dict(),
        "execution_steps": steps,
        "execution_info": {
            "backend_name": ",".join(diagnostics.get("backends", []))
            or "cpu",
            "qubits_used": diagnostics.get("qubo_max_binaries", 0),
            "qubo_batches": diagnostics.get("qubo_batches", 0),
            "duration_seconds": round(time.monotonic() - started, 3),
        },
    }


def solve_scenario(
    *,
    scenario: str,
    method: str = DEFAULT_METHOD,
    platform: Optional[str] = None,
    execution_mode: Optional[str] = None,
    seed: int = 42,
    overrides: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    with_baseline: bool = True,
    with_controls: bool = False,
    benchmark: str = BENCHMARK_METHOD,
) -> Dict[str, Any]:
    """Convenience wrapper: build a preset scenario and solve it."""
    from core.optimizers.fleet.scenario import build_scenario  # noqa: PLC0415

    problem = build_scenario(scenario, seed=seed, **(overrides or {}))
    return solve_fleet_problem(
        problem,
        method=method,
        platform=platform,
        execution_mode=execution_mode,
        config=config,
        with_baseline=with_baseline,
        with_controls=with_controls,
        benchmark=benchmark,
    )
