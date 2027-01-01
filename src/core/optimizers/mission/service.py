"""Mission allocation solve orchestration: catalogue, execution, result (F7).

Every method runs next to the exact benchmark and the greedy baseline."""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from core import run_checks
from core.diagnostics.vendor_links import vendor_link_artifacts_from_runs
from core.hardware_platforms import GATE_PLATFORMS, MAX_JOB_LIMIT_USD
from core.optimizers.mission import charts, sampling
from core.optimizers.mission.devices import annealer_reads, device_blocks, qaoa_reads
from core.optimizers.mission.exact import DEFAULT_TIME_LIMIT_S, exact_reference_with_plan
from core.optimizers.mission.feasibility import check_plan, objective
from core.optimizers.mission.greedy import solve_greedy
from core.optimizers.mission.models import (
    TOL,
    Asset,
    MissionProblem,
    Pair,
    Structure,
    Task,
    _round,
    build_structure,
    distance,
    exclusion_reason,
    pair_cost,
    pair_value,
    pair_weight,
    travel_hours,
)
from core.optimizers.mission.qubo import DEFAULT_PENALTY_FACTOR, NOT_ENCODED, build_qubo, qubo_summary
from core.optimizers.mission.scenario import CUSTOM_SCENARIO_ID, build_custom_scenario, get_scenario

logger = logging.getLogger(__name__)

VERTICAL = "mission-allocation"

#: Entitlement keys the API enforces, advertised on each method.
VERTICAL_ENTITLEMENT = "mission.allocation"
QUANTUM_ENTITLEMENT = "mission.quantum"

DEFAULT_METHOD = "exact"

SAMPLING_DEFAULTS: Dict[str, Any] = {
    "reads": 64,
    "sweeps": 1000,
    "seed": 0,
    "penalty_factor": DEFAULT_PENALTY_FACTOR,
    "reps": 1,
}
#: Inclusive limits of the sampling configuration.
SAMPLING_LIMITS: Dict[str, List[float]] = {
    "reads": [8, 512],
    "sweeps": [100, 20000],
    "seed": [0, 2**32 - 1],
    "penalty_factor": [1.01, 5.0],
    "reps": [1, 4],
}
#: Settings each sampling method reads.
METHOD_SETTINGS: Dict[str, Tuple[str, ...]] = {
    "qubo-annealing": ("reads", "sweeps", "seed", "penalty_factor"),
    "qaoa": ("reads", "reps", "seed", "penalty_factor"),
}
EXACT_TIME_LIMIT_BOUNDS = [0.1, 600.0]

#: Entitlement key required for a run on a device, shared with the other workspaces.
HARDWARE_ENTITLEMENT = "solver.quantum_hardware"

_SCOPE = "Support and logistics allocation only."

MISSION_METHODS: Dict[str, Dict[str, Any]] = {
    "exact": {
        "label": "Exact (MILP)",
        "paradigm": "classical",
        "family": "classical",
        "backend": "milp",
        "platforms": ["cpu"],
        "execution_modes": ["classical"],
        "baseline": False,
        "description": (
            "The mixed-integer model solved with HiGHS. Proves the optimum "
            "when it finishes inside the time limit; otherwise returns the "
            "best plan found, marked as not proven optimal."
        ),
        "entitlement": VERTICAL_ENTITLEMENT,
    },
    "greedy": {
        "label": "Greedy by priority",
        "paradigm": "classical",
        "family": "classical",
        "backend": None,
        "platforms": ["cpu"],
        "execution_modes": ["classical"],
        "baseline": True,
        "description": (
            "Tasks by decreasing priority, each to the cheapest asset that "
            "can still take it. The comparison baseline."
        ),
        "entitlement": VERTICAL_ENTITLEMENT,
    },
    "qubo-annealing": {
        "label": "QUBO + simulated annealing",
        "hardware_label": "QUBO + quantum annealing",
        "paradigm": "dwave-quantum",
        "family": "annealing",
        "backend": "dwave",
        "platforms": ["dwave"],
        "execution_modes": ["simulator", "real"],
        "baseline": False,
        "description": (
            "One binary per allowed pair, sampled with simulated annealing, "
            "or on hardware by a D-Wave quantum annealer. "
            "Every read is repaired and filled classically; a null of random "
            "bitstrings goes through the same stages. The QUBO does not "
            "encode the duty limit; the repair enforces it. The averages are "
            "those of simulated annealing. Measured on 60 "
            "generated scenarios: on average 0.10 percent below the optimum, "
            "the null 0.88 percent, the greedy baseline 4.13 percent. "
            "Measured on 60 others: with the same time for both, the planned "
            "test did not show it ahead of random bitstrings (closer on 16 "
            "scenarios, the null on 24, level on 20), and the exact method "
            "is faster than both."
        ),
        "entitlement": QUANTUM_ENTITLEMENT,
    },
    "qaoa": {
        "label": "QUBO + QAOA (gate-based)",
        "paradigm": "ibm-quantum",
        "family": "gate",
        "backend": "gate",
        "platforms": list(GATE_PLATFORMS),
        "execution_modes": ["simulator", "real"],
        "baseline": False,
        "description": (
            "The same QUBO cut into blocks of up to 16 pairs, one QAOA circuit "
            "per block, all circuits in one job. The angles are trained on a "
            "simulator. Couplings between blocks are left to the repair. This "
            "method puts the problem on a gate device; it is not the better "
            "planner. Computed without noise on 40 small instances, a QAOA "
            "sample ends at the optimum after repair and fill with probability "
            "0.17, a random bitstring with 0.22. Every run shows the null of "
            "random bitstrings next to the reads."
        ),
        "entitlement": QUANTUM_ENTITLEMENT,
    },
}


def list_methods() -> List[Dict[str, Any]]:
    """Method catalogue for the UI picker."""
    return [
        {
            "method": key,
            "label": spec["label"],
            "hardware_label": spec.get("hardware_label", spec["label"]),
            "paradigm": spec["paradigm"],
            "family": spec["family"],
            "backend": spec["backend"],
            "platforms": list(spec["platforms"]),
            "execution_modes": list(spec["execution_modes"]),
            "baseline": spec["baseline"],
            "description": spec["description"],
            "entitlement": spec["entitlement"],
            "default": key == DEFAULT_METHOD,
        }
        for key, spec in MISSION_METHODS.items()
    ]


def resolve_method(method: Optional[str]) -> Tuple[str, Dict[str, Any]]:
    """Validate a method name and return ``(method, spec)``."""
    key = (method or DEFAULT_METHOD).strip().lower()
    if key not in MISSION_METHODS:
        raise ValueError(
            f"unknown mission method '{method}'; "
            f"expected one of {sorted(MISSION_METHODS)}"
        )
    return key, MISSION_METHODS[key]


def resolve_run(
    method: Optional[str], platform: Optional[str] = None, execution_mode: Optional[str] = None
) -> Tuple[str, str]:
    """``(platform, execution_mode)`` a run uses; ValueError for a device the method does not have."""
    key, spec = resolve_method(method)
    asked = (execution_mode or "").strip().lower()
    if asked not in ("", "classical", "simulator", "real"):
        raise ValueError(
            f"execution_mode must be 'classical', 'simulator' or 'real', got '{execution_mode}'"
        )
    if asked != "real":
        # A gate circuit is simulated on this server, whichever device was named.
        return ("cpu" if spec["backend"] == "gate" else spec["platforms"][0]), spec["execution_modes"][0]
    if "real" not in spec["execution_modes"]:
        raise ValueError(f"method '{key}' runs on the CPU; it has no quantum hardware to run on")
    target = (platform or "").strip().lower() or (spec["platforms"][0] if len(spec["platforms"]) == 1 else "")
    if target not in spec["platforms"]:
        raise ValueError(
            f"a hardware run of '{key}' needs a platform, one of {spec['platforms']}, got '{platform}'"
        )
    return target, "real"


def _step(
    name: str,
    description: str,
    stage: str,
    *,
    details: Optional[Dict[str, Any]] = None,
    warnings: Optional[List[str]] = None,
    explanation: Optional[str] = None,
    field_notes: Optional[Dict[str, str]] = None,
    artifacts: Optional[List[Dict[str, Any]]] = None,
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
        "explanation": explanation,
        "field_notes": field_notes or {},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _number(cfg: Dict[str, Any], key: str, default: Any, bounds: List[float], integer: bool) -> Any:
    """Read one numeric setting; ValueError when it is not inside its limits."""
    value = cfg.get(key)
    if value is None:
        value = default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{key} must be a number")
    if integer:
        if float(value) != int(value):
            raise ValueError(f"{key} must be an integer")
        value = int(value)
    else:
        value = float(value)
    if not bounds[0] <= value <= bounds[1]:
        raise ValueError(f"{key} must be between {bounds[0]} and {bounds[1]}, got {value}")
    return value


def _validated(method: str, config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    cfg = dict(config or {})
    out: Dict[str, Any] = {
        "exact_time_limit_s": _number(cfg, "exact_time_limit_s", DEFAULT_TIME_LIMIT_S, EXACT_TIME_LIMIT_BOUNDS, False)
    }
    if method in METHOD_SETTINGS:
        for key in METHOD_SETTINGS[method]:
            out[key] = _number(cfg, key, SAMPLING_DEFAULTS[key], SAMPLING_LIMITS[key], key != "penalty_factor")
        if cfg.get("max_cost_usd") is not None:
            out["max_cost_usd"] = _number(cfg, "max_cost_usd", None, [0.01, MAX_JOB_LIMIT_USD], False)
    return out


def _pct(part: float, whole: float) -> float:
    return round(100.0 * part / whole, 2) if whole > 0 else 0.0


def _times_overlap(t: Task, u: Task) -> bool:
    return t.start_hour < u.end_hour - TOL and u.start_hour < t.end_hour - TOL


def _exclusion_figures(asset: Asset, task: Task, reason: str) -> Dict[str, float]:
    """The figures the failing rule compares."""
    out = travel_hours(asset, asset.base, task.position)
    if reason == "arrives_late":
        return {"late_by_hours": _round(asset.available_from + out - task.start_hour)}
    if reason == "returns_late":
        return {"late_by_hours": _round(task.end_hour + out - asset.available_until)}
    if reason == "task_exceeds_duty_limit":
        return {"hours_needed": _round(task.duration_hours), "duty_limit_hours": _round(asset.duty_limit_hours)}
    return {"cost": _round(pair_cost(asset, task)), "value": _round(pair_value(task))}


def _unassigned(problem: MissionProblem, plan: List[Pair], st: Structure) -> List[Dict[str, Any]]:
    """Per unassigned task, what keeps each asset with the capability from taking it in this plan."""
    t_pos = {t.id: i for i, t in enumerate(problem.tasks)}
    tasks = {t.id: t for t in problem.tasks}
    held: Dict[str, List[str]] = {a.id: [] for a in problem.assets}
    for asset_id, task_id in plan:
        held[asset_id].append(task_id)
    assigned = {task_id for _, task_id in plan}
    rows = []
    for task in problem.tasks:
        if task.id in assigned:
            continue
        capable = []
        for asset in problem.assets:
            excluded = exclusion_reason(asset, task)
            if excluded == "capability":
                continue
            row: Dict[str, Any] = {"asset_id": asset.id, "allowed": excluded is None, "obstacles": []}
            if excluded is not None:
                row["obstacles"].append(excluded)
                row.update(_exclusion_figures(asset, task, excluded))
            else:
                near = st.conflicts[asset.id][task.id]
                clashes = sorted((t for t in held[asset.id] if t in near), key=t_pos.__getitem__)
                used = math.fsum(tasks[t].duration_hours for t in held[asset.id])
                if clashes:
                    row["obstacles"].append("conflict")
                    # A conflict without an overlap in time is one of travel between the two places.
                    row["conflicts_with"] = [
                        {"task_id": t, "why": "overlap" if _times_overlap(task, tasks[t]) else "travel"}
                        for t in clashes
                    ]
                if used + task.duration_hours > asset.duty_limit_hours + TOL:
                    row["obstacles"].append("duty_limit")
                    row["hours_used"] = _round(used)
                    row["hours_needed"] = _round(task.duration_hours)
                    row["duty_limit_hours"] = _round(asset.duty_limit_hours)
            capable.append(row)
        allowed = [row for row in capable if row["allowed"]]
        if not capable:
            reason = "no_capable_asset"
        elif not allowed:
            reason = "no_allowed_asset"
        elif all(row["obstacles"] for row in allowed):
            reason = "blocked_in_plan"
        else:
            reason = "could_be_added"
        rows.append({"task_id": task.id, "reason": reason, "assets": capable})
    return rows


def _solution(problem: MissionProblem, plan: List[Pair], st: Structure) -> Dict[str, Any]:
    """Assignments in asset then start order, unassigned tasks, hours per asset."""
    assets = {a.id: a for a in problem.assets}
    tasks = {t.id: t for t in problem.tasks}
    a_pos = {a.id: i for i, a in enumerate(problem.assets)}
    t_pos = {t.id: i for i, t in enumerate(problem.tasks)}
    ordered = sorted(plan, key=lambda p: (a_pos[p[0]], tasks[p[1]].start_hour, t_pos[p[1]]))
    assignments = [
        {
            "asset_id": asset_id,
            "task_id": task_id,
            "start_hour": _round(tasks[task_id].start_hour),
            "end_hour": _round(tasks[task_id].end_hour),
            "round_trip_km": _round(2.0 * distance(assets[asset_id].base, tasks[task_id].position)),
            "cost": _round(pair_cost(assets[asset_id], tasks[task_id])),
            "value": _round(pair_value(tasks[task_id])),
            "weight": _round(pair_weight(assets[asset_id], tasks[task_id])),
        }
        for asset_id, task_id in ordered
    ]
    assigned = {task_id for _, task_id in plan}
    usage = []
    for asset in problem.assets:
        mine = [task_id for asset_id, task_id in ordered if asset_id == asset.id]
        hours = math.fsum(tasks[t].duration_hours for t in mine)
        usage.append(
            {
                "asset_id": asset.id,
                "task_ids": mine,
                "hours_used": _round(hours),
                "duty_limit_hours": _round(asset.duty_limit_hours),
                "utilisation_pct": _pct(hours, asset.duty_limit_hours),
            }
        )
    return {
        "assignments": assignments,
        "unassigned_task_ids": [t.id for t in problem.tasks if t.id not in assigned],
        "unassigned": _unassigned(problem, plan, st),
        "asset_usage": usage,
    }


def _metrics(problem: MissionProblem, plan: List[Pair], feasible: bool) -> Dict[str, Any]:
    assets = {a.id: a for a in problem.assets}
    tasks = {t.id: t for t in problem.tasks}
    assigned = {task_id for _, task_id in plan}
    priority_total = int(sum(t.priority for t in problem.tasks))
    priority_assigned = int(sum(t.priority for t in problem.tasks if t.id in assigned))
    return {
        "task_count": len(problem.tasks),
        "asset_count": len(problem.assets),
        "assigned_count": len(assigned),
        "coverage_pct": _pct(len(assigned), len(problem.tasks)),
        "priority_total": priority_total,
        "priority_assigned": priority_assigned,
        "weighted_coverage_pct": _pct(priority_assigned, priority_total),
        "total_value": _round(math.fsum(pair_value(tasks[t]) for _, t in plan)),
        "total_cost": _round(math.fsum(pair_cost(assets[a], tasks[t]) for a, t in plan)),
        "objective": _round(objective(problem, plan)),
        "feasible": bool(feasible),
    }


def _gap(reference: float, returned: float) -> Optional[float]:
    """Shortfall of the returned plan against a reference, in percent."""
    if not reference > 0:
        return None
    return round(100.0 * (reference - returned) / reference, 4)


def _device_draw(key: str, cfg: Dict[str, Any], platform: str, execution_mode: str):
    """Where the reads come from; ``None`` for simulated annealing on this server."""
    if key == "qaoa":
        return lambda model: qaoa_reads(
            model, reads=cfg["reads"], reps=cfg["reps"], seed=cfg["seed"], platform=platform,
            execution_mode=execution_mode, max_cost_usd=cfg.get("max_cost_usd"),
        )
    if execution_mode == "real":
        return lambda model: annealer_reads(
            sampling._to_bqm(model), len(model.variables), reads=cfg["reads"]
        )
    return None


def _sampler_name(key: str, execution_mode: str, source: Dict[str, Any]) -> str:
    kind = "QAOA" if key == "qaoa" else "quantum annealing" if execution_mode == "real" else "simulated annealing"
    return f"{kind} ({source.get('backend_name') if execution_mode == 'real' else 'simulator'})"


def _controls(sampler: Dict[str, Any], returned: float, exact: Dict[str, Any]) -> Dict[str, Any]:
    """The plan next to plans from random words, which take the same steps."""
    null, longer = sampler["null"], sampler["null_same_time"]
    columns = [
        {"key": "run", "label": "This run", "sub": run_checks.plural(sampler["reads"], "read")},
        {"key": "number", "label": "Random words", "sub": f"same number, {run_checks.count(null['draws'])}"},
    ]
    rows = [
        {"label": "As sampled: words that keep every rule", "cells": {
            "run": run_checks.cell(text=f"{100 * sampler['raw']['feasible_share']:.0f}%"), "number": run_checks.cell(text=f"{100 * null['feasible_share']:.0f}%")}},
        {"label": "Best after repair", "cells": {"run": run_checks.cell(sampler["repaired"]["best"]), "number": run_checks.cell(null["repaired"]["best"])}},
        {"label": "Best after repair and fill", "cells": {"run": run_checks.cell(returned), "number": run_checks.cell(null["filled"]["best"])}},
    ]
    if longer:
        timed = run_checks.Timed(longer["best_filled"], longer["draws"], longer["seconds"], [])
        columns.append({"key": "time", "label": "Random words", "sub": run_checks.time_label(
            longer["limit"], longer["limit"] if longer["whole_time"] else float("inf"), timed, "word", "words")})
        nothing = None if longer["draws"] else run_checks.cell(text="-")
        rows[0]["cells"]["time"] = nothing or run_checks.cell(text="")
        rows[1]["cells"]["time"] = nothing or run_checks.cell(longer["best_repaired"])
        rows[2]["cells"]["time"] = nothing or run_checks.cell(longer["best_filled"])
    return run_checks.controls_block(
        measure="Plan value", better="higher", digits=0, columns=columns, rows=rows,
        reference={"label": "Exact optimum" if exact["proven_optimal"] else "Best plan found by the exact solver", "value": exact["objective"]},
        reading=run_checks.reading_of(returned, null["filled"]["best"], longer["best_filled"] if longer else None, what="plan value", better="higher", digits=2),
    )


def _effort(key: str, sampler: Optional[Dict[str, Any]], qubo: Optional[Dict[str, Any]], exact: Dict[str, Any], seconds_used: float) -> Dict[str, Any]:
    """What the run and the exact solver have counted."""
    ended = "the optimum is proven" if exact["proven_optimal"] else f"time limit of {exact['time_limit_s']:g} s"
    if not sampler:
        rule = ended if key == "exact" else "every task has been tried once"
        rows = [run_checks.effort_row("Decisions", run_checks.plural(exact["binaries"], "possible assignment"))] if key == "exact" else []
        rows += [run_checks.effort_row("Time", run_checks.seconds(seconds_used), None if key == "exact" else run_checks.seconds(exact["solve_seconds"])),
                 run_checks.effort_row("Stopped when", rule, None if key == "exact" else ended)]
        return run_checks.effort_block(rows, None if key == "exact" else MISSION_METHODS["exact"]["label"])
    source = sampler["source"] or {}
    rows = [run_checks.effort_row("Decisions", f"1 QUBO of {qubo['variables']} binaries", run_checks.plural(exact["binaries"], "possible assignment"))]
    if sampler["sweeps"] is not None:
        rows.append(run_checks.effort_row("Samples", f"{run_checks.plural(sampler['reads'], 'read')} of {run_checks.count(sampler['sweeps'])} sweeps",
                                          note="A sweep tries to flip every binary once."))
    else:
        if source.get("evaluations"):
            rows.append(run_checks.effort_row("Training", run_checks.plural(source["evaluations"], "evaluation"),
                                              note="Of the exact state of a circuit, computed on this server, for its angles."))
        blocks = f" in each of {run_checks.plural(len(source['blocks']), 'circuit')}" if source.get("blocks") else ""
        rows.append(run_checks.effort_row("Final samples", f"{run_checks.count(sampler['reads'])} shots{blocks}"))
    rows += [
        run_checks.effort_row("Classical steps", f"{run_checks.plural(sampler['reads'], 'plan')} repaired and filled"),
        run_checks.effort_row("Time", run_checks.seconds(seconds_used), run_checks.seconds(exact["solve_seconds"])),
        run_checks.effort_row("Stopped when", "all reads drawn, repaired and filled", ended),
    ]
    return run_checks.effort_block(rows, MISSION_METHODS["exact"]["label"])


def solve_mission_problem(
    problem: MissionProblem,
    method: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    platform: Optional[str] = None,
    execution_mode: Optional[str] = None,
    with_controls: bool = False,
) -> Dict[str, Any]:
    """Run ``method`` on ``problem`` next to the exact benchmark and the greedy baseline.

    A sampler always runs next to as many random words; ``with_controls`` adds
    as many as fit into its time.
    """
    key, spec = resolve_method(method)
    platform, execution_mode = resolve_run(key, platform, execution_mode)
    cfg = _validated(key, config)
    started = time.monotonic()
    steps: List[Dict[str, Any]] = []

    st = build_structure(problem)
    orphans = [t.id for t in problem.tasks if not st.assets_of[t.id]]
    problem_block = problem.to_dict()
    problem_block["allowed_pairs"] = len(st.pairs)
    problem_block["conflict_pairs"] = st.conflict_count
    steps.append(
        _step(
            "problem_setup",
            "Load assets and tasks and derive the allowed pairs",
            "setup",
            details={
                "assets": len(problem.assets),
                "tasks": len(problem.tasks),
                "allowed_pairs": len(st.pairs),
                "conflict_pairs": st.conflict_count,
                "tasks_without_allowed_asset": orphans,
                "horizon_hours": _round(problem.horizon_hours),
            },
            explanation=(
                "An asset may take a task when it has the capability, can reach "
                "the task from its base and be back inside its availability "
                "window, and the task is worth more than it costs. Two tasks "
                "conflict on an asset when it cannot travel from one to the "
                "other in time. " + _SCOPE
            ),
            field_notes={
                "allowed_pairs": "Asset and task combinations that may be chosen; one decision each.",
                "conflict_pairs": "Task pairs that one asset cannot both serve, counted per asset.",
                "tasks_without_allowed_asset": "Tasks no asset can take; they stay unassigned in every plan.",
            },
        )
    )

    exact_plan, exact_block = exact_reference_with_plan(problem, time_limit_s=cfg["exact_time_limit_s"])
    exact_objective = objective(problem, exact_plan)
    steps.append(
        _step(
            "exact_reference",
            "Solve the exact model as the benchmark",
            "solve" if key == "exact" else "post",
            details=dict(exact_block),
            warnings=(
                []
                if exact_block["proven_optimal"]
                else ["The exact solver stopped at its time limit; no gap to the optimum is shown."]
            ),
            explanation=(
                "The same instance as a mixed-integer program: at most one asset "
                "per task, no conflicting tasks on one asset, task hours inside "
                "the duty limit. A second solve without the duty limit shows "
                "whether that limit binds."
            ),
            field_notes={
                "objective": "Sum over the assignments of priority x 1000 minus cost.",
                "status": "optimal, or time_limit when the solver stopped before a proof.",
                "duty_limit_binding": "True when the optimum would be larger without the duty limit.",
                "objective_without_duty_limit": "Optimum of the model without the duty limit; the QUBO minimum.",
            },
        )
    )

    greedy_started = time.monotonic()
    greedy_plan = solve_greedy(problem, st)
    seconds_used = time.monotonic() - greedy_started if key == "greedy" else exact_block["solve_seconds"]
    greedy_objective = objective(problem, greedy_plan)
    steps.append(
        _step(
            "greedy_baseline",
            "Greedy baseline by priority",
            "solve" if key == "greedy" else "post",
            details={"objective": _round(greedy_objective), "assigned_count": len(greedy_plan)},
            explanation=(
                "Tasks in order of decreasing priority, each to the allowed "
                "asset with the largest weight that can still take it."
            ),
            field_notes={"objective": "Objective of the greedy plan, for comparison."},
        )
    )

    qubo_block: Optional[Dict[str, Any]] = None
    sampler_block: Optional[Dict[str, Any]] = None
    if key == "exact":
        plan = exact_plan
    elif key == "greedy":
        plan = greedy_plan
    else:
        model = build_qubo(problem, cfg["penalty_factor"], st)
        qubo_block = qubo_summary(model)
        steps.append(
            _step(
                "qubo_encoding",
                "Encode the allocation as a QUBO",
                "encoding",
                details=dict(qubo_block),
                explanation=(
                    "One binary per allowed pair. The energy is minus the sum of "
                    "the chosen weights plus a penalty for two assets on one task "
                    "and for two conflicting tasks on one asset. The penalty is "
                    "larger than the largest weight, so the minimum has no "
                    "violated pair. Not encoded: " + NOT_ENCODED + "."
                ),
                field_notes={
                    "variables": "Binaries, one per allowed pair.",
                    "interactions": "Penalised pairs of binaries.",
                    "penalty": "penalty_factor x max_weight.",
                    "not_encoded": "Constraint left to the repair after sampling.",
                },
            )
        )
        # A sampler failure propagates; no classical plan stands in for it.
        timing: Dict[str, float] = {}
        plan, sampler_block = sampling.solve_sampling(
            problem,
            reads=cfg["reads"],
            sweeps=cfg.get("sweeps", 0),
            seed=cfg["seed"],
            penalty_factor=cfg["penalty_factor"],
            qubo=model,
            draw=_device_draw(key, cfg, platform, execution_mode),
            equal_time=with_controls,
            timing=timing,
        )
        seconds_used = timing["seconds"]
        source = sampler_block["source"] or {}
        steps.append(
            _step(
                "sampling",
                f"Sample the QUBO with {_sampler_name(key, execution_mode, source)}",
                "solve",
                details={
                    "sampler": _sampler_name(key, execution_mode, source),
                    "reads": sampler_block["reads"],
                    **({"sweeps": sampler_block["sweeps"]} if sampler_block["sweeps"] is not None else {}),
                    "seed": sampler_block["seed"],
                    "raw": dict(sampler_block["raw"]),
                    **{
                        k: source[k]
                        for k in ("blocks", "cut_couplings", "reps", "parameter_training", "device_cost")
                        if source.get(k) is not None
                    },
                },
                explanation=(
                    "Raw reads as the sampler returned them. A raw read counts "
                    "as feasible only when it satisfies every constraint, the "
                    "duty limit included."
                ),
                field_notes={
                    "feasible_share": "Share of the raw reads that satisfy every constraint.",
                    "best_feasible_objective": "Best objective among the feasible raw reads; none when no read is feasible.",
                    "lowest_energy": "Lowest QUBO energy over the reads.",
                    "blocks": "Pairs in each circuit.",
                    "cut_couplings": "Penalised pairs between two circuits; the repair handles them.",
                    "reps": "Layers of each circuit.",
                    "parameter_training": "Where the angles of the circuits were trained.",
                    "device_cost": "Tasks, shots and dollars of the run on the device.",
                },
                artifacts=vendor_link_artifacts_from_runs(source.get("vendor_runs")),
            )
        )
        steps.append(
            _step(
                "repair_and_fill",
                "Repair every read, then fill unassigned tasks",
                "post",
                details={
                    "repaired": dict(sampler_block["repaired"]),
                    "filled": dict(sampler_block["filled"]),
                    "returned": sampler_block["returned"],
                },
                explanation=(
                    "Repair drops assignments until no constraint is violated. "
                    "Fill then adds unassigned tasks greedily where they fit. "
                    "Both are classical; the three stage objectives are kept apart."
                ),
                field_notes={
                    "repaired": "Best and mean objective over the reads after the repair.",
                    "filled": "Best and mean objective over the reads after the fill.",
                },
            )
        )
        steps.append(
            _step(
                "null_reference",
                "Random bitstrings through the same repair and fill",
                "post",
                details=dict(sampler_block["null"]),
                explanation=(
                    "The same number of uniform random bitstrings through the "
                    "same stages. The difference to the sampler's numbers is "
                    "what the sampler added over chance and the classical fill."
                ),
                field_notes={
                    "draws": "Number of random bitstrings; equal to the reads.",
                    "filled": "Best and mean objective of the random bitstrings after repair and fill.",
                },
            )
        )

    plan = [(str(a), str(t)) for a, t in plan]
    verdict = check_plan(problem, plan)
    if not verdict["feasible"]:
        logger.error("[mission] %s returned an infeasible plan: %s", key, verdict["violations"])
        steps[-1]["warnings"].append(f"The returned plan violates the model: {verdict['violations']}")
    returned_objective = objective(problem, plan)

    reference = {
        "exact": exact_block,
        "greedy": {"objective": _round(greedy_objective)},
        "gap_to_exact_pct": _gap(exact_objective, returned_objective) if exact_block["proven_optimal"] else None,
        "gap_to_greedy_pct": _gap(greedy_objective, returned_objective),
    }
    solution = _solution(problem, plan, st)
    metrics = _metrics(problem, plan, verdict["feasible"])

    controls = _controls(sampler_block, returned_objective, exact_block) if sampler_block else None
    effort = _effort(key, sampler_block, qubo_block, exact_block, seconds_used)
    steps.append(
        _step(
            "checks",
            "Compare with random words" if controls else "What the run has counted",
            "post",
            details={**({"reading": controls["reading"]} if controls else {}), **run_checks.lines_of(effort)},
            explanation=(
                "Random bitstrings take the place of the reads and go through the same repair and fill. Where "
                "they end at the same value, the classical steps decide the plan."
                if controls else "How much work the run took, next to the exact solver on the same instance."
            ),
            field_notes=run_checks.notes_of(effort, controls),
        )
    )

    diagrams = [
        charts.allocation_map(problem, plan),
        charts.duty_chart(problem, solution["asset_usage"]),
        charts.priority_chart(problem, plan),
    ]
    # A shortfall needs a proven optimum to be measured against.
    if exact_block["proven_optimal"] and exact_objective > 0:
        bars = [("This run", _gap(exact_objective, returned_objective))]
        if key != "greedy":
            bars.append(("Greedy baseline", _gap(exact_objective, greedy_objective)))
        if sampler_block:
            bars.append(("Random bitstrings, best", _gap(exact_objective, sampler_block["null"]["filled"]["best"])))
        diagrams.append(charts.shortfall_chart(bars))
    if sampler_block:
        diagrams.append(charts.distribution_chart(sampler_block["filled_distribution"]))
    steps.append(
        _step(
            "allocation_plan",
            "Final allocation",
            "post",
            details=dict(metrics),
            artifacts=diagrams,
            explanation=(
                "The returned plan. The map draws one line from an asset's base "
                "to each task it takes; the model charges every task a round "
                "trip from the base. Positions are synthetic. " + _SCOPE
            ),
            field_notes={
                "coverage_pct": "Share of the tasks that are assigned.",
                "weighted_coverage_pct": "Share of the summed priorities that is assigned.",
                "objective": "Sum over the assignments of priority x 1000 minus cost.",
                "feasible": "True when the plan satisfies every constraint of the model.",
            },
        )
    )

    return {
        "vertical": VERTICAL,
        "method": key,
        "method_label": (execution_mode == "real" and spec.get("hardware_label")) or spec["label"],
        "paradigm": spec["paradigm"],
        "platform": platform,
        "execution_mode": execution_mode,
        "problem": problem_block,
        "solution": solution,
        "metrics": metrics,
        "reference": reference,
        "qubo": qubo_block,
        "sampler": sampler_block,
        "controls": controls,
        "effort": effort,
        "execution_steps": steps,
        "duration_seconds": round(time.monotonic() - started, 4),
        "problem_size": len(st.pairs),
    }


def device_circuits(scenario_id: str, platform: Optional[str], custom: Optional[Dict[str, Any]] = None) -> List[int]:
    """Pairs in every circuit a gate run of this scenario measures; nothing is sampled."""
    problem = _scenario(scenario_id, custom)
    return [len(group) for group in device_blocks(build_qubo(problem), "real", platform)]


def _scenario(scenario_id: Optional[str], custom: Optional[Dict[str, Any]]) -> MissionProblem:
    if (scenario_id or "").strip().lower() == CUSTOM_SCENARIO_ID:
        settings = dict(custom or {})
        unknown = sorted(set(settings) - {"asset_count", "task_count", "seed"})
        if unknown:
            raise ValueError(f"unknown custom scenario setting(s): {unknown}")
        return build_custom_scenario(**settings)
    return get_scenario(scenario_id)


def solve_scenario(
    scenario_id: Optional[str] = None,
    method: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    custom: Optional[Dict[str, Any]] = None,
    platform: Optional[str] = None,
    execution_mode: Optional[str] = None,
    with_controls: bool = False,
) -> Dict[str, Any]:
    """Build a preset or a custom scenario and solve it."""
    return solve_mission_problem(
        _scenario(scenario_id, custom), method=method, config=config, platform=platform, execution_mode=execution_mode, with_controls=with_controls
    )
