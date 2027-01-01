"""Disruption simulation and replanning for the fleet vertical.

Covers the six disruption classes a dispatcher actually faces mid-shift:

============================  =========================================
``traffic_incident``          Congestion on a corridor: travel times
                              inflate for the rest of the shift.
``dock_closure``              A distribution centre stops accepting or
                              releasing loads.
``driver_no_show``            A booked driver never signs on.
``driver_out_of_hours``       A driver hits the legal duty limit early.
``vehicle_down``              Breakdown; the truck is out for the day.
``load_rejection``            A consignee refuses the delivery.
============================  =========================================

:class:`Day` follows the plan while it is carried out. Deliveries that have
begun stay as they were, trucks that are out go on from where they are with
their own goods, and the chosen method plans the stops that lost their truck
for trucks that still stand at a depot. Figures before and after an event
cover the whole day, so the two can be compared.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from core.optimizers.fleet.classical_solver import sequence_stops
from core.optimizers.fleet.evaluate import build_metrics, build_oracle, evaluate_route, finalise_solution, solution_objective
from core.optimizers.fleet.geo import travel_minutes
from core.optimizers.fleet.models import (
    DisruptionEvent,
    FleetProblem,
    FleetSolution,
    Route,
    RouteVisit,
    Vehicle,
)

logger = logging.getLogger(__name__)

DISRUPTION_KINDS: Dict[str, Dict[str, Any]] = {
    "traffic_incident": {
        "label": "Traffic incident",
        "target": "none",
        "description": "Corridor congestion inflates travel times fleet-wide.",
        "default_magnitude": 1.45,
    },
    "dock_closure": {
        "label": "Dock closure",
        "target": "depot",
        "description": "A distribution centre releases no more loads. Trucks that are out finish their trips.",
        "default_magnitude": 1.0,
    },
    "driver_no_show": {
        "label": "Driver no-show",
        "target": "vehicle",
        "description": "A driver is missing; the truck is not available from now on.",
        "default_magnitude": 1.0,
    },
    "driver_out_of_hours": {
        "label": "Driver out of hours",
        "target": "vehicle",
        "description": "Duty-time limit reached; the route must end early.",
        "default_magnitude": 0.5,
    },
    "vehicle_down": {
        "label": "Vehicle down",
        "target": "vehicle",
        "description": "Mechanical failure removes the truck for the rest of the day.",
        "default_magnitude": 1.0,
    },
    "load_rejection": {
        "label": "Load rejection",
        "target": "stop",
        "description": "The consignee refuses the delivery; the drop is cancelled.",
        "default_magnitude": 1.0,
    },
}


def list_disruption_kinds() -> List[Dict[str, Any]]:
    """Catalogue for the UI's disruption toolbar."""
    return [{"kind": key, **spec} for key, spec in DISRUPTION_KINDS.items()]


def apply_disruption(
    problem: FleetProblem, event: DisruptionEvent
) -> Dict[str, Any]:
    """Mutate ``problem`` in place to reflect ``event``.

    Returns a short human-readable impact summary for the timeline feed.
    """
    kind = event.kind
    if kind not in DISRUPTION_KINDS:
        raise ValueError(
            f"unknown disruption '{kind}'; expected one of {sorted(DISRUPTION_KINDS)}"
        )

    impact: Dict[str, Any] = {"kind": kind, "at_min": event.at_min}

    if kind == "traffic_incident":
        factor = max(1.0, float(event.magnitude or 1.45))
        problem.traffic_factor = round(problem.traffic_factor * factor, 4)
        impact["traffic_factor"] = problem.traffic_factor
        impact["summary"] = (
            f"Travel times up {int((factor - 1) * 100)}% for the rest of the shift"
        )

    elif kind == "dock_closure":
        depot = problem.depot(event.target_id) if event.target_id else problem.depots[0]
        depot.open = False
        impact["depot_id"] = depot.id
        impact["summary"] = f"{depot.name} releases no more loads; its trucks that are out finish their trips"

    elif kind in {"driver_no_show", "vehicle_down"}:
        vehicle = (
            problem.vehicle(event.target_id)
            if event.target_id
            else problem.usable_vehicles[0]
        )
        vehicle.available = False
        impact["vehicle_id"] = vehicle.id
        impact["summary"] = (
            f"{vehicle.name} unavailable"
            + (" (breakdown)" if kind == "vehicle_down" else " (no-show)")
        )

    elif kind == "driver_out_of_hours":
        vehicle = (
            problem.vehicle(event.target_id)
            if event.target_id
            else problem.usable_vehicles[0]
        )
        remaining = max(
            30.0,
            float(vehicle.shift_minutes) * max(0.05, min(float(event.magnitude), 0.95)),
        )
        vehicle.max_route_minutes = remaining
        impact["vehicle_id"] = vehicle.id
        impact["max_route_minutes"] = round(remaining, 1)
        impact["summary"] = (
            f"{vehicle.name} limited to {int(remaining)} min of remaining duty time"
        )

    elif kind == "load_rejection":
        stop = (
            problem.stop(event.target_id)
            if event.target_id
            else problem.active_stops[0]
        )
        stop.active = False
        impact["stop_id"] = stop.id
        impact["summary"] = f"{stop.name} refused the load; drop cancelled"

    problem.reindex()
    return impact


@dataclass
class _Truck:
    """One truck on the day: what it has done, where it is, and the trip it still has."""

    vehicle_id: str
    depot_id: str
    start_min: float
    here: Tuple[float, float]
    here_min: float
    trip: Optional[Route]
    done: List[RouteVisit] = field(default_factory=list)
    driven_km: float = 0.0
    must_end_by: Optional[float] = None
    stopped_at: Optional[Dict[str, float]] = None
    end_min: float = 0.0

    @property
    def todo(self) -> List[str]:
        return self.trip.stop_ids if self.trip else []


class Day:
    """A plan while it is carried out.

    A truck that has left its depot carries the goods of its own stops. After
    an event it goes on from where it is, and drops only the stops it can no
    longer reach in time. Stops without a truck are planned anew by the chosen
    method, for trucks that still stand at a depot; the depot loads their goods
    again. Each truck makes one trip a day, as in the plan itself.
    """

    def __init__(self, problem: FleetProblem, solution: FleetSolution) -> None:
        self.problem = problem
        self.oracle = build_oracle(problem)
        self.unassigned = list(solution.unassigned_stop_ids)
        self.solution = solution
        self.minute = 0.0
        self.trucks: Dict[str, _Truck] = {}
        for route in solution.routes:
            self._send_out(route)

    def _send_out(self, route: Route) -> None:
        depot = self.problem.depot(route.depot_id)
        self.trucks[route.vehicle_id] = _Truck(
            route.vehicle_id, route.depot_id, route.start_min, (depot.lat, depot.lon), route.start_min, route, end_min=route.end_min
        )

    # ── the clock ──────────────────────────────────────────────────────
    def _advance(self, minute: float) -> List[_Truck]:
        """Drive every trip up to ``minute``; returns the trucks that have left their depot."""
        out = []
        for truck in self.trucks.values():
            if minute > truck.start_min:
                out.append(truck)
                self._drive(truck, minute)
        self.minute = max(self.minute, minute)
        return out

    def _drive(self, truck: _Truck, minute: float) -> None:
        trip = truck.trip
        if trip is None or minute <= truck.here_min:
            return
        since, here, driven = truck.here_min, truck.here, 0.0
        left = list(trip.visits)
        while left and left[0].arrival_min <= minute:  # a delivery that has begun is finished
            visit = left.pop(0)
            truck.done.append(visit)
            since, here, driven = visit.departure_min, self.oracle.coords(visit.stop_id), driven + visit.leg_km
        if not left:  # on the way home
            truck.driven_km += trip.distance_km
            truck.trip = None
            return
        reach = left[0].arrival_min - left[0].wait_min
        share = 1.0 if reach <= since else min(1.0, max(0.0, (minute - since) / (reach - since)))
        goal = self.oracle.coords(left[0].stop_id)
        part = share * left[0].leg_km
        truck.here = (here[0] + share * (goal[0] - here[0]), here[1] + share * (goal[1] - here[1]))
        truck.here_min = max(minute, since)
        truck.driven_km += driven + part
        truck.trip = replace(
            trip,
            visits=[replace(left[0], leg_km=left[0].leg_km - part), *left[1:]],
            distance_km=trip.distance_km - driven - part,
            start_min=truck.here_min,
        )

    # ── views ──────────────────────────────────────────────────────────
    def day_routes(self) -> List[Route]:
        """The whole trip of every truck of the day, finished deliveries included."""
        out = []
        for truck in self.trucks.values():
            vehicle, visits = self.problem.vehicle(truck.vehicle_id), list(truck.done)
            if truck.trip and truck.trip.visits:
                first, *rest = truck.trip.visits
                before = truck.driven_km - sum(v.leg_km for v in truck.done)  # driven since the last delivery
                visits += [replace(first, leg_km=first.leg_km + before), *rest]
            km = truck.driven_km + (truck.trip.distance_km if truck.trip else 0.0)
            out.append(Route(
                vehicle_id=truck.vehicle_id, depot_id=truck.depot_id, visits=visits, distance_km=km,
                duration_min=truck.end_min - truck.start_min, load=sum(self.problem.stop(v.stop_id).demand for v in visits),
                cost=km * vehicle.cost_per_km + vehicle.fixed_cost, start_min=truck.start_min, end_min=truck.end_min,
                stopped_at=truck.stopped_at,
            ))
        return out

    def view(self, *, method: str, platform: str, execution_mode: str, diagnostics: Optional[Dict[str, Any]] = None,
             reasons: Optional[Dict[str, str]] = None) -> FleetSolution:
        """The trips still to come, with the figures of the whole day."""
        whole = self.day_routes()
        metrics = build_metrics(self.problem, whole, self.unassigned)
        metrics["vehicles_available"] = len({v.id for v in self.problem.usable_vehicles} | set(self.trucks))
        return FleetSolution(
            routes=[t.trip for t in self.trucks.values() if t.todo],
            unassigned_stop_ids=list(self.unassigned),
            unassigned_reasons=dict(reasons or {}),
            method=method, platform=platform, execution_mode=execution_mode,
            objective=solution_objective(whole, self.unassigned), metrics=metrics, diagnostics=dict(diagnostics or {}),
        )

    # ── an event ───────────────────────────────────────────────────────
    def _go_on(self, truck: _Truck) -> List[str]:
        """Replan the rest of a trip from where the truck is; returns the stops it has to give up."""
        vehicle = self.problem.vehicle(truck.vehicle_id)
        point = f"@{truck.vehicle_id}@{self.minute:g}"
        self.oracle.add_point(point, *truck.here)
        end = float(vehicle.shift_end_min if truck.must_end_by is None else min(vehicle.shift_end_min, truck.must_end_by))
        now = replace(vehicle, start_at=point, shift_start_min=truck.here_min, shift_end_min=end, max_route_minutes=None)
        stops, given_up = [s for s in truck.todo if self.problem.stop(s).active], []

        def drive(order: Sequence[str]) -> Route:
            return evaluate_route(self.problem, self.oracle, now, order)

        def excess(route: Route) -> Tuple[float, float]:
            return sum(v.late_min for v in route.visits) + max(0.0, route.end_min - end), route.distance_km

        while stops:
            trip = drive(stops)
            if not trip.feasible:  # another order only where the driver's own order no longer works
                by_deadline = sorted(stops, key=lambda s: (self.problem.stop(s).tw_end, self.problem.stop(s).tw_start))
                others = [drive(o) for o in (by_deadline, sequence_stops(self.problem, self.oracle, now, stops, time_budget_s=1.0))]
                trip = min((t for t in others if t.feasible), key=lambda t: t.distance_km, default=trip)
            if trip.feasible:
                truck.trip, truck.end_min = trip, trip.end_min
                return given_up
            out = min(stops, key=lambda s: excess(drive([x for x in stops if x != s])))
            stops = [s for s in stops if s != out]
            given_up.append(out)
        depot = self.problem.depot(truck.depot_id)
        home = self.oracle.km(point, depot.id)
        truck.driven_km += home
        truck.end_min = truck.here_min + travel_minutes(home, self.problem.average_speed_kmh, self.problem.traffic_factor)
        truck.trip = None
        return given_up

    def replan(self, event: DisruptionEvent, solver: Callable[..., Tuple[List[Route], List[str], Dict[str, Any]]], *,
               method: str, platform: str, execution_mode: str, solver_kwargs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Apply one event to the day and plan what it broke."""
        minute = float(event.at_min)
        if minute < self.minute:
            raise ValueError(f"the events have to be in the order of their times: {event.at_min} comes after {self.minute:g}")
        before = self.solution
        baseline_metrics = dict(before.metrics)
        labels = {"method": method, "platform": platform, "execution_mode": execution_mode}
        out = self._advance(minute)
        gone = {t.vehicle_id for t in out}
        done = {t.vehicle_id: [v.stop_id for v in t.done] for t in self.trucks.values() if t.done}
        delivered = {sid for stops in done.values() for sid in stops}
        event = self._with_target(event, delivered)
        factor = self.problem.traffic_factor
        impact = apply_disruption(self.problem, event)

        # Trucks that are out go on, unless the event stops them.
        homeless: List[str] = [s for s in self.unassigned if self.problem.stop(s).active]
        going_on = 0
        for truck in out:
            if truck.trip is None:
                continue
            vehicle = self.problem.vehicle(truck.vehicle_id)
            if not vehicle.available:
                homeless += [s for s in truck.todo if self.problem.stop(s).active]
                truck.trip, truck.end_min = None, truck.here_min
                truck.stopped_at = {"lat": round(truck.here[0], 6), "lon": round(truck.here[1], 6), "at_min": round(truck.here_min, 2)}
                continue
            if event.kind == "driver_out_of_hours" and event.target_id == truck.vehicle_id:
                limit = minute + float(vehicle.max_route_minutes)
                truck.must_end_by = limit if truck.must_end_by is None else min(limit, truck.must_end_by)
            touched = (
                self.problem.traffic_factor != factor
                or any(not self.problem.stop(s).active for s in truck.todo)
                or (truck.must_end_by is not None and truck.end_min > truck.must_end_by)
            )
            homeless += self._go_on(truck) if touched else []
            going_on += truck.trip is not None

        # The method plans the stops without a truck, for trucks that still stand at a depot.
        for vid in [v for v in self.trucks if v not in gone]:
            homeless += [s for s in self.trucks.pop(vid).todo if self.problem.stop(s).active]
        free = self._free_trucks(minute, gone)
        diagnostics: Dict[str, Any] = {}
        lost, reasons = [], {}
        if homeless and free:
            depots = {v.depot_id for v in free}
            view = replace(self.problem, vehicles=free, depots=[d for d in self.problem.depots if d.id in depots], _index={})
            routes, lost, diagnostics = solver(view, oracle=self.oracle, stop_ids=homeless, vehicles=free, **(solver_kwargs or {}))
            planned = finalise_solution(view, routes, lost, diagnostics=diagnostics, **labels)
            lost, reasons, diagnostics = planned.unassigned_stop_ids, planned.unassigned_reasons, planned.diagnostics
            for route in planned.routes:
                self._send_out(route)
        elif homeless:
            logger.warning("[fleet-replan] no free truck after %s", event.kind)
            lost, reasons = homeless, {s: "no free truck stands at an open depot" for s in homeless}
        diagnostics.update(trucks_going_on=going_on, trucks_free=len(free), stops_planned_anew=len(homeless))
        if not homeless:
            diagnostics["note"] = "no stop needed another truck, so nothing was planned anew"

        self.unassigned = list(lost)
        self.solution = self.view(diagnostics=diagnostics, reasons=reasons, **labels)
        after = self.solution.metrics
        still_open = [s.id for s in self.problem.active_stops if s.id not in delivered]
        return {
            "event": event.to_dict(),
            "impact": impact,
            "at_min": minute,
            "completed_stops": [sid for stops in done.values() for sid in stops],
            "completed_by_vehicle": done,
            "open_stops": len(still_open),
            "vehicles_available": going_on + len(free),
            "solution": {**self.solution.to_dict(), "day_routes": [r.to_dict() for r in self.day_routes()]},
            "baseline_metrics": baseline_metrics,
            "delta": {
                "distance_km": round(after["total_distance_km"] - baseline_metrics.get("total_distance_km", 0.0), 2),
                "cost": round(after["total_cost"] - baseline_metrics.get("total_cost", 0.0), 2),
                "unassigned": after["stops_unassigned"] - baseline_metrics.get("stops_unassigned", 0),
                "routes_used": after["routes_used"] - baseline_metrics.get("routes_used", 0),
                "stops_reassigned": _count_reassigned(before, self.solution, delivered),
            },
            "problem": self.problem.to_dict(),
        }

    def _with_target(self, event: DisruptionEvent, delivered: Set[str]) -> DisruptionEvent:
        """The event with its target named; a delivery that has begun can no longer be refused."""
        if event.kind != "load_rejection":
            return event
        if event.target_id in delivered:
            raise ValueError(f"{self.problem.stop(event.target_id).name} is already delivered at {event.at_min}; choose a stop that is still open")
        still_open = [s.id for s in self.problem.active_stops if s.id not in delivered]
        if not event.target_id and not still_open:
            raise ValueError("every stop is already delivered, so no load can be refused")
        return event if event.target_id else replace(event, target_id=still_open[0])

    def _free_trucks(self, minute: float, gone: Set[str]) -> List[Vehicle]:
        """Trucks that still stand at an open depot, with the clock of the event."""
        free = []
        for vehicle in self.problem.usable_vehicles:
            start = max(vehicle.shift_start_min, int(math.ceil(minute)))
            if vehicle.id not in gone and start < vehicle.shift_end_min:
                free.append(replace(vehicle, shift_start_min=start))
        return free


def replan_after_disruption(
    problem: FleetProblem,
    solution: FleetSolution,
    event: DisruptionEvent,
    solver: Callable[..., Tuple[List[Route], List[str], Dict[str, Any]]],
    *,
    solver_kwargs: Optional[Dict[str, Any]] = None,
    method: Optional[str] = None,
    platform: Optional[str] = None,
    execution_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Apply one ``event`` to the plan ``solution`` and plan what it broke.

    ``solver`` must accept ``(problem, oracle=..., stop_ids=..., vehicles=...)``
    and return ``(routes, unassigned, diagnostics)`` - i.e. the signature
    shared by the classical and quantum fleet solvers. For a timeline of
    events keep one :class:`Day` and call its ``replan`` for each of them.
    """
    return Day(problem, solution).replan(
        event, solver, solver_kwargs=solver_kwargs, method=method or solution.method,
        platform=platform or solution.platform, execution_mode=execution_mode or solution.execution_mode,
    )


def _count_reassigned(
    before: FleetSolution, after: FleetSolution, served: Set[str]
) -> int:
    """Stops that changed truck between the two plans (excluding delivered)."""
    prior = {
        visit.stop_id: route.vehicle_id
        for route in before.routes
        for visit in route.visits
        if visit.stop_id not in served
    }
    return sum(
        prior.get(visit.stop_id, route.vehicle_id) != route.vehicle_id
        for route in after.routes for visit in route.visits
    )
