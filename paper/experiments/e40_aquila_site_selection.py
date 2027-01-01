"""E40 - spaced site selection on a neutral-atom device: the two mappings of E11 on QuEra Aquila (planned experiment P4).

Analysis plan fixed before any task of this script was sent.
State when this text was last changed: the plan as first committed. No task exists.

Question
    E11 compared two mappings of the spacing rule onto the atoms, on a local simulator of the ideal
    device: the platform's, which places the rule at the static radius of the final detuning, and a
    control at the dynamic radius of the drive, with its sweep ratio tuned on other instances. On 24
    held-out instances of 8 sites the two did not differ in the share of raw shots that are maximum
    independent sets, and the static mapping returned more independent sets. A simulator cannot say
    two things. How far are the raw shots of the device from what the simulator gives for the same
    programs? And does what E11 found about the two mappings hold when the atoms are real?

Device
    QuEra Aquila through Amazon Braket: analog, up to 256 atoms in 75 by 76 um, programs of the kind
    analog Hamiltonian simulation. Planned experiment P4 of the paper. The limit of 200 dollars a
    device stays. The figures of the device that this plan uses were read from the service on
    30 December 2026 and are stored (results/e40_aquila_capabilities.json). They are read again when
    the job is planned. If a rule of the lattice, a limit of the drive, the range of shots or the
    price differs, nothing is sent and the plan is amended first.

What the device path showed before this plan was written
    The device holds its atoms in rows: two rows are at least 4 um apart, and so are any two atoms.
    The layouts of E11 are scaled from the plane of the sites and have no rows. None of the 48 layouts
    of the 24 held-out instances is within the limits of the device as it is: 48 break the row rule.
    The programs of E11 can therefore not be sent. The platform gained three pieces
    (core/optimizers/network/rydberg_mis.py): a layout in rows (fit_to_rows), the program rounded to
    the resolutions of the device (device_program) and a check against the limits that the service
    lists (device_violations). This experiment sends the instances of E11 in layouts that the device
    can hold, and the simulator runs those layouts again: device and simulator are compared on the
    same programs.

What is run
  - Instances: the 24 held-out instances of E11 (its test set, seed 7002), 8 sites each.
  - Layout for the device. The layout of a mapping is turned in steps of half a degree, and for each
    angle every atom moves along one axis to a row, the rows 4 um apart or more and the largest move
    as small as it can be; positions are rounded to 0.1 um. An angle counts only if every pair of
    atoms is 4 um apart or more and the pairs closer than the radius of the mapping are exactly the
    conflicts of the instance. Of those angles the one with the widest gap around the radius is
    taken. All 48 layouts have such an angle; the largest move of an atom is 1.5 um, the median over
    the layouts 1.1 um. Drive and sweep are those of the mapping: 4 us, the Rabi frequency ramped up
    and down over 0.4 us each, the detuning swept from negative to positive.
  - Mappings: the static-radius mapping of the platform, which has no free parameter, and the
    dynamic-radius mapping with a tuned sweep ratio. The control is tuned for the layouts it runs
    in, by the rule of E11: on the 24 tuning instances of E11 (seed 7001), in layouts in rows, the
    local simulator runs the eight ratios of E11, and the ratio with the highest mean raw optimal
    share is taken, the lowest of equals. That ratio is 2 (mean share 0.81; 0.76 at 1.5, the ratio
    E11 had tuned on its own layouts). No instance of the test set is used. The ratio is tuned on
    the simulator: the limit leaves no room to tune it on the device.
  - A second control, outside the tests: the dynamic-radius mapping at the ratio 1.5 of E11, in the
    same layouts. A first draft of this plan had used that ratio and had run the simulator on the
    test set with it, before the control was tuned again for the layouts in rows. On the test set
    the simulator gives the control a mean raw optimal share of 0.87 at the ratio 1.5 and 0.81 at the
    ratio 2. Which ratio is the control of the tests follows from the tuning rule and not from these
    figures. So that a reader can judge the choice, both are sent.
  - Rounded and checked. Every program is rounded to the resolutions of the device and checked
    against the limits that the service lists (sites, spacings, rows, area, ranges, grids, slew
    rates, times) before anything is sent. The programs are fixed by this plan:
    results/e40_aquila_site_selection_plan.json holds a digest of each, and a program built at
    submission that differs is not sent.
  - Simulator reference. The local simulator runs each of the 72 programs with 2,000 shots and a
    seed fixed here, before any task, so that its own sampling error is small against the device's.
    Its shots are stored in the plan file. The figures of E11, on its own layouts and with its 200
    shots, are listed next to them.
  - Three calibration tasks of 100 shots, sent first. None holds a program or an instance of the
    test. fill_a and fill_b use the layout of the first tuning instance of E11: one loads the sites
    0, 1, 3 and 6 and leaves the others empty, the other loads the complement, both with the drive
    switched off for 4 us. Each site is so loaded once and left empty once. They give, for each site,
    how often it is loaded and how often an atom that was there is still seen after 4 us without a
    drive, and they show whether the result lists the sites in the order of the program. pi_pulse
    loads 8 atoms 20 um apart and applies a resonant pulse of area pi (0.4 us). It gives the share of
    atoms that are then read as excited: preparation and detection of the excited state together.
  - Check before the main tasks. The main tasks are sent only after the three calibration tasks have
    completed and, in fill_a and fill_b, every loaded site showed an atom before the drive in more
    than half of the shots and every empty site in fewer than half. No outcome of the experiment is
    in these tasks. If the check fails, the job is closed and reported as it is.
  - Main tasks: the 72 programs with 200 shots each, as in E11. They are sent instance by instance,
    the three programs of an instance one after the other. The place of a mapping in that order
    moves by one from instance to instance, so that each is first, second and third on 8 instances.
  - Repeats: the 12 programs of the first four instances are sent a second time after the 72, in the
    same order. This fixes the number of repeated tasks, which the paper had left open. They show
    how much a share moves between two tasks of one program; they enter no test.
  - 87 tasks and 17,100 shots, USD 197.10 at the listed prices. A task that fails is not sent again.

Which shots count
    A shot counts if the device reports it as successful and its picture before the drive shows an
    atom at each of the 8 sites. The other shots are counted and reported for each program and enter
    no share. This fixes how shots with a failed preparation are counted, the second point the paper
    had left open. The simulator has no such shots. A site whose atom is missing after the drive is
    read as excited, as on the simulator. No shot is corrected and nothing is repaired: the shares
    are of raw shots.

Measures, for each program
    raw optimal share        counted shots whose excited sites are a maximum independent set
    raw independent share    counted shots whose excited sites violate no spacing rule

Tests, fixed here. Each is a two-sided Wilcoxon signed-rank test over the 24 instances, alpha 0.01.
    T1a  device against simulator, raw optimal share, static mapping
    T1b  device against simulator, raw optimal share, tuned mapping
    T2   static against tuned mapping on the device, raw optimal share
    T3   static against tuned mapping on the device, raw independent share
    Four tests. The tuned mapping of the tests is the control at the ratio 2; the second control
    enters no test. No joint statement is made, and the chance of at least one false rejection is at
    most 0.04. An instance with a program without a counted shot is left out of the tests it would
    enter, and that is reported. A test that does not reject does not show equality; every
    difference is reported with its interval.

What step zero says about the tests (--plan, before any task)
    On these layouts the simulator gives a mean raw optimal share of 0.89 for the static and 0.81 for
    the tuned mapping (two-sided Wilcoxon p = 0.65) and a mean raw independent share of 0.995 against
    0.854 (p = 0.00011). This is what E11 found on its own layouts: no difference in optimal shots,
    more valid shots with the static mapping. With each atom misread at the rates the service lists
    (a ground atom read as excited in 0.05 of the cases, an excited atom read as ground in 0.1), the
    same shots give mean raw optimal shares of 0.46 and 0.43 and mean raw independent shares of 0.86
    and 0.77. If the device were the simulator with these readout errors and nothing else, T1a would
    reject in 1.00 of the cases, T1b in 1.00, T2 in 0.01 and T3 in 0.61.
    A rejection of T1a and T1b is therefore expected from the listed readout errors alone. What the
    job adds there is the size of the gap, and whether the readout that the calibration tasks
    measure accounts for it; that comparison is descriptive. T3 has a chance of about six in ten to
    find the gain in valid shots that the simulator shows: if it does not reject, the gain is not
    shown to be gone. The simulator holds no decoherence, no loss of atoms, no error of the
    positions and no error of the drive; the device has all of them.

Reported descriptively only, whatever the outcome
  - for each program its shots, counted shots and the two shares on the device and on the simulator;
    T1 for the raw independent share; T2 and T3 on the simulator for the same layouts; the figures of
    E11;
  - the second control: its shares on the device and on the simulator, and its differences to the
    two mappings of the tests;
  - controls that need no device: for each instance the exact share of uniformly random subsets of
    the sites that are independent and that are optimal, and whether the greedy heuristic of the
    platform finds an optimum; the device's shares against the random subsets;
  - what readout errors alone would do: before any task, the simulator's shots with each atom misread
    at the rates the service lists; after the job, the same with the rates that the calibration tasks
    measured, and the device's shares against them;
  - the calibration figures for each site, the layouts with their angle, largest move and gap, the
    tuning curve of the control, the times of the tasks, and the repeats next to their first tasks.

No run is excluded. Every job is listed in results/e40_submission.json and in every result. Raw
shots are archived before any analysis, and a result is never replaced. The experiment is one job; a
further job on the device needs an amendment.

Usage
    python e40_aquila_site_selection.py --read-device   # a free call: store the figures of the device
    python e40_aquila_site_selection.py --plan          # offline: tuning of the control, layouts, programs,
                                                        # simulator reference, cost, step zero
    python e40_aquila_site_selection.py --dry-run [--quick] [--noise P]
                                                        # the whole pipeline against a local stand-in with
                                                        # made-up loading and readout errors; P: share of
                                                        # shots whose picture after the drive is random;
                                                        # --quick: four instances and one repeated
    python e40_aquila_site_selection.py --submit        # first call: plans the job, sends the calibration
                                                        # tasks; second call: checks them, sends the rest
    python e40_aquila_site_selection.py --status | --collect | --close | --analyse
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import tempfile
import time
import warnings
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import braket_jobs as bj
import e11_rydberg_tuned_control as e11
import hardware_jobs as hj
import numpy as np
from common import RESULTS, mean_ci, point_seed, provenance
from e3_rydberg import omega_mapping_embedding, sites_from_km
from scipy.stats import wilcoxon

from core.optimizers.network import rydberg_mis as rm

EXPERIMENT = "e40"
STEM = "e40_aquila_site_selection"
DEVICE = "quera-aquila"
KIND = "site selection, two mappings"
ALPHA = 0.01
MAPPINGS = ("static", "tuned")                               # the two mappings of the planned tests
ARMS = MAPPINGS + ("e11ratio",)                              # and the control at the ratio that E11 had tuned
PAIRS = (("static", "tuned"), ("static", "e11ratio"), ("tuned", "e11ratio"))
MEASURES = ("raw_optimal", "raw_independent")
TESTS = {"T1a": "device against simulator, raw optimal share, static mapping",
         "T1b": "device against simulator, raw optimal share, tuned mapping",
         "T2": "static against tuned mapping on the device, raw optimal share",
         "T3": "static against tuned mapping on the device, raw independent share"}
INSTANCES, SITES, REPEATED = e11.N_TEST, 8, 4
SHOTS, CAL_SHOTS, SIM_SHOTS = 200, 100, 2000
CAL = ("fill_a", "fill_b", "pi_pulse")
LOADED_IN_A = (0, 1, 3, 6)                                   # sites that fill_a loads; fill_b loads the others
PI_SPACING_M, PI_RAMP_S, PI_HOLD_S = 20e-6, 1e-7, 2e-7       # pi_pulse: atoms far apart, ramps, time at full drive
CAPABILITIES, PLAN, E11_RESULT = "e40_aquila_capabilities.json", f"{STEM}_plan", "e11_rydberg_tuned_control.json"
ROW_RULE = "two rows closer than the device allows"          # as the platform's check words it
CHANCE_DRAWS = 2000                                          # --plan: draws for the chance that a test rejects
DESIGN = __doc__.split("\nUsage\n")[0].strip()


# --------------------------------------------------------------------------- the figures of the device


def stored_capabilities() -> dict:
    path = RESULTS / CAPABILITIES
    if not path.exists():
        raise SystemExit(f"{path.name} does not exist: read the figures of the device first (--read-device)")
    return json.loads(path.read_text())


def rules(properties: dict) -> dict:
    """The figures of the device that the plan depends on."""
    paradigm, service = properties["paradigm"], properties["service"]
    return {"atoms": paradigm["qubitCount"], "area": paradigm["lattice"]["area"],
            "geometry": paradigm["lattice"]["geometry"], "c6": paradigm["rydberg"]["c6Coefficient"],
            "drive": paradigm["rydberg"]["rydbergGlobal"], "shots": service["shotsRange"], "cost": service["deviceCost"]}


def listed_errors(properties: dict) -> dict:
    """What the service lists for the loading of a site and for the readout of an atom."""
    performance = properties["paradigm"]["performance"]
    drive = performance["rydberg"]["rydbergGlobal"]
    return {"site_not_loaded": performance["lattice"]["fillingErrorTypical"],
            "ground_read_as_excited": drive["groundDetectionError"],
            "excited_read_as_ground": drive["rydbergDetectionError"]}


def read_device() -> None:
    """A free call: what the service lists for the device, stored once."""
    access, device = bj.open_device(DEVICE)
    record = {"device": DEVICE, "name": device.name, "provider": device.provider_name, "status": str(device.status),
              "read_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "properties": json.loads(device.properties.json())}
    path = RESULTS / CAPABILITIES
    if path.exists():
        same = rules(json.loads(path.read_text())["properties"]) == rules(record["properties"])
        print(f"{device.name} is {record['status']}; {path.name} exists and is not replaced; the figures the plan "
              f"depends on {'agree with' if same else 'DIFFER from'} what the service lists now")
        return
    path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(f"{device.name} is {record['status']}; wrote {path}")


# --------------------------------------------------------------------------- instances, layouts, programs


def instances() -> list:
    """The held-out instances of E11 with their graphs, their optima and the controls that need no device."""
    out = []
    for index, (points, spacing) in enumerate(e11.make_instances(7002, INSTANCES)):
        graph = rm.conflict_graph(rm.SpacingProblem(sites_from_km(points), spacing))
        optimum = len(rm.exact_mis(graph))
        subsets = [[k for k in range(graph.n) if mask >> k & 1] for mask in range(2 ** graph.n)]
        independent = [s for s in subsets if graph.is_independent(s)]
        out.append({"index": index, "points": [[float(x), float(y)] for x, y in points], "spacing": float(spacing),
                    "graph": graph, "optimum": optimum, "greedy": len(rm.greedy_mis(graph)),
                    "uniform": {"raw_independent": len(independent) / len(subsets),
                                "raw_optimal": sum(len(s) == optimum for s in independent) / len(subsets)}})
    return out


def layout_of(graph, spacing: float, arm: str, ratios: dict):
    """The layout and the drive of a mapping as E11 built them, before the fit to rows."""
    if arm == "static":
        return rm.embed(graph, spacing, max_atoms=rm.MAX_LOCAL_ATOMS)
    base = omega_mapping_embedding(graph, spacing)
    return dataclasses.replace(base, delta_max=min(rm.DELTA_MAX, ratios[arm] * base.omega_max))


def for_device(label: str, program, properties: dict):
    """The program rounded for the device by the platform; stops if it breaks a listed limit."""
    rounded = rm.device_program(program, properties)
    broken = rm.device_violations(rounded, properties)
    if broken:
        raise SystemExit(f"the program {label} breaks a limit of the device ({'; '.join(broken)}): nothing is sent")
    return rounded


def _series(points: list):
    from braket.timings.time_series import TimeSeries

    series = TimeSeries()
    for moment, value in points:
        series.put(round(moment, 9), value)
    return series


def _program(sites: list, loaded: set, amplitude: list, seconds: float):
    """Atoms at the loaded sites and a drive with the given Rabi frequency, on resonance and without a phase."""
    from braket.ahs.analog_hamiltonian_simulation import AnalogHamiltonianSimulation
    from braket.ahs.atom_arrangement import AtomArrangement, SiteType
    from braket.ahs.driving_field import DrivingField

    register = AtomArrangement()
    for k, (x, y) in enumerate(sites):
        register.add([x, y], SiteType.FILLED if k in loaded else SiteType.VACANT)
    flat = [(0.0, 0.0), (seconds, 0.0)]
    return AnalogHamiltonianSimulation(register=register, hamiltonian=DrivingField(
        amplitude=_series(amplitude), phase=_series(flat), detuning=_series(flat)))


def calibration_programs(pilot) -> dict:
    """The three calibration programs: none holds an instance or a mapping of the test."""
    off = [(0.0, 0.0), (rm.MAX_DURATION_S, 0.0)]
    rabi = math.pi / (PI_RAMP_S + PI_HOLD_S)                 # a trapezoid of area pi
    apart = [(c * PI_SPACING_M, r * PI_SPACING_M) for r in range(2) for c in range(SITES // 2)]
    pulse = [(0.0, 0.0), (PI_RAMP_S, rabi), (PI_RAMP_S + PI_HOLD_S, rabi), (2 * PI_RAMP_S + PI_HOLD_S, 0.0)]
    return {"fill_a": _program(pilot.positions_m, set(LOADED_IN_A), off, rm.MAX_DURATION_S),
            "fill_b": _program(pilot.positions_m, set(range(SITES)) - set(LOADED_IN_A), off, rm.MAX_DURATION_S),
            "pi_pulse": _program(apart, set(range(SITES)), pulse, 2 * PI_RAMP_S + PI_HOLD_S)}


def source(program) -> str:
    return program.to_ir().json()


def digest(program) -> str:
    return hashlib.sha256(source(program).encode()).hexdigest()


def label_of(index: int, mapping: str) -> str:
    return f"i{index:02d}_{mapping}"


def tuning(properties: dict) -> dict:
    """The sweep ratio of the control, tuned by the rule of E11 on its tuning instances in layouts in rows."""
    cells, left_out = {ratio: [] for ratio in e11.RATIOS}, []
    for index, (points, spacing) in enumerate(e11.make_instances(7001, e11.N_TUNE)):
        graph = rm.conflict_graph(rm.SpacingProblem(sites_from_km(points), spacing))
        optimum = len(rm.exact_mis(graph))
        try:
            layout = rm.fit_to_rows(omega_mapping_embedding(graph, spacing), graph)
        except rm.EmbeddingError:
            left_out.append(index)
            continue
        for number, ratio in enumerate(e11.RATIOS):
            swept = dataclasses.replace(layout, delta_max=min(rm.DELTA_MAX, ratio * layout.omega_max))
            program = for_device(f"tune{index} at the ratio {ratio}", rm.build_program(swept), properties)
            decoded = rm.decode(graph, rm.run_local(program, shots=SIM_SHOTS, steps=80,
                                                    seed=point_seed(40, 4, index, number)), optimum)
            cells[ratio].append([decoded["raw_optimal_fraction"], decoded["raw_independent_fraction"]])
    curve = [{"ratio": ratio, "raw_optimal": mean_ci([a for a, _ in rows]), "raw_independent": mean_ci([b for _, b in rows])}
             for ratio, rows in cells.items()]
    return {"rule": "the ratio with the highest mean raw optimal share over the tuning instances, the lowest of equals",
            "instances": e11.N_TUNE - len(left_out), "without_a_layout_in_rows": left_out, "shots": SIM_SHOTS,
            "best_ratio": max(curve, key=lambda row: row["raw_optimal"]["mean"])["ratio"],
            "ratio_of_e11": json.loads((RESULTS / E11_RESULT).read_text())["best_ratio_on_tune"],
            "curve": curve, "cells": {str(ratio): rows for ratio, rows in cells.items()}}


def ratios_of(tuned: dict) -> dict:
    """The sweep ratio of each control: the one tuned for the layouts in rows and the one E11 had tuned."""
    assert tuned["best_ratio"] != tuned["ratio_of_e11"], "the plan sends two controls with different ratios"
    return {"tuned": tuned["best_ratio"], "e11ratio": tuned["ratio_of_e11"]}


def build(properties: dict, ratios: dict) -> dict:
    """Layouts and rounded programs of the whole job from the figures of the device. Nothing is sent."""
    assert properties["paradigm"]["rydberg"]["c6Coefficient"] == rm.C6, "the mappings assume this interaction strength"
    listed, layouts, programs = instances(), {}, {}
    as_they_are = {"within_the_limits": 0, "break_the_row_rule": 0}
    for instance in listed:
        for arm in ARMS:
            plain = layout_of(instance["graph"], instance["spacing"], arm, ratios)
            if arm in MAPPINGS:                              # the two controls share one layout
                broken = rm.device_violations(rm.device_program(rm.build_program(plain), properties), properties)
                as_they_are["within_the_limits"] += not broken
                as_they_are["break_the_row_rule"] += ROW_RULE in broken
            label = label_of(instance["index"], arm)
            layouts[label] = rm.fit_to_rows(plain, instance["graph"])
            programs[label] = for_device(label, rm.build_program(layouts[label]), properties)
    (points, spacing), = e11.make_instances(7001, 1)
    graph = rm.conflict_graph(rm.SpacingProblem(sites_from_km(points), spacing))
    pilot = rm.fit_to_rows(layout_of(graph, spacing, "static", ratios), graph)
    for label, program in calibration_programs(pilot).items():
        programs[label] = for_device(label, program, properties)
    return {"ratios": ratios, "instances": listed, "layouts": layouts, "programs": programs, "as_they_are": as_they_are,
            "pilot": {"positions_um": [[round(1e6 * v, 1) for v in p] for p in pilot.positions_m]}}


def order(count: int = INSTANCES, repeated: int = REPEATED) -> list:
    """(label of the task, label of its program, shots) in the order of sending."""
    trio = lambda i: [label_of(i, ARMS[(i + k) % len(ARMS)]) for k in range(len(ARMS))]  # noqa: E731
    return ([(label, label, CAL_SHOTS) for label in CAL]
            + [(label, label, SHOTS) for i in range(count) for label in trio(i)]
            + [(f"{label}_repeat", label, SHOTS) for i in range(repeated) for label in trio(i)])


# --------------------------------------------------------------------------- shots, shares, tests


def pictures(measurements) -> dict:
    """The shots of a task as the helper archives them: the picture before and the picture after the drive."""
    out: Counter = Counter()
    for shot in measurements:
        status = str(getattr(shot.status, "value", shot.status)).strip().lower()
        if status != "success" or shot.pre_sequence is None or shot.post_sequence is None:
            out["f"] += 1                                    # a shot the device does not report as successful
        else:
            out["".join(str(int(b)) for b in shot.pre_sequence) + "".join(str(int(b)) for b in shot.post_sequence)] += 1
    return dict(out)


def shots_of(task: dict, sites: int = SITES) -> tuple:
    """(the successful shots of an archived task as (before, after), the number the device reports as failed)."""
    rows, failed = [], 0
    for stored, count in task["counts"].items():
        text = stored[::-1]                                  # the archive writes the strings reversed
        if "f" in text:
            failed += count
        elif len(text) != 2 * sites:
            raise SystemExit(f"task {task['index']} returned pictures of {len(text) // 2} sites, not {sites}")
        else:
            rows += [([int(c) for c in text[:sites]], [int(c) for c in text[sites:]])] * count
    return rows, failed


def shares(graph, optimum: int, rows: list, failed: int = 0) -> dict:
    """The two raw shares of a program over its counted shots; none if no shot counts."""
    counted = [after for before, after in rows if all(before)]
    out = {"shots": len(rows) + failed, "failed": failed, "site_not_loaded": len(rows) - len(counted),
           "counted": len(counted), "raw_optimal": None, "raw_independent": None, "mean_excited": None}
    if counted:
        decoded = rm.decode(graph, rows, optimum)
        out.update(raw_optimal=decoded["raw_optimal_fraction"], raw_independent=decoded["raw_independent_fraction"],
                   mean_excited=decoded["raw_mean_size"])
    return out


def misread(graph, optimum: int, after: dict, as_excited: float, as_ground: float) -> dict:
    """Expected raw shares if each atom of the given pictures is misread at the given rates. Exact."""
    n = graph.n
    sets = [[k for k in range(n) if mask >> k & 1] for mask in range(2 ** n)]
    good = [(mask, len(s) == optimum) for mask, s in enumerate(sets) if graph.is_independent(s)]
    independent = optimal = 0.0
    for text, count in after.items():
        for mask, best in good:
            chance = 1.0
            for k in range(n):
                read_excited = bool(mask >> k & 1)
                if text[k] == "0":                           # excited: missing after the drive
                    chance *= (1 - as_ground) if read_excited else as_ground
                else:
                    chance *= as_excited if read_excited else (1 - as_excited)
            independent += count * chance
            optimal += count * chance * best
    total = sum(after.values())
    return {"raw_optimal": optimal / total, "raw_independent": independent / total}


def paired(first: list, second: list) -> dict:
    """The planned comparison of two lists of shares over the instances; pairs with a missing share are left out."""
    pairs = [(a, b) for a, b in zip(first, second) if a is not None and b is not None]
    a, b = (np.asarray(column, float) for column in zip(*pairs)) if pairs else (np.zeros(0), np.zeros(0))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = float(wilcoxon(a, b).pvalue)
    except ValueError:                                       # no pair, or every difference is zero
        p = None
    return {"pairs": len(pairs), "left_out": len(first) - len(pairs), "first": mean_ci(a), "second": mean_ci(b),
            "difference": mean_ci(a - b), "wilcoxon_p": p, "rejects": bool(p is not None and p <= ALPHA),
            "first_higher": int((a > b).sum()), "ties": int((a == b).sum()), "second_higher": int((a < b).sum())}


def planned_tests(device: dict, simulator: dict) -> dict:
    """T1a, T1b, T2 and T3 from {mapping: {measure: [share of each instance]}}."""
    return {"T1a": paired(device["static"]["raw_optimal"], simulator["static"]["raw_optimal"]),
            "T1b": paired(device["tuned"]["raw_optimal"], simulator["tuned"]["raw_optimal"]),
            "T2": paired(device["static"]["raw_optimal"], device["tuned"]["raw_optimal"]),
            "T3": paired(device["static"]["raw_independent"], device["tuned"]["raw_independent"])}


def columns(rows: dict, count: int) -> dict:
    """{mapping: {measure: [share of each instance]}} from {label of a program: its shares}."""
    return {arm: {measure: [rows[label_of(i, arm)][measure] for i in range(count)] for measure in MEASURES}
            for arm in ARMS}


def between(table: dict, first: str, second: str) -> dict:
    """Two mappings compared on both measures, from the table of columns()."""
    return {measure: paired(table[first][measure], table[second][measure]) for measure in MEASURES}


def chances(expected: dict, simulator: dict, counted: int) -> dict:
    """The chance that each planned test rejects if the device is the simulator with the listed readout errors."""
    rng = np.random.default_rng(point_seed(40, 1))
    hits = Counter()
    for _ in range(CHANCE_DRAWS):
        drawn = {mapping: {measure: (rng.binomial(counted, np.clip(values, 0.0, 1.0)) / counted).tolist()
                           for measure, values in by_measure.items()} for mapping, by_measure in expected.items()}
        hits.update(name for name, test in planned_tests(drawn, simulator).items() if test["rejects"])
    return {name: hits[name] / CHANCE_DRAWS for name in TESTS}


# --------------------------------------------------------------------------- --plan


def plan_rows(built: dict, reference: dict, properties: dict) -> dict:
    """What the plan file holds: the instances, the layouts, the programs' digests and the simulator's shots."""
    e11_cells = {(key, mapping, ratio): {"sweep_ratio": ratio, "raw_optimal": optimal, "raw_independent": independent}
                 for key, mapping, ratio, optimal, independent, _ in json.loads((RESULTS / E11_RESULT).read_text())["cells"]}
    errors = listed_errors(properties)
    ratio_of = {"static": None, **built["ratios"]}
    listed = []
    for instance in built["instances"]:
        graph, by_arm = instance["graph"], {}
        for number, arm in enumerate(ARMS):
            label = label_of(instance["index"], arm)
            layout, after = built["layouts"][label], reference[label]
            rows = [([1] * graph.n, [int(c) for c in text]) for text, count in after.items() for _ in range(count)]
            by_arm[arm] = {
                "label": label, "sha256": digest(built["programs"][label]), "sweep_ratio": ratio_of[arm],
                "positions_um": [[round(1e6 * v, 1) for v in p] for p in layout.positions_m],
                "radius_um": round(1e6 * layout.blockade_radius_m, 4), "turned_deg": layout.rotation_deg,
                "largest_move_um": round(1e6 * layout.largest_move_m, 4), "gap_around_the_radius": round(layout.margin, 4),
                "rabi_rad_s": layout.omega_max, "final_detuning_rad_s": layout.delta_max,
                "simulator": {"seed": point_seed(40, 0, instance["index"], number), "after": after,
                              **shares(graph, instance["optimum"], rows)},
                "simulator_with_the_listed_readout_errors": misread(
                    graph, instance["optimum"], after, errors["ground_read_as_excited"], errors["excited_read_as_ground"]),
                "e11_on_its_own_layout": e11_cells[(f"test{instance['index']}", "cutoff" if arm == "static" else "omega",
                                                    ratio_of[arm])]}
        listed.append({"index": instance["index"], "spacing_km": instance["spacing"], "points_km": instance["points"],
                       "conflicts": [list(edge) for edge in graph.edges], "optimum": instance["optimum"],
                       "greedy": instance["greedy"], "uniform_random_subsets": instance["uniform"], **by_arm})
    return {"instances": listed,
            "calibration": {label: {"sha256": digest(built["programs"][label]), "shots": CAL_SHOTS} for label in CAL},
            "pilot_layout": built["pilot"]}


def step_zero(rows: dict, properties: dict) -> dict:
    """Before any task: the simulator on the layouts for the device, and what the listed readout errors would do."""
    by_label = {entry[arm]["label"]: entry[arm] for entry in rows["instances"] for arm in ARMS}
    table = lambda key: columns({label: row[key] for label, row in by_label.items()}, INSTANCES)  # noqa: E731
    simulator, expected = table("simulator"), table("simulator_with_the_listed_readout_errors")
    errors = listed_errors(properties)
    counted = round(SHOTS * (1 - errors["site_not_loaded"]) ** SITES)
    layouts = [entry[mapping] for entry in rows["instances"] for mapping in MAPPINGS]   # the controls share one
    moves, gaps = [row["largest_move_um"] for row in layouts], [row["gap_around_the_radius"] for row in layouts]
    mean = lambda columns_: {arm: {measure: mean_ci(values) for measure, values in by.items()}  # noqa: E731
                             for arm, by in columns_.items()}
    return {"listed_errors": errors, "counted_shots_expected_of_200": counted,
            "largest_move_um": {"largest": max(moves), "median": float(np.median(moves))},
            "gap_around_the_radius": {"smallest": min(gaps), "median": float(np.median(gaps))},
            "simulator_on_the_layouts_for_the_device": mean(simulator),
            "e11_on_its_own_layouts": mean(table("e11_on_its_own_layout")),
            "simulator_with_the_listed_readout_errors": mean(expected),
            "simulator_between_mappings": {f"{a} against {b}": between(simulator, a, b) for a, b in PAIRS},
            "chance_that_a_test_rejects_with_the_listed_readout_errors": chances(
                {mapping: expected[mapping] for mapping in MAPPINGS}, simulator, counted)}


def cost(listed: list, properties: dict) -> tuple:
    """(dollars of the tasks at the listed price, the fee of a task)."""
    from core import braket_session as bs

    price = float(properties["service"]["deviceCost"]["price"])
    return round(sum(bs.submit_cost(1, shots, price) for _, _, shots in listed), 2), bs.TASK_FEE_USD


def quoted(stored: dict, properties: dict) -> list:
    """The sentences of the plan that state a figure of step zero, written from the plan file."""
    zero, tuned, total, listed = stored["step_zero"], stored["tuning"], INSTANCES * len(MAPPINGS), order()
    at = {row["ratio"]: row["raw_optimal"]["mean"] for row in tuned["curve"]}
    best, old = tuned["best_ratio"], tuned["ratio_of_e11"]
    sim, noisy = zero["simulator_on_the_layouts_for_the_device"], zero["simulator_with_the_listed_readout_errors"]
    both, errors = zero["simulator_between_mappings"]["static against tuned"], zero["listed_errors"]
    chance = zero["chance_that_a_test_rejects_with_the_listed_readout_errors"]
    as_they_are = stored["layouts_as_they_are"]
    return [
        f"None of the {total} layouts of the {INSTANCES} held-out instances is within the limits of the device as it "
        f"is: {as_they_are['break_the_row_rule']} break the row rule." if as_they_are["within_the_limits"] == 0
        else f"{as_they_are['within_the_limits']} of the {total} layouts are within the limits of the device as they are.",
        f"All {total} layouts have such an angle; the largest move of an atom is "
        f"{zero['largest_move_um']['largest']:.1f} um, the median over the layouts {zero['largest_move_um']['median']:.1f} um.",
        f"on the {tuned['instances']} tuning instances of E11 (seed 7001), in layouts in rows,",
        f"That ratio is {best:g} (mean share {at[best]:.2f}; {at[old]:.2f} at {old:g}, the ratio E11 had tuned on its own "
        "layouts).",
        f"A second control, outside the tests: the dynamic-radius mapping at the ratio {old:g} of E11, in the same layouts.",
        f"On the test set the simulator gives the control a mean raw optimal share of "
        f"{sim['e11ratio']['raw_optimal']['mean']:.2f} at the ratio {old:g} and {sim['tuned']['raw_optimal']['mean']:.2f} "
        f"at the ratio {best:g}.",
        f"The tuned mapping of the tests is the control at the ratio {best:g}; the second control enters no test.",
        f"the {INSTANCES * len(ARMS)} programs with {SHOTS} shots each",
        f"the {REPEATED * len(ARMS)} programs of the first four instances are sent a second time" if REPEATED == 4
        else "the number of repeated instances is not the one of the text",
        f"{len(listed)} tasks and {sum(shots for _, _, shots in listed):,} shots, USD {cost(listed, properties)[0]:.2f} at "
        "the listed prices.",
        f"On these layouts the simulator gives a mean raw optimal share of {sim['static']['raw_optimal']['mean']:.2f} for "
        f"the static and {sim['tuned']['raw_optimal']['mean']:.2f} for the tuned mapping (two-sided Wilcoxon p = "
        f"{both['raw_optimal']['wilcoxon_p']:.2g}) and a mean raw independent share of "
        f"{sim['static']['raw_independent']['mean']:.3f} against {sim['tuned']['raw_independent']['mean']:.3f} (p = "
        f"{both['raw_independent']['wilcoxon_p']:.2g}).",
        f"With each atom misread at the rates the service lists (a ground atom read as excited in "
        f"{errors['ground_read_as_excited']:g} of the cases, an excited atom read as ground in "
        f"{errors['excited_read_as_ground']:g}), the same shots give mean raw optimal shares of "
        f"{noisy['static']['raw_optimal']['mean']:.2f} and {noisy['tuned']['raw_optimal']['mean']:.2f} and mean raw "
        f"independent shares of {noisy['static']['raw_independent']['mean']:.2f} and "
        f"{noisy['tuned']['raw_independent']['mean']:.2f}.",
        f"If the device were the simulator with these readout errors and nothing else, T1a would reject in "
        f"{chance['T1a']:.2f} of the cases, T1b in {chance['T1b']:.2f}, T2 in {chance['T2']:.2f} and T3 in "
        f"{chance['T3']:.2f}.",
    ]


def stored_plan() -> dict:
    path = RESULTS / f"{PLAN}.json"
    if not path.exists():
        raise SystemExit(f"{path.name} does not exist: write the plan file first (--plan)")
    return json.loads(path.read_text())


def plan() -> None:
    capabilities = stored_capabilities()
    properties, path = capabilities["properties"], RESULTS / f"{PLAN}.json"
    if path.exists():
        stored = json.loads(path.read_text())
        built = build(properties, ratios_of(stored["tuning"]))
        if {label: digest(program) for label, program in built["programs"].items()} != stored["sha256_of_the_programs"]:
            raise SystemExit(f"{path.name} does not agree with the programs built now. It is not replaced: the plan "
                             "is amended first")
        print(f"{path.name} agrees with the programs built now: {len(built['programs'])} programs")
    else:
        tuned = tuning(properties)
        built, reference = build(properties, ratios_of(tuned)), {}
        for instance in built["instances"]:
            for number, arm in enumerate(ARMS):
                label = label_of(instance["index"], arm)
                rows = rm.run_local(built["programs"][label], shots=SIM_SHOTS, steps=80,
                                    seed=point_seed(40, 0, instance["index"], number))
                reference[label] = dict(Counter("".join(str(b) for b in after) for _, after in rows))
        rows = plan_rows(built, reference, properties)
        stored = {"provenance": provenance(), "design": DESIGN, "capabilities_read_utc": capabilities["read_utc"],
                  "rules_of_the_device": rules(properties), "tuning": tuned,
                  "sha256_of_the_programs": {label: digest(program) for label, program in built["programs"].items()},
                  "order_of_the_tasks": [[task, program, shots] for task, program, shots in order()],
                  "layouts_as_they_are": built["as_they_are"], **rows, "step_zero": step_zero(rows, properties)}
        path.write_text(json.dumps(stored, indent=1, default=float) + "\n")
        print(f"wrote {path}")
    zero, tuned, listed = stored["step_zero"], stored["tuning"], order()
    dollars, fee = cost(listed, properties)
    print("E40, the two mappings of E11 on QuEra Aquila: one job")
    print(f"  {len(listed)} tasks and {sum(shots for _, _, shots in listed):,} shots: {len(CAL)} calibration tasks of "
          f"{CAL_SHOTS}, {INSTANCES * len(ARMS)} main tasks of {SHOTS}, {REPEATED * len(ARMS)} repeats")
    print(f"  USD {dollars:.2f} at the listed price (USD {properties['service']['deviceCost']['price']} a shot, "
          f"USD {fee:.2f} a task); ledger of the device USD {bj.spent(DEVICE):.2f} of USD {bj.LIMIT_USD:.2f}")
    print(f"  layouts as they are: {stored['layouts_as_they_are']}; after the fit all are within the limits; largest "
          f"move {zero['largest_move_um']['largest']:.2f} um (median {zero['largest_move_um']['median']:.2f}); smallest "
          f"gap around the radius {zero['gap_around_the_radius']['smallest']:.3f}")
    print(f"  control tuned on {tuned['instances']} instances in rows (left out: {tuned['without_a_layout_in_rows']}): "
          + ", ".join(f"{row['ratio']:g}: {row['raw_optimal']['mean']:.3f}" for row in tuned["curve"])
          + f"; best {tuned['best_ratio']:g}, E11 had {tuned['ratio_of_e11']:g}")
    for name, key in (("simulator, layouts for the device", "simulator_on_the_layouts_for_the_device"),
                      ("E11, its own layouts, the same ratios", "e11_on_its_own_layouts"),
                      ("simulator with the listed readout errors", "simulator_with_the_listed_readout_errors")):
        print(f"  {name}: " + "; ".join(
            f"{arm} optimal {zero[key][arm]['raw_optimal']['mean']:.3f}, independent "
            f"{zero[key][arm]['raw_independent']['mean']:.3f}" for arm in ARMS))
    for name, pair in zero["simulator_between_mappings"].items():
        print(f"  simulator, {name}: " + ", ".join(
            f"{measure} {pair[measure]['difference']['mean']:+.3f} (p = {pair[measure]['wilcoxon_p']:.2g})"
            for measure in MEASURES))
    print(f"  chance that a test rejects with the listed readout errors alone: "
          f"{zero['chance_that_a_test_rejects_with_the_listed_readout_errors']}")
    print(f"  listed: {zero['listed_errors']}; counted shots expected of 200: {zero['counted_shots_expected_of_200']}")
    missing = [sentence for sentence in quoted(stored, properties) if sentence not in " ".join(__doc__.split())]
    if missing:
        raise SystemExit("the text of the plan does not state these figures of step zero:\n  " + "\n  ".join(missing))
    print("  every figure of step zero that the text of the plan states agrees with the plan file")


# --------------------------------------------------------------------------- the device as the helper drives it


class Sent:
    """A program as the helper records it: its source is the program as the device receives it."""

    def __init__(self, program):
        self.program = program

    def to_ir(self, ir_type=None):
        return SimpleNamespace(source=source(self.program))


class AnalogTask:
    """A task whose result the helper can archive: the pictures of its shots as counts."""

    def __init__(self, task):
        self._task, self.id = task, task.id

    def state(self):
        return self._task.state()

    def metadata(self):
        return self._task.metadata()

    def result(self):
        result = self._task.result()
        return SimpleNamespace(measurement_counts=pictures(result.measurements), measured_qubits=None,
                               task_metadata=result.task_metadata, additional_metadata=result.additional_metadata)


class AnalogDevice:
    """The device behind the helper: programs go in as they are, shots come back as pictures."""

    def __init__(self, access, device):
        self._access, self._device = access, device

    def run(self, program, *args, shots: int, **options):
        return AnalogTask(self._device.run(program.program, *args, shots=shots, **options))

    def task(self, task_id: str):
        from braket.aws import AwsQuantumTask

        name = f"arn:aws:braket:{self._access.region}:{self._access.session.account_id}:quantum-task/{task_id}"
        return AnalogTask(AwsQuantumTask(name, aws_session=self._access.session))

    def published(self) -> dict:
        return bj.published(self._device)

    def __getattr__(self, name: str):
        return getattr(self._device, name)


class HeldBack:
    """A device that sends the first tasks of a call and refuses the others: the main tasks wait for the check."""

    def __init__(self, device, allow: int):
        self._device, self._left = device, allow

    def run(self, *args, **kwargs):
        if self._left <= 0:
            raise bj.Refused("held back until the calibration tasks have passed their check")
        self._left -= 1
        return self._device.run(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._device, name)


class StandIn(bj.LocalDevice):
    """A device that does not exist: the local simulator with made-up loading and readout errors."""

    NOT_LOADED, AS_EXCITED, AS_GROUND = 0.01, 0.05, 0.10

    def __init__(self, noise: float | None):
        super().__init__("local stand-in", 0.01, self._shots)
        self._noise = noise or 0.0

    def _shots(self, sent: Sent, shots: int, index: int) -> dict:
        rng = np.random.default_rng(point_seed(40, 2, index))
        filling = json.loads(source(sent.program))["setup"]["ahs_register"]["filling"]
        out: Counter = Counter()
        for _, after in rm.run_local(sent.program, shots=shots, steps=80, seed=point_seed(40, 3, index)):
            before = [int(bool(f) and rng.random() >= self.NOT_LOADED) for f in filling]
            if rng.random() < self._noise:
                after = rng.integers(0, 2, len(after)).tolist()
            seen = [int(b and (rng.random() >= self.AS_EXCITED if a else rng.random() < self.AS_GROUND))
                    for b, a in zip(before, after)]
            out["".join(map(str, before)) + "".join(map(str, seen))] += 1
        return dict(out)


def open_device() -> tuple:
    access, device = bj.open_device(DEVICE)
    return access, AnalogDevice(access, device)


# --------------------------------------------------------------------------- sending


def calibration(tasks: dict) -> dict:
    """What the three calibration tasks measured for each site, and the check before the main tasks."""
    loaded = {"fill_a": set(LOADED_IN_A), "fill_b": set(range(SITES)) - set(LOADED_IN_A)}
    share = lambda hits, of: None if not of else hits / of  # noqa: E731
    seen_loaded, seen_empty, kept = [None] * SITES, [None] * SITES, [None] * SITES
    for label, sites in loaded.items():
        rows, _ = tasks[label]
        for k in range(SITES):
            there = sum(before[k] for before, _ in rows)
            if k in sites:
                seen_loaded[k] = share(there, len(rows))
                kept[k] = share(sum(after[k] for before, after in rows if before[k]), there)
            else:
                seen_empty[k] = share(there, len(rows))
    rows, _ = tasks["pi_pulse"]
    excited = [share(sum(1 - after[k] for before, after in rows if before[k]), sum(before[k] for before, _ in rows))
               for k in range(SITES)]
    known = lambda values: [v for v in values if v is not None]  # noqa: E731
    mean = lambda values: float(np.mean(known(values))) if known(values) else None  # noqa: E731
    passes = (len(known(seen_loaded)) == len(known(seen_empty)) == SITES
              and min(seen_loaded) > 0.5 and max(seen_empty) < 0.5)
    return {"shots": {label: len(rows) for label, (rows, _) in tasks.items()},
            "failed": {label: failed for label, (_, failed) in tasks.items()},
            "loaded_site_seen": seen_loaded, "empty_site_seen": seen_empty, "atom_kept_without_drive": kept,
            "read_excited_after_pi_pulse": excited,
            "mean": {"loaded_site_seen": mean(seen_loaded), "empty_site_seen": mean(seen_empty),
                     "atom_kept_without_drive": mean(kept), "read_excited_after_pi_pulse": mean(excited)},
            "passes": bool(passes)}


def programs_for(properties: dict, listed: list) -> list:
    """(label, program, shots) of the tasks in the order of sending; a program that the plan does not hold stops."""
    planned = stored_plan()
    built = build(properties, ratios_of(planned["tuning"]))
    for label, program in built["programs"].items():
        if digest(program) != planned["sha256_of_the_programs"][label]:
            raise SystemExit(f"the program {label} built now is not the one of the plan file: nothing is sent")
    return [(task, Sent(built["programs"][program]), shots) for task, program, shots in listed]


def send(key: str, opened: tuple, properties: dict, listed: list) -> dict:
    """First call: plan the job and send the calibration tasks. Second call: check them and send the rest."""
    access, device = opened
    service = getattr(device, "service", "braket")
    mine = [job for job in bj.jobs_of(hj.load_manifest(EXPERIMENT)) if job["service"] == service and job["device"] == key]
    job = next((j for j in mine if any(task["state"] in bj.NOT_SENT for task in j["tasks"])), None)
    programs = programs_for(properties, listed)
    if job is None:
        if mine:
            raise SystemExit(f"not submitted: {EXPERIMENT} has a job on {key}. The experiment is one job; a further "
                             "one needs an amendment")
        facts = {"kind": KIND, "plan_sha256": hashlib.sha256((RESULTS / f"{PLAN}.json").read_bytes()).hexdigest(),
                 "rules_of_the_device": rules(properties), "listed_errors": listed_errors(properties),
                 "figures_updated": properties["service"].get("updatedAt"),
                 "figures_read_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "calibration": {"tasks": list(CAL), "loaded_in_fill_a": list(LOADED_IN_A)}}
        try:
            bj.submit(EXPERIMENT, __file__, key, (access, HeldBack(device, len(CAL))), programs, facts)
        except SystemExit as stop:
            if "was refused" not in str(stop):
                raise
        job = next(j for j in bj.jobs_of(hj.load_manifest(EXPERIMENT)) if j["service"] == service and j["device"] == key)
        print(f"job {job['tag']}: the calibration tasks are sent; the main tasks wait for their check", flush=True)
        return job
    handles = [bj._handle(access, device, task) for task in job["tasks"] if task["label"] in CAL]
    states = [str(handle.state()) for handle in handles]
    if states != ["COMPLETED"] * len(CAL):
        raise SystemExit(f"not continued: the calibration tasks of the job {job['tag']} are {states}")
    tasks = {label: shots_of({"index": label, "counts": bj.as_qiskit(handle.result().measurement_counts)})
             for label, handle in zip(CAL, handles)}
    check = calibration(tasks)
    print(f"calibration tasks of the job {job['tag']}: share of the shots in which a loaded site was seen "
          f"{check['loaded_site_seen']}, an empty one {check['empty_site_seen']}; means: an atom kept without a drive "
          f"{check['mean']['atom_kept_without_drive']}, read as excited after the pi pulse "
          f"{check['mean']['read_excited_after_pi_pulse']}", flush=True)
    if not check["passes"]:
        raise SystemExit("not continued: the calibration tasks did not show the loaded and the empty sites. "
                         "Close the job with --close")
    return bj.submit(EXPERIMENT, __file__, key, opened, programs, {})


def submit() -> None:
    hj.e20.require_committed_code()
    access, device = open_device()
    live, stored = json.loads(device.properties.json()), stored_capabilities()["properties"]
    if rules(live) != rules(stored):
        raise SystemExit("not submitted: a figure of the device that the plan depends on has changed since "
                         f"{CAPABILITIES} was written. The plan is amended first")
    send(DEVICE, (access, device), live, order())


# --------------------------------------------------------------------------- analysis


def analyse_tasks(tasks: list, count: int) -> dict:
    """The planned tests and what is reported with them, from the archived shots of one job."""
    planned = stored_plan()
    by_label = {task["label"]: shots_of(task) for task in tasks if task.get("counts") is not None}
    if not set(CAL) <= set(by_label):
        return {"test": None, "calibration": None,
                "verdict": "a calibration task did not complete: the main tasks were not sent and no test was made"}
    check = calibration({label: by_label[label] for label in CAL})
    if not check["passes"]:
        return {"test": None, "calibration": check,
                "verdict": "the calibration tasks did not pass the check of the plan: the main tasks were not sent "
                           "and no test was made"}
    listed = {instance["index"]: instance for instance in instances()[:count]}
    device, simulator, measured, table, repeats = {}, {}, {}, [], []
    as_excited = 1.0 - check["mean"]["atom_kept_without_drive"]
    as_ground = 1.0 - check["mean"]["read_excited_after_pi_pulse"]
    for row in planned["instances"][:count]:
        graph = listed[row["index"]]["graph"]
        entry = {"index": row["index"], "optimum": row["optimum"], "greedy_finds_an_optimum": row["greedy"] == row["optimum"],
                 "uniform_random_subsets": row["uniform_random_subsets"]}
        for arm in ARMS:
            label = row[arm]["label"]
            device[label] = shares(graph, row["optimum"], *by_label.get(label, ([], 0)))
            simulator[label] = row[arm]["simulator"]
            measured[label] = misread(graph, row["optimum"], simulator[label]["after"], as_excited, as_ground)
            entry[arm] = {"device": device[label],
                          "simulator": {k: v for k, v in simulator[label].items() if k not in ("after", "seed")},
                          "simulator_with_the_measured_readout": measured[label],
                          "e11_on_its_own_layout": row[arm]["e11_on_its_own_layout"]}
            if f"{label}_repeat" in by_label:
                again = shares(graph, row["optimum"], *by_label[f"{label}_repeat"])
                repeats.append({"program": label, "first": device[label], "repeat": again})
        table.append(entry)
    on_device, on_simulator, with_readout = columns(device, count), columns(simulator, count), columns(measured, count)
    tests = planned_tests(on_device, on_simulator)
    uniform = {measure: [row["uniform_random_subsets"][measure] for row in planned["instances"][:count]]
               for measure in MEASURES}
    against = lambda other: {arm: {measure: paired(on_device[arm][measure], other(arm, measure))  # noqa: E731
                                   for measure in MEASURES} for arm in ARMS}
    moved = [abs(r["first"]["raw_optimal"] - r["repeat"]["raw_optimal"]) for r in repeats
             if r["first"]["raw_optimal"] is not None and r["repeat"]["raw_optimal"] is not None]
    return {
        "test": {name: {"what": TESTS[name], "method": "two-sided Wilcoxon signed-rank test over the instances",
                        "alpha": ALPHA, **tests[name]} for name in TESTS},
        "descriptive": {
            "device_against_simulator": against(lambda arm, measure: on_simulator[arm][measure]),
            "device_between_mappings": {f"{a} against {b}": between(on_device, a, b) for a, b in PAIRS},
            "simulator_between_mappings": {f"{a} against {b}": between(on_simulator, a, b) for a, b in PAIRS},
            "device_against_uniform_random_subsets": against(lambda arm, measure: uniform[measure]),
            "device_against_simulator_with_the_measured_readout": against(lambda arm, measure: with_readout[arm][measure]),
            "measured_readout": {"ground_read_as_excited": as_excited, "excited_read_as_ground": as_ground},
            "greedy_finds_an_optimum": sum(entry["greedy_finds_an_optimum"] for entry in table),
            "repeats": {"tasks": len(repeats), "largest_move_of_the_raw_optimal_share": max(moved, default=None),
                        "mean_move_of_the_raw_optimal_share": float(np.mean(moved)) if moved else None, "rows": repeats},
            "shots": {key: sum(row[key] for row in device.values())
                      for key in ("shots", "failed", "site_not_loaded", "counted")}},
        "sweep_ratios": ratios_of(planned["tuning"]), "calibration": check, "instances": table}


def report(title: str, result: dict) -> None:
    print(title)
    if result["test"] is None:
        print(f"  {result['verdict']}")
        return
    for name, test in result["test"].items():
        p = "none" if test["wilcoxon_p"] is None else f"{test['wilcoxon_p']:.3g}"
        print(f"  {name} ({test['what']}): {test['first']['mean']:.3f} against {test['second']['mean']:.3f} over "
              f"{test['pairs']} instances, difference {test['difference']['mean']:+.3f} (95% interval half-width "
              f"{test['difference']['ci95']:.3f}); p = {p}; rejects at alpha {ALPHA}: {test['rejects']}")
    shots, check = result["descriptive"]["shots"], result["calibration"]
    print(f"  shots: {shots['shots']:,} sent, {shots['failed']} failed, {shots['site_not_loaded']} with a site not "
          f"loaded, {shots['counted']:,} counted")
    print(f"  calibration: a loaded site seen in {check['mean']['loaded_site_seen']:.3f}, an empty one in "
          f"{check['mean']['empty_site_seen']:.3f}, an atom kept without a drive in "
          f"{check['mean']['atom_kept_without_drive']:.3f}, read as excited after the pi pulse in "
          f"{check['mean']['read_excited_after_pi_pulse']:.3f}")
    repeats = result["descriptive"]["repeats"]
    if repeats["mean_move_of_the_raw_optimal_share"] is not None:
        print(f"  repeats: {repeats['tasks']} tasks; the raw optimal share moved by "
              f"{repeats['mean_move_of_the_raw_optimal_share']:.3f} on average, at most "
              f"{repeats['largest_move_of_the_raw_optimal_share']:.3f}")


def dry_run(args) -> None:
    started = time.time()
    properties = stored_capabilities()["properties"]
    count, repeated = (4, 1) if args.quick else (INSTANCES, REPEATED)
    listed, key, device = order(count, repeated), "local-aquila", StandIn(args.noise)
    real_out = hj.OUT
    hj.OUT = Path(tempfile.mkdtemp(prefix="e40_dryrun_"))
    try:
        job = send(key, (None, device), properties, listed)
        states = [task["state"] for task in job["tasks"]]
        assert states == ["CREATED"] * len(CAL) + ["PLANNED"] * (len(listed) - len(CAL)), states
        job = send(key, (None, device), properties, listed)
        assert all(task["state"] == "CREATED" for task in job["tasks"]) and len(device.tasks) == len(listed)
        bj.collect(EXPERIMENT, lambda _key: (None, device))
        job = next(j for j in bj.jobs_of(hj.load_manifest(EXPERIMENT)) if j["device"] == key)
        result = analyse_tasks(hj.read_archive(hj.OUT / "raw" / job["archive"])["tasks"], count)
        report(f"dry run: {len(listed)} tasks on a local stand-in", result)
    finally:
        hj.OUT = real_out
    hj.save_result(hj.dry_run_name(STEM, args), {
        "design": DESIGN,
        "execution": "a local stand-in: the local simulator with made-up loading and readout errors"
                     + (f", the picture after the drive random in {args.noise} of the shots" if args.noise else ""),
        "note": "dry run: it validates the pipeline and the analysis and carries no information about a device",
        "verdict": "dry run, no verdict", "instances_run": count, "repeated": repeated, **result,
        "wall_s": round(time.time() - started, 1)})


def analyse() -> None:
    for job, record in bj.to_analyse(EXPERIMENT, STEM):
        result = analyse_tasks(record["tasks"], INSTANCES)
        report(f"{job['device_name']}, job {job['tag']}", result)
        hj.save_result(f"{STEM}_{job['tag']}", {
            "design": DESIGN, "execution": f"{job['device_name']} through Amazon Braket, analog Hamiltonian simulation",
            "plan_sha256": job["plan_sha256"], "rules_of_the_device": job["rules_of_the_device"],
            "listed_errors": job["listed_errors"], "figures_updated": job["figures_updated"],
            "figures_read_utc": job["figures_read_utc"], **result, **bj.job_summary(EXPERIMENT, job, __file__)})


def main() -> None:
    args = hj.parse(hj.parser(__doc__, {"close": "as --collect, for a job whose remaining tasks will not be sent",
                                        "read-device": "a free call: store what the service lists for the device"}))
    if args.plan:
        plan()
    elif args.read_device:
        read_device()
    elif args.dry_run:
        dry_run(args)
    elif args.status:
        bj.status(EXPERIMENT, lambda _key: open_device())
    elif args.submit:
        submit()
    elif args.collect or args.close:
        bj.collect(EXPERIMENT, lambda _key: open_device(), close=args.close)
    else:
        analyse()


if __name__ == "__main__":
    main()
