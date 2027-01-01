"""E39 - the matched-null test of hardware rounds 2A and 4 on superconducting devices of two further vendors.

Analysis plan fixed before any task of this script was sent.
State when this text was last changed: amendment 2. The job on IQM Garnet is analysed and its result is stored.
The job on Rigetti Cepheus-1-108Q ended at its check and is reported; it has no main task. No task of a
screen or of a further job exists.

Question
    Rounds 2A and 4 ran one 18-qubit QAOA circuit, bound three ways, on two IBM devices; round 12 ran it in
    native gates on a trapped-ion device. Does the test of round 2A reject on gate-model devices of further
    vendors, and what share of the ideal excess of constraint-satisfying samples do they keep?

Devices
    The gate-model devices that the account reaches through Amazon Braket, whose vendor is not yet in the
    paper, that have at least 18 qubits and that were online when this plan was committed (29 December
    2026): IQM Garnet (20 qubits) and Rigetti Cepheus-1-108Q (107 qubits listed). IQM Emerald is a second
    device of a vendor in this list and is left out. AQT Ibex-Q1 has 12 qubits and cannot hold the circuit.
    The founder's word of 29 December 2026: with the device of P3 offline, another device is tried. The
    limit of 200 dollars a device stays.

What is run. The design of rounds 2A and 4, with what another service makes necessary.
  - Instance, circuit and bindings are e14.qaoa_problem(): the 18-qubit instance, QAOA at depth 1 on the
    normalised Hamiltonian, one parameterised circuit bound three ways:
      qaoa        (gamma*, beta*)   the exact-optimal angles of E10
      null_beta   (gamma*, 0)       ideal output exactly uniform
      null_gamma  (0, beta*)        ideal output exactly uniform
  - Placement and routing: the procedure of E14. Qiskit, optimisation level 3 with the device's error
    data, once per transpiler seed 0 to 7; the circuit with the fewest two-qubit gates is kept, the lowest
    seed among equals. The error data are the figures the service lists for the device when the job is
    planned: the fidelity of the CZ gate of every connection, and of the readout and the single-qubit gates
    of every qubit. They are stored with the job. Two rules bound the search. A connection with no listed
    CZ fidelity, or one below 0.90, is not used. And the circuit is placed within a region of at most 22
    qubits: it starts with the connection of the highest listed fidelity and grows by one qubit at a time,
    the qubit with the most connections into the region (among equals the one whose best connection into
    the region has the highest fidelity, then the lower number). The second rule keeps the exact check
    below feasible.
  - Native gates, run as written. The transpiled circuit (CZ, SX, X, RZ) is written in the native gates of
    the device and sent as a verbatim program: the provider's compiler is otherwise free to remove gates,
    and the gates of a null cancel. Rigetti: RX(pi/2), RX(pi), RZ and CZ. IQM: CZ and the pulse
    PRX(theta, phi); an RZ needs no pulse and is carried in the phase of the later pulses of its qubit.
    The three bindings have the same two-qubit gates and the same pulses at the same places. They differ
    in RZ angles (Rigetti) or in pulse phases (IQM) only.
  - Exact check. For each binding the exact output of the native program on the measured qubits must agree
    with the ideal distribution of the logical circuit to 1e-10 (the provider's local simulator). A
    program that fails is not sent.
  - Two calibration tasks of 1,000 shots, sent first. One prepares the logical qubits 0, 3, 4, 9, 13 and
    16 in 1 and the others in 0; the other prepares the complement. Each measured qubit is prepared once in
    0 and once in 1. They give the readout error of each measured qubit, as the two calibration circuits
    of rounds 2A and 4 did, and they check the order of the bits. They are reported, not used to correct
    counts. On the IQM device a qubit prepared in 0 gets two pi pulses, because a program must hold a gate
    on every qubit it measures; its error of reading 0 includes them.
  - Main tasks: 15 tasks of 2,000 shots, five for each binding, sent in the order qaoa, null_beta,
    null_gamma, five times. That is 10,000 shots for each binding.
  - Check before the main tasks. The main tasks are sent only after both calibration tasks have completed
    and each of the 18 bits has shown its prepared value in more than half of the shots of both tasks. No
    outcome of the experiment is in these tasks. If the check fails, the job is closed and reported as it
    is.
  - No error mitigation, no dynamical decoupling and no twirling: the device runs the gates as written.
    Rounds 2A and 4 used dynamical decoupling and twirling. This is a difference between the rounds.
  - 32,000 shots and 17 tasks a device. --plan states the cost at the listed prices. A task that fails is
    not sent again; the test uses the shots that exist.

Hypothesis and test, as in rounds 2A and 4, for each device on its own
    P(constraint-satisfying | qaoa) is greater than P(constraint-satisfying | null): one-sided Fisher exact
    test of the constraint-satisfying samples of the qaoa binding against those of the two nulls pooled,
    alpha = 0.01. Two devices are two tests. No joint statement is made, and the chance of at least one
    false rejection is at most 0.02. --plan states the chance to reject for several kept shares.
    Reading. A rejection says that the trained circuit left a signal on that device. No rejection does not
    say that it left none: the interval of the kept share says what the data allow.

Reported descriptively only, whatever the outcome
  - what E14 part A reports for each binding (constraint-satisfying samples, QUBO ground level, true
    optimum and lowest 0.1% of states with exact 95% intervals, the approximation ratio, the noiseless
    values), whether the two nulls differ from each other and from the uniform rate, the kept share of the
    ideal excess with a bootstrap interval, and the counts of every task;
  - the circuit: transpiler seed, two-qubit gates, depth, pulses, the qubits, the listed fidelities of its
    gates and of the readout of its qubits with their products, the date of those figures, and the
    measured readout errors;
  - the figures of rounds 2A, 4 and 12 next to these. No test is made between devices: the rounds differ
    in device, vendor, day, routing, shots and the suppression of errors.

No run is excluded. Every job is listed in results/e39_submission.json and in every result. Raw counts are
archived before any analysis, and a device result is never replaced. A device that has a job of this
experiment gets a further one only with --again.

Amendment 1 (29 December 2026)
    Written after the calibration tasks of the job on Rigetti Cepheus-1-108Q had failed the check before the
    main tasks, and after the result of the job on IQM Garnet was stored. No main task of the Rigetti job
    exists, so no outcome of the experiment on that device has been seen. The plan says that such a job is
    closed and reported as it is. The analysis had no report for it: it stopped. From here on the analysis
    of a job whose calibration tasks fail the check writes a result with the circuit, the readout figures
    of every bit from the two calibration tasks next to the listed readout fidelity of its qubit, and the
    statement that the main tasks were not sent and no test was made. Nothing else changes. The result of
    the job on IQM Garnet was made by the script as it was before this amendment.

Amendment 2 (29 December 2026)
    Written before any further task was sent. The job on Rigetti Cepheus-1-108Q ended at its check. Of the
    twelve qubits that cal_pattern prepared in 0, five read 1 in more than a quarter of the shots and two of
    them in more than half. The circuit had been placed with readout figures that the service listed two
    minutes before (0.94 to 0.99 for these 18 qubits). The listed figures did not describe what the tasks
    measured. A further job on a device (--again) is therefore placed from figures that are measured.
  - The screen: four tasks of 1,000 shots, sent as a job of their own (--screen) before the further job is
    planned. They prepare and measure every qubit that has a connection the plan allows (a listed CZ
    fidelity of 0.90 or more): all in 0, all in 1, and the two colourings of the device's graph of
    connections, in which every screened neighbour of a qubit is prepared in the other value. Each screened
    qubit is prepared twice in 0 and twice in 1, once with its neighbours alike and once unlike. The
    programs are native and verbatim and hold one preparation for each qubit, as the calibration tasks do.
    No gate of the experiment's circuit and no outcome of the experiment is in them.
  - The floor. The score of a qubit is the lowest share of its prepared value over the four tasks. A qubit
    with a score below the floor is not used: its connections count as connections without a listed
    fidelity. The floor is the highest of 0.95, 0.90, 0.85, 0.80, 0.75 and 0.70 at which the region of the
    plan reaches its 22 qubits. If it does at none of them, no job is planned and the screen is reported.
  - In the error data of the placement the readout figure of a qubit is the mean share of its prepared
    value over the four tasks, in place of the listed figure. The CZ and single-qubit figures stay those
    the service lists when the job is planned. Listed and measured figures are stored with the job.
  - The job is planned within 30 minutes of the creation of the last screen task; later, a new screen is
    needed. A screen has four tasks with counts or it is not used.
  - Nothing else changes: the instance, the circuit and its bindings, the routing, the exact check, the two
    calibration tasks and their check, the 15 main tasks, the test, alpha and what is reported. If the
    calibration tasks of the further job fail the check, the job is closed and reported (amendment 1). A
    device gets no third job in this experiment.
  - Reported in addition: for every screened qubit its four shares next to its listed readout figure; for
    the qubits of the circuit the shares of the screen next to those of the job's own calibration tasks.
    The screen is a job of the manifest and is listed in every result. --plan states its cost.
    The result of the job on IQM Garnet and the report of the first job on Rigetti Cepheus-1-108Q were made
    by the script as it was before this amendment. A first job on a device is planned as before.

Usage
    python e39_braket_matched_null.py --plan       # offline: design, cost, what 30,000 shots can decide
    python e39_braket_matched_null.py --dry-run [--quick] [--noise P]
                                                   # the whole pipeline against two local stand-ins, one for
                                                   # each family of native gates; P: share of shots replaced
                                                   # by uniform strings; --quick: one task for each binding
    QFPO_BRAKET_DEVICE=iqm-garnet python e39_braket_matched_null.py --submit
                                                   # first call: plans the job, sends the calibration tasks;
                                                   # second call: checks them and sends the main tasks
    QFPO_BRAKET_DEVICE=rigetti-cepheus python e39_braket_matched_null.py --screen
                                                   # amendment 2: the screen of a further job; then --collect
    QFPO_BRAKET_DEVICE=rigetti-cepheus python e39_braket_matched_null.py --submit --again
                                                   # the further job, placed from the screen; then --submit
    python e39_braket_matched_null.py --status | --collect | --close | --analyse
"""

from __future__ import annotations

import calendar
import gzip
import hashlib
import json
import math
import os
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import braket_jobs as bj
import hardware_jobs as hj
import numpy as np
from common import point_seed

e14 = hj.e14

EXPERIMENT = "e39"
STEM = "e39_braket_matched_null"
ALPHA = 0.01
DEVICES = {"iqm-garnet": "prx", "rigetti-cepheus": "rx"}     # device of the platform's table: family of native gates
ARMS = ("qaoa", "null_beta", "null_gamma")
CAL = ("cal_pattern", "cal_complement")
PATTERN = (0, 3, 4, 9, 13, 16)                               # logical qubits prepared in 1 by cal_pattern
ROUNDS, SHOTS_PER_TASK, CAL_SHOTS = 5, 2000, 1000
QUICK_ROUNDS = 1                                             # --dry-run --quick
MIN_FIDELITY, REGION = 0.90, 22
EXACT = 1e-10
KEPT_SHARES = (0.02, 0.05, 0.10, 0.20, 0.40)                 # --plan: the chance to reject at these kept shares
SCREEN = ("screen_zeros", "screen_ones", "screen_even", "screen_odd")   # amendment 2: the tasks of a screen
SCREEN_KIND, MAIN_KIND = "readout screen", "matched null, three bindings"
FLOORS, SCREEN_MINUTES = (0.95, 0.90, 0.85, 0.80, 0.75, 0.70), 30
DESIGN = __doc__.split("\nUsage\n")[0].strip()


# --------------------------------------------------------------------------- the device's figures and the region


def figures(device) -> dict:
    """What the service lists for a device: the CZ fidelity of each connection, readout and single-qubit fidelity."""
    props = json.loads(device.properties.json())
    listed = props.get("standardized") or {}

    def pick(entries: list, names: tuple):
        for wanted in names:
            for entry in entries:
                if (entry.get("fidelityType") or {}).get("name") == wanted:
                    return float(entry["fidelity"])
        return None

    qubits, connections = {}, {}
    for label, entry in (listed.get("oneQubitProperties") or {}).items():
        values = entry.get("oneQubitFidelity") or []
        qubits[int(label)] = {"readout": pick(values, ("READOUT",)),
                              "single": pick(values, ("RANDOMIZED_BENCHMARKING", "SIMULTANEOUS_RANDOMIZED_BENCHMARKING"))}
    for name, entry in (listed.get("twoQubitProperties") or {}).items():
        a, b = sorted(int(x) for x in name.split("-"))
        connections[(a, b)] = next((float(g["fidelity"]) for g in entry.get("twoQubitGateFidelity") or []
                                    if str(g.get("gateName")).upper() == "CZ"), None)
    return {"name": device.name, "provider": device.provider_name, "qubits_listed": props["paradigm"].get("qubitCount"),
            "native_gates": props["paradigm"].get("nativeGateSet"), "figures_updated": props["service"].get("updatedAt"),
            "read_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "qubits": {str(q): qubits[q] for q in sorted(qubits)},
            "connections": {f"{a}-{b}": connections[(a, b)] for a, b in sorted(connections)}}


def good_connections(fig: dict) -> dict:
    return {tuple(int(x) for x in name.split("-")): f for name, f in fig["connections"].items()
            if f is not None and f >= MIN_FIDELITY}


def region(fig: dict) -> list:
    """The qubits the circuit may use: grown from the best connection, the best-connected qubit first."""
    good = good_connections(fig)
    if not good:
        raise SystemExit(f"{fig['name']} lists no connection with a CZ fidelity of {MIN_FIDELITY} or more")
    inside = list(max(good, key=lambda pair: (good[pair], -pair[0], -pair[1])))
    while len(inside) < REGION:
        into = defaultdict(list)
        for (a, b), f in good.items():
            if (a in inside) != (b in inside):
                into[b if a in inside else a].append(f)
        if not into:
            break
        inside.append(max(into, key=lambda q: (len(into[q]), max(into[q]), -q)))
    return sorted(inside)


def target_of(fig: dict, inside: list):
    """The region as a Qiskit target with the listed errors; its qubits are numbered in the order of `inside`."""
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import CZGate, Measure, RZGate, SXGate, XGate
    from qiskit.transpiler import InstructionProperties, Target

    index = {q: i for i, q in enumerate(inside)}
    error = lambda value: None if value is None else max(0.0, 1.0 - value)  # noqa: E731
    of = lambda q, what: (fig["qubits"].get(str(q)) or {}).get(what)  # noqa: E731
    read = lambda q: of(q, "readout") if of(q, "screen_mean") is None else of(q, "screen_mean")  # noqa: E731
    target = Target(num_qubits=len(inside))
    target.add_instruction(RZGate(Parameter("theta")), {(i,): InstructionProperties(error=0.0) for i in index.values()})
    for gate in (SXGate(), XGate()):
        target.add_instruction(gate, {(index[q],): InstructionProperties(error=error(of(q, "single"))) for q in inside})
    pairs = {}
    for (a, b), f in good_connections(fig).items():
        if a in index and b in index:
            pairs[(index[a], index[b])] = pairs[(index[b], index[a])] = InstructionProperties(error=error(f))
    target.add_instruction(CZGate(), pairs)
    target.add_instruction(Measure(), {(index[q],): InstructionProperties(error=error(read(q))) for q in inside})
    return target


def stand_in_figures(family: str, rows: int = 4) -> dict:
    """A device that does not exist, for dry runs: a grid of 4 (or `rows`) by 6 qubits with made-up figures."""
    cols = 6
    first = 1 if family == "prx" else 0                      # one family numbers its qubits from 1
    label = lambda r, c: first + r * cols + c  # noqa: E731
    rng = np.random.default_rng(point_seed(39, 0, first))
    qubits = {str(label(r, c)): {"readout": round(float(rng.uniform(0.95, 0.99)), 4),
                                 "single": round(float(rng.uniform(0.998, 0.9995)), 5)}
              for r in range(rows) for c in range(cols)}
    connections = {}
    for r in range(rows):
        for c in range(cols):
            for dr, dc in ((0, 1), (1, 0)):
                if r + dr < rows and c + dc < cols:
                    a, b = sorted((label(r, c), label(r + dr, c + dc)))
                    connections[f"{a}-{b}"] = round(float(rng.uniform(0.85, 0.997)), 4)
    return {"name": f"local stand-in ({family})", "provider": "none", "qubits_listed": rows * cols,
            "native_gates": ["cz", family], "figures_updated": None, "read_utc": None, "qubits": qubits,
            "connections": connections}


# --------------------------------------------------------------------------- the native programs


def native_ops(bound, family: str) -> list:
    """The gates of a bound, transpiled circuit in a family of native gates: [gate, qubits, angles]."""
    ops, frame = [], defaultdict(float)
    for inst in bound.data:
        name = inst.operation.name
        qubits = [bound.find_bit(q).index for q in inst.qubits]
        if name in ("measure", "barrier"):
            continue
        if name == "cz":
            ops.append(["cz", qubits, []])
        elif name == "rz":
            angle = float(inst.operation.params[0])
            if family == "prx":
                frame[qubits[0]] += angle                    # no pulse: the later pulses of the qubit carry it
            else:
                ops.append(["rz", qubits, [angle]])
        elif name in ("sx", "x"):
            turn = math.pi / 2 if name == "sx" else math.pi
            ops.append(["prx", qubits, [turn, -frame[qubits[0]]]] if family == "prx" else ["rx", qubits, [turn]])
        else:
            raise SystemExit(f"the transpiled circuit holds the gate {name}, which has no native form here")
    return ops


def calibration_ops(measured: list, ones: set, family: str) -> list:
    """Prepare the logical qubits in `ones` in 1 and the others in 0, with a gate on every measured qubit."""
    ops = []
    for k, q in enumerate(measured):
        if family == "prx":
            ops += [["prx", [q], [math.pi, 0.0]]] * (1 if k in ones else 2)
        else:
            ops.append(["rx", [q], [math.pi]] if k in ones else ["rz", [q], [0.0]])
    return ops


def braket_program(ops: list, labels: list):
    """The native gates on the device's qubits as one verbatim box: the device runs them as written."""
    from braket.circuits import Circuit

    inner = Circuit()
    for name, qubits, angles in ops:
        getattr(inner, name)(*[labels[q] for q in qubits], *angles)
    return Circuit().add_verbatim_box(inner)


def exact_output(ops: list, measured: list) -> np.ndarray:
    """Exact distribution of native gates on the measured qubits, in the order of the logical bits, indexed as Qiskit does."""
    from braket.circuits import Circuit
    from braket.devices import LocalSimulator

    used = sorted({q for _, qubits, _ in ops for q in qubits})
    place = {q: i for i, q in enumerate(used)}
    circuit = Circuit()
    for name, qubits, angles in ops:
        getattr(circuit, name)(*[place[q] for q in qubits], *angles)
    targets = sorted(place[q] for q in measured)             # ascending: the simulator's own order
    circuit.probability(target=targets)
    values = np.asarray(LocalSimulator("braket_sv").run(circuit, shots=0).result().values[0])
    n = len(measured)
    axes = [targets.index(place[measured[k]]) for k in range(n - 1, -1, -1)]
    return values.reshape((2,) * n).transpose(axes).reshape(-1)


def prepare(problem: dict, fig: dict, family: str) -> dict:
    """Place, route and write the circuit for a device, and check every program exactly. Nothing is sent."""
    inside = region(fig)
    seed, isa = hj.transpile_best(problem["circuit"], range(8), target=target_of(fig, inside))
    measured = e14.measured_physical(isa)
    if len(measured) != problem["n"]:
        raise SystemExit("the transpiled circuit does not measure every logical qubit")
    names = {p.name: p for p in isa.parameters}
    ops = {}
    for arm in ARMS:
        bind = problem["bindings"][arm]
        ops[arm] = native_ops(isa.assign_parameters({names["gamma"]: bind["gamma"], names["beta"]: bind["beta"]}), family)
    shape = [[name, qubits] for name, qubits, _ in ops["qaoa"]]
    for arm in ARMS:
        if [[name, qubits] for name, qubits, _ in ops[arm]] != shape:
            raise SystemExit(f"the binding {arm} does not have the gates of the trained binding at the same places")
    ones = set(PATTERN)
    ops["cal_pattern"] = calibration_ops(measured, ones, family)
    ops["cal_complement"] = calibration_ops(measured, set(range(problem["n"])) - ones, family)
    largest = {}
    for arm in ARMS:
        largest[arm] = float(np.abs(exact_output(ops[arm], measured) - problem["ideal"][arm]).max())
    for label, prepared in (("cal_pattern", ones), ("cal_complement", set(range(problem["n"])) - ones)):
        want = np.zeros(2 ** problem["n"])
        want[sum(1 << k for k in prepared)] = 1.0
        largest[label] = float(np.abs(exact_output(ops[label], measured) - want).max())
    bad = {label: value for label, value in largest.items() if value > EXACT}
    if bad:
        raise SystemExit(f"a native program does not give its exact output: {bad}; nothing is sent")
    good = good_connections(fig)
    pairs = [tuple(sorted(inside[q] for q in qubits)) for name, qubits, _ in ops["qaoa"] if name == "cz"]
    physical = [inside[q] for q in measured]
    readout = [(fig["qubits"].get(str(q)) or {}).get("readout") for q in physical]
    measured_first = {} if "screen" not in fig else {"screen": {**fig["screen"], **{
        f"{what}_share_of_the_prepared_value": [fig["qubits"][str(q)][f"screen_{what}"] for q in physical]
        for what in ("lowest", "mean")}}}
    return {"family": family, "ops": ops, "labels": inside, "measured": measured, "exact_check_largest_difference": largest,
            "facts": {
                "family": family, "transpiler_seed": seed, "region": inside, "physical": physical,
                "qubits_used": sorted({inside[q] for _, qubits, _ in ops["qaoa"] for q in qubits}),
                "two_qubit_gates": len(pairs), "pulses": sum(name in ("prx", "rx") for name, _, _ in ops["qaoa"]),
                "depth": isa.depth(lambda inst: inst.operation.name != "measure"),
                "figures_updated": fig["figures_updated"], "figures_read_utc": fig["read_utc"],
                "listed": {"cz_fidelity_median_of_the_circuit": float(np.median([good[p] for p in pairs])),
                           "cz_fidelity_lowest_of_the_circuit": float(min(good[p] for p in pairs)),
                           "p_no_two_qubit_error": float(np.prod([good[p] for p in pairs])),
                           "readout_fidelity": readout,
                           "p_all_bits_read_correctly": None if None in readout else float(np.prod(readout))},
                "exact_check_largest_difference": largest, "parameters": dict(problem["bindings"]["qaoa"]),
                "arms": list(ARMS), "calibration": {"tasks": list(CAL), "ones_in_cal_pattern": list(PATTERN)},
                **measured_first}}


def listed_programs(built: dict, rounds: int) -> list:
    """(label, program, shots) in the order of sending: the calibration tasks, then the bindings in turn."""
    program = {label: braket_program(ops, built["labels"]) for label, ops in built["ops"].items()}
    return ([(label, program[label], CAL_SHOTS) for label in CAL]
            + [(arm, program[arm], SHOTS_PER_TASK) for _ in range(rounds) for arm in ARMS])


def write_native(key: str, built: dict, fig: dict) -> tuple:
    """The gates of the five programs and the figures they were placed with, written once. Returns (name, SHA-256)."""
    name = f"{EXPERIMENT}_{key}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_native.json.gz"
    record = {"experiment": EXPERIMENT, "device": key, "family": built["family"], "labels": built["labels"],
              "measured": built["measured"], "ops": built["ops"], "figures": fig}
    path = hj.write_archive(hj.OUT / "raw" / name, record)
    return name, hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()


def read_native(job: dict) -> dict:
    path = hj.OUT / "raw" / job["native_archive"]
    if hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest() != job["native_sha256"]:
        raise SystemExit(f"{path.name} is not the file the job {job['tag']} was planned with")
    return hj.read_archive(path)


# --------------------------------------------------------------------------- counts, calibration, analysis


def logical_counts(task: dict, physical: list) -> dict:
    """A task's counts as strings of the logical bits, qubit 0 last, read from the qubits the task measured."""
    measured = task.get("measured_qubits")
    if measured is None or not set(physical) <= set(measured) or len(set(measured)) != len(measured):
        raise SystemExit(f"task {task['index']} did not measure the planned qubits {physical} (measured: {measured}): "
                         "its counts are not read")
    place = [measured.index(q) for q in physical]
    out: Counter = Counter()
    for stored, count in task["counts"].items():
        if len(stored) != len(measured):
            raise SystemExit(f"task {task['index']} returned strings of another length than the qubits it measured")
        bits = stored[::-1]                                  # the archive writes the provider's strings reversed
        out["".join(bits[place[k]] for k in range(len(physical) - 1, -1, -1))] += count
    return dict(out)


def calibration(counts: dict, n: int) -> dict:
    """Readout errors of each logical bit from the two calibration tasks, and the check of the order of the bits."""
    shots = {label: sum(c.values()) for label, c in counts.items()}
    ones = {label: [sum(c for bits, c in counts[label].items() if bits[::-1][k] == "1") / shots[label] for k in range(n)]
            for label in CAL}
    in_one = lambda label, k: (k in PATTERN) == (label == "cal_pattern")  # noqa: E731
    p10, p01, as_prepared = [], [], []
    for k in range(n):
        zero, one = (next(label for label in CAL if in_one(label, k) == value) for value in (False, True))
        p10.append(ones[zero][k])
        p01.append(1.0 - ones[one][k])
        as_prepared += [1.0 - ones[zero][k], ones[one][k]]
    return {"shots": shots, "p_read1_given0": p10, "p_read0_given1": p01,
            "mean_assignment_error": float(np.mean(p10 + p01)),
            "p_all_bits_read_correctly": float(np.prod([1.0 - (a + b) / 2 for a, b in zip(p10, p01)])),
            "lowest_share_of_the_prepared_value": float(min(as_prepared)), "passes": bool(min(as_prepared) > 0.5)}


def analyse_tasks(problem: dict, job: dict, tasks: list, seed: int) -> dict:
    """The planned test and what is reported with it, from the counts of the completed tasks of one job."""
    n, feasible, physical = problem["n"], problem["masks"]["feasible"], job["physical"]
    done = [task for task in tasks if task.get("counts") is not None]
    read = {task["index"]: logical_counts(task, physical) for task in done}
    cal = {task["label"]: read[task["index"]] for task in done if task["label"] in CAL}
    if set(cal) != set(CAL):
        raise SystemExit("a calibration task has no counts: the job is not analysed")
    check = calibration(cal, n)
    if not check["passes"]:
        raise SystemExit(f"the calibration tasks did not show the prepared bits (lowest share "
                         f"{check['lowest_share_of_the_prepared_value']:.3f}): the main tasks are not read")
    pooled, per_task = {arm: Counter() for arm in ARMS}, []
    for task in done:
        if task["label"] in ARMS:
            pooled[task["label"]].update(read[task["index"]])
            per_task.append({"index": task["index"], "label": task["label"], "shots": sum(read[task["index"]].values()),
                             "constraint_satisfying": int(e14.counts_vector(read[task["index"]], n)[feasible].sum())})
    if not all(pooled.values()):
        raise SystemExit("a binding has no completed task: nothing to test")
    arms = {arm: e14.qaoa_arm(problem, dict(pooled[arm]), problem["ideal"][arm]) for arm in ARMS}
    tests = e14.qaoa_tests(problem, arms, seed)
    p = tests["feasible_qaoa_vs_pooled_null_fisher_p"]
    return {"test": {"hypothesis": "P(constraint-satisfying | qaoa) > P(constraint-satisfying | pooled nulls)",
                     "method": "one-sided Fisher exact test", "p": p, "alpha": ALPHA, "rejects": bool(p <= ALPHA)},
            "arms": arms, "tests": tests, "tasks": per_task, "measured_readout": check}


def earlier_rounds() -> dict:
    """The stored figures of rounds 2A, 4 and 12, for the side-by-side report. No test uses them."""
    import glob

    out = {}
    round_2a = json.loads((hj.RESULTS / "e14_ibm_hardware_controls_qaoa.json").read_text())
    out["round 2A"] = {"device": round_2a["backend"], "two_qubit_gates": round_2a["qaoa"]["two_qubit_gates"],
                       "kept_share": round_2a["qaoa"]["tests"]["retained_fraction_of_feasible_excess"]}
    for name, pattern in (("round 4", "e26_hardware_qaoa_replication_ibm_kingston_*.json"),
                          ("round 12", "e37_ionq_matched_null_ionq-forte-enterprise-1_*.json")):
        found = glob.glob(str(hj.RESULTS / pattern))
        if len(found) == 1:
            stored = json.loads(open(found[0]).read())
            out[name] = ({"device": stored["execution"], "two_qubit_gates": stored["circuit"]["two_qubit_gates"],
                          "kept_share": stored["tests"]["retained_fraction_of_feasible_excess"]} if name == "round 4" else
                         {"device": stored["job"]["device_name"], "two_qubit_gates": stored["gates"]["zz"],
                          "kept_share": stored["kept_share_of_ideal_excess"]})
    return out


def report(title: str, result: dict) -> None:
    test, kept = result["test"], result["tests"]["retained_fraction_of_feasible_excess"]
    print(title)
    for arm in ARMS:
        f = result["arms"][arm]["feasible"]
        print(f"  {arm}: {f['count']} constraint-satisfying of {result['arms'][arm]['shots']:,} shots "
              f"(rate {f['rate']:.5f}, 95% interval {f['ci95'][0]:.5f} to {f['ci95'][1]:.5f}; ideal {f['ideal_rate']:.5f})")
    print(f"  {test['method']} against the pooled nulls: p = {test['p']:.3g}; rejects at alpha {test['alpha']}: "
          f"{test['rejects']}")
    print(f"  kept share of the ideal excess: {kept['estimate']:.3f} (95% interval {kept['ci95'][0]:.3f} to "
          f"{kept['ci95'][1]:.3f}); nulls differ: p = {result['tests']['nulls_differ_fisher_p']:.3g}; pooled null "
          f"against the uniform rate: p = {result['tests']['pooled_null_feasible']['p_vs_uniform']:.3g}")
    ro = result["measured_readout"]
    print(f"  readout, measured: mean error {ro['mean_assignment_error']:.4f}; all {len(ro['p_read1_given0'])} bits read "
          f"correctly with probability {ro['p_all_bits_read_correctly']:.3f}")


# --------------------------------------------------------------------------- amendment 2: the screen


def colours(fig: dict) -> dict:
    """Two colours so that connected qubits differ: the parity of the distance from the lowest label of each part."""
    pairs = [tuple(int(x) for x in name.split("-")) for name in fig["connections"]]
    near = defaultdict(set)
    for a, b in pairs:
        near[a].add(b)
        near[b].add(a)
    colour = {}
    for start in sorted({int(q) for q in fig["qubits"]} | set(near)):
        if start in colour:
            continue
        colour[start], queue = 0, [start]
        for q in queue:
            for other in sorted(near[q] - set(colour)):
                colour[other] = 1 - colour[q]
                queue.append(other)
    if any(colour[a] == colour[b] for a, b in pairs):
        raise SystemExit(f"{fig['name']}: its connections cannot be coloured with two colours; no screen is sent")
    return colour


def screen_programs(fig: dict, family: str) -> tuple:
    """The screen: (qubits with an allowed connection, {task: qubits prepared in 1}, [(task, program, shots)])."""
    qubits, colour = sorted({q for pair in good_connections(fig) for q in pair}), colours(fig)
    ones = {"screen_zeros": [], "screen_ones": qubits, "screen_even": [q for q in qubits if colour[q] == 0],
            "screen_odd": [q for q in qubits if colour[q] == 1]}
    place = {q: k for k, q in enumerate(qubits)}
    every = list(range(len(qubits)))
    ops = {label: calibration_ops(every, {place[q] for q in ones[label]}, family) for label in SCREEN}
    return qubits, ones, [(label, braket_program(ops[label], qubits), CAL_SHOTS) for label in SCREEN]


def send_screen(key: str, opened: tuple, family: str, fig: dict | None = None) -> dict:
    """The four screen tasks of a device, as a job of the manifest."""
    fig = fig or figures(opened[1])
    qubits, ones, programs = screen_programs(fig, family)
    facts = {"kind": SCREEN_KIND, "family": family, "qubits": qubits, "ones": ones,
             "listed_readout": [(fig["qubits"].get(str(q)) or {}).get("readout") for q in qubits],
             "figures_updated": fig["figures_updated"], "figures_read_utc": fig["read_utc"]}
    return bj.submit(EXPERIMENT, __file__, key, opened, programs, facts, again=True)


def screen_shares(job: dict, tasks: list) -> dict:
    """{qubit: {task: share of the shots in which the qubit showed the value it was prepared in}}."""
    done = {task["label"]: task for task in tasks if task.get("counts") is not None}
    if set(done) != set(SCREEN):
        raise SystemExit(f"the screen {job['tag']} does not have its four tasks with counts: it is not used")
    shares = {q: {} for q in job["qubits"]}
    for label in SCREEN:
        counts = logical_counts(done[label], job["qubits"])
        shots, prepared = sum(counts.values()), set(job["ones"][label])
        for k, q in enumerate(job["qubits"]):
            ones = sum(c for bits, c in counts.items() if bits[-1 - k] == "1") / shots
            shares[q][label] = ones if q in prepared else 1.0 - ones
    return shares


def latest_screen(key: str, service: str) -> tuple:
    """(job, shares) of the newest archived screen of a device."""
    screens = [job for job in bj.jobs_of(hj.load_manifest(EXPERIMENT)) if job["service"] == service
               and job["device"] == key and job.get("kind") == SCREEN_KIND and job.get("archive")]
    if not screens:
        raise SystemExit(f"not submitted: a further job on {key} is placed from a screen. Send one with --screen and "
                         "archive it with --collect")
    return screens[-1], screen_shares(screens[-1], hj.read_archive(hj.OUT / "raw" / screens[-1]["archive"])["tasks"])


def with_screen(fig: dict, job: dict, shares: dict) -> dict:
    """The figures a further job is placed with: a qubit below the floor has no connection that counts."""
    last = max(calendar.timegm(time.strptime(task["created_utc"], "%Y-%m-%dT%H:%M:%SZ")) for task in job["tasks"])
    minutes = (time.time() - last) / 60.0
    if minutes > SCREEN_MINUTES:
        raise SystemExit(f"not submitted: the screen {job['tag']} is {minutes:.0f} minutes old and a job is planned "
                         f"within {SCREEN_MINUTES} minutes of its screen. Send a new screen")
    lowest, sizes = {q: min(by_task.values()) for q, by_task in shares.items()}, {}
    for floor in FLOORS:
        kept = {name: f if all(lowest.get(int(q), 0.0) >= floor for q in name.split("-")) else None
                for name, f in fig["connections"].items()}
        tried = {**fig, "connections": kept}
        sizes[str(floor)] = len(region(tried)) if good_connections(tried) else 0
        if sizes[str(floor)] == REGION:
            measured = {q: {"screen_lowest": lowest[q], "screen_mean": float(np.mean(list(shares[q].values())))}
                        for q in shares}
            return {**tried, "connections_listed": fig["connections"],
                    "qubits": {q: {**entry, **measured.get(int(q), {})} for q, entry in fig["qubits"].items()},
                    "screen": {"tag": job["tag"], "floor": floor, "region_size_by_floor": sizes,
                               "qubits_screened": len(shares),
                               "qubits_at_or_above_the_floor": sum(score >= floor for score in lowest.values()),
                               "minutes_after_the_last_screen_task": round(minutes, 1)}}
    raise SystemExit(f"not submitted: the screen {job['tag']} leaves no region of {REGION} qubits at a floor of "
                     f"{FLOORS[-1]} (sizes by floor: {sizes}). No job is planned")


def screen_result(job: dict, record: dict) -> None:
    """What a screen measured, next to the listed readout figures. It is no test."""
    shares = screen_shares(job, record["tasks"])
    lowest = {q: min(by_task.values()) for q, by_task in shares.items()}
    above = {str(floor): sum(score >= floor for score in lowest.values()) for floor in FLOORS}
    print(f"{job['device_name']}, screen {job['tag']}: {len(shares)} qubits; with a lowest share of the prepared value "
          f"at or above a floor: {above}")
    hj.save_result(f"{STEM}_{job['tag']}", {
        "design": DESIGN, "execution": f"{job['device_name']} through Amazon Braket, verbatim native gates",
        "test": None, "verdict": "a screen of the readout, from which a further job is placed: no test is made",
        "screen": {"shots_per_task": CAL_SHOTS, "prepared_in_1": {label: len(job["ones"][label]) for label in SCREEN},
                   "figures_updated": job["figures_updated"], "figures_read_utc": job["figures_read_utc"],
                   "qubits_at_or_above_a_floor": above,
                   "qubits": [{"qubit": q, "listed_readout_fidelity": listed, **shares[q],
                               "lowest_share_of_the_prepared_value": lowest[q]}
                              for q, listed in zip(job["qubits"], job["listed_readout"])]},
        **bj.job_summary(EXPERIMENT, job, __file__)})


# --------------------------------------------------------------------------- --plan


def chances(problem: dict, shots: int) -> dict:
    """The chance that the test rejects, by kept share, with the nulls at the uniform rate."""
    uniform = float(problem["masks"]["feasible"].mean())
    ideal = float(problem["ideal"]["qaoa"][problem["masks"]["feasible"]].sum())
    return {str(share): hj.fisher_power(shots, uniform + share * (ideal - uniform), 2 * shots, uniform, ALPHA)
            for share in KEPT_SHARES}


def plan() -> None:
    from core import braket_session as bs

    problem = e14.qaoa_problem()
    shots = ROUNDS * SHOTS_PER_TASK
    print("E39, the test of rounds 2A and 4 on superconducting devices of two further vendors: one job a device")
    print(f"  per device: {len(CAL)} calibration tasks of {CAL_SHOTS:,} shots, then {ROUNDS * len(ARMS)} tasks of "
          f"{SHOTS_PER_TASK:,} shots ({shots:,} for each binding)")
    for key in DEVICES:
        device = bs.DEVICES[key]
        cost = (len(CAL) * bs.submit_cost(1, CAL_SHOTS, device.usd_per_shot)
                + ROUNDS * len(ARMS) * bs.submit_cost(1, SHOTS_PER_TASK, device.usd_per_shot))
        print(f"  {key}: USD {cost:.2f} at the price of the platform's table (USD {device.usd_per_shot} a shot); ledger "
              f"USD {bj.spent(key):.2f} of USD {bj.LIMIT_USD:.2f}")
        print(f"    a further job on it (amendment 2) follows a screen of {len(SCREEN)} tasks of {CAL_SHOTS:,} shots: "
              f"USD {len(SCREEN) * bs.submit_cost(1, CAL_SHOTS, device.usd_per_shot):.2f}")
    print(f"Test: one-sided Fisher exact, {shots:,} shots of the trained binding against {2 * shots:,} of the nulls, "
          f"alpha {ALPHA}.")
    for share, chance in chances(problem, shots).items():
        print(f"  kept share {share}: chance to reject {chance:.3f}")


# --------------------------------------------------------------------------- stand-in and --dry-run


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
    """The helper's stand-in, with the qubit labels a device returns next to its counts."""

    def __init__(self, *args, measured, **kwargs):
        super().__init__(*args, **kwargs)
        self._measured = measured

    def run(self, program, shots: int, **options):
        task = super().run(program, shots, **options)
        labels, plain = self._measured(len(self.tasks) - 1), task.result()
        task.result = lambda: SimpleNamespace(measurement_counts=plain.measurement_counts, task_metadata=None,
                                              measured_qubits=labels)
        return task


def stand_in(built: dict, order: list, noise: float | None) -> StandIn:
    """A stand-in that samples the exact output of each program and reports the qubits a device would measure."""
    n, physical = len(built["measured"]), [built["labels"][q] for q in built["measured"]]
    exact = {label: exact_output(ops, built["measured"]) for label, ops in built["ops"].items()}
    used = {label: sorted({built["labels"][q] for _, qubits, _ in ops for q in qubits}) for label, ops in built["ops"].items()}

    def counts(program, shots: int, index: int) -> dict:
        label = order[index]
        rng = np.random.default_rng(point_seed(39, 2, index))
        drawn = rng.choice(len(exact[label]), size=shots, p=exact[label] / exact[label].sum())
        if noise:
            lost = rng.random(shots) < noise
            drawn = np.where(lost, rng.integers(0, 2 ** n, shots), drawn)
        out: Counter = Counter()
        for value in drawn.tolist():
            bit = {physical[k]: (value >> k) & 1 for k in range(n)}
            out["".join(str(bit.get(q, 0)) for q in used[label])] += 1      # the provider's order: lowest label first
        return dict(out)

    return StandIn("local stand-in", 0.001, counts, measured=lambda index: used[order[index]])


def stand_in_screen(key: str, fig: dict, family: str) -> dict:
    """Amendment 2 against a stand-in: a screen with made-up readout errors, then the figures a job is placed with."""
    good = good_connections(fig)
    qubits, ones, _ = screen_programs(fig, family)
    bad = set(max(good, key=lambda pair: (good[pair], -pair[0], -pair[1])))      # where the region would start
    fair = [q for q in qubits if q not in bad][::3]
    flip = np.array([0.45 if q in bad else 0.06 if q in fair else 0.01 for q in qubits])

    def counts(program, shots: int, index: int) -> dict:
        prepared = np.array([q in ones[SCREEN[index]] for q in qubits])
        read = prepared ^ (np.random.default_rng(point_seed(39, 3, index)).random((shots, len(qubits))) < flip)
        return dict(Counter("".join("1" if bit else "0" for bit in row) for row in read))    # lowest label first

    device = StandIn("local stand-in", 0.001, counts, measured=lambda index: qubits)
    send_screen(key, (None, device), family, fig=fig)
    bj.collect(EXPERIMENT, lambda _key: (None, device))
    placed = with_screen(fig, *latest_screen(key, device.service))
    assert placed["screen"]["floor"] == FLOORS[1] and not bad & set(region(placed)), placed["screen"]
    return placed


def dry_run(args) -> None:
    started = time.time()
    problem = e14.qaoa_problem()
    rounds, results = QUICK_ROUNDS if args.quick else ROUNDS, {}
    real_out = hj.OUT
    hj.OUT = Path(tempfile.mkdtemp(prefix="e39_dryrun_"))
    try:
        for number, (name, family, screened) in enumerate((("prx", "prx", False), ("rx", "rx", False),
                                                           ("rx_screened", "rx", True))):
            key, fig = f"local-{name}", stand_in_figures(family, rows=5 if screened else 4)
            if screened:
                fig = stand_in_screen(key, fig, family)
            built = prepare(problem, fig, family)
            listed = listed_programs(built, rounds)
            device = stand_in(built, [label for label, _, _ in listed], args.noise)
            job = send(key, (None, device), built=built, fig=fig, listed=listed, again=screened)
            states = [task["state"] for task in job["tasks"]]
            assert states == ["CREATED"] * len(CAL) + ["PLANNED"] * (len(listed) - len(CAL)), states
            job = send(key, (None, device), rounds=rounds)
            assert all(task["state"] == "CREATED" for task in job["tasks"]) and len(device.tasks) == len(listed)
            bj.collect(EXPERIMENT, lambda _key, device=device: (None, device))
            job = next(j for j in bj.jobs_of(hj.load_manifest(EXPERIMENT))
                       if j["device"] == key and j["kind"] == MAIN_KIND)
            record = hj.read_archive(hj.OUT / "raw" / job["archive"])
            assert job["physical"] != sorted(job["physical"]) or len(job["qubits_used"]) > len(job["physical"]), \
                "the stand-in does not exercise the order of the measured qubits"
            result = analyse_tasks(problem, job, record["tasks"], point_seed(39, 1, number))
            report(f"dry run, native gates {family}{', placed from a screen' if screened else ''}: "
                   f"{job['two_qubit_gates']} two-qubit gates, {job['pulses']} pulses, qubits {job['physical']}",
                   result)
            results[name] = {"circuit": {k: job[k] for k in ("family", "transpiler_seed", "region", "physical",
                                                           "qubits_used", "two_qubit_gates", "pulses", "depth",
                                                           "listed", "exact_check_largest_difference")
                                         + (("screen",) if screened else ())}, **result}
    finally:
        hj.OUT = real_out
    execution = ("three local stand-ins, one for each family of native gates and one placed from a screen; the exact "
                 "output of each native program sampled with a seed"
                 + (f", {args.noise} of the shots replaced by uniform strings" if args.noise else ""))
    hj.save_result(hj.dry_run_name(STEM, args), {
        "design": DESIGN, "execution": execution,
        "note": "dry run: it validates the pipeline and the analysis and carries no information about a device",
        "verdict": "dry run, no verdict", "rounds": rounds, "shots_per_task": SHOTS_PER_TASK,
        "calibration_shots": CAL_SHOTS, "by_family": results, "earlier_rounds": earlier_rounds(),
        "wall_s": round(time.time() - started, 1)})


# --------------------------------------------------------------------------- the device


def send(key: str, opened: tuple, built: dict | None = None, fig: dict | None = None, listed: list | None = None,
         rounds: int = ROUNDS, again: bool = False) -> dict:
    """First call for a device: plan the job and send the calibration tasks. Second call: check them, send the rest."""
    access, device = opened
    service = getattr(device, "service", "braket")
    mine = [job for job in bj.jobs_of(hj.load_manifest(EXPERIMENT)) if job["service"] == service and job["device"] == key]
    job = next((j for j in mine if any(task["state"] in bj.NOT_SENT for task in j["tasks"])), None)
    if job is None:
        earlier = sum(j.get("kind") == MAIN_KIND for j in mine)
        if earlier and not again:
            raise SystemExit(f"not submitted: {EXPERIMENT} has a job on {key}. A further one needs --again and "
                             "a screen")
        if earlier > 1:
            raise SystemExit(f"not submitted: {key} has two jobs of {EXPERIMENT}. The plan sends no third")
        problem = e14.qaoa_problem()
        if built is None:
            fig = figures(device)
            if again:
                fig = with_screen(fig, *latest_screen(key, service))
            built = prepare(problem, fig, DEVICES[key])
            listed = listed_programs(built, rounds)
        name, digest = write_native(key, built, fig)
        facts = {"kind": MAIN_KIND, **built["facts"], "native_archive": name, "native_sha256": digest}
        placed_from = f"; screen {fig['screen']['tag']}, floor {fig['screen']['floor']}" if "screen" in fig else ""
        print(f"{fig['name']}: seed {facts['transpiler_seed']}, {facts['two_qubit_gates']} two-qubit gates, "
              f"{facts['pulses']} pulses on qubits {facts['physical']}; listed: no two-qubit error with probability "
              f"{facts['listed']['p_no_two_qubit_error']:.3f}{placed_from}", flush=True)
        try:
            bj.submit(EXPERIMENT, __file__, key, (access, HeldBack(device, len(CAL))), listed, facts, again=again)
        except SystemExit as stop:
            if "was refused" not in str(stop):
                raise
        job = next(j for j in bj.jobs_of(hj.load_manifest(EXPERIMENT)) if j["service"] == service and j["device"] == key
                   and j.get("native_archive") == name)
        print(f"job {job['tag']}: the calibration tasks are sent; the main tasks wait for their check", flush=True)
        return job
    native = read_native(job)
    handles = [bj._handle(access, device, task) for task in job["tasks"] if task["label"] in CAL]
    states = [str(handle.state()) for handle in handles]
    if states != ["COMPLETED"] * len(CAL):
        raise SystemExit(f"not continued: the calibration tasks of the job {job['tag']} are {states}")
    counts = {}
    for label, handle in zip(CAL, handles):
        result = handle.result()
        task = {"index": label, "counts": bj.as_qiskit(result.measurement_counts),
                "measured_qubits": None if result.measured_qubits is None else list(result.measured_qubits)}
        counts[label] = logical_counts(task, job["physical"])
    check = calibration(counts, len(job["physical"]))
    print(f"calibration tasks of the job {job['tag']}: lowest share of a prepared value "
          f"{check['lowest_share_of_the_prepared_value']:.3f}; mean readout error {check['mean_assignment_error']:.4f}",
          flush=True)
    if not check["passes"]:
        raise SystemExit("not continued: a bit did not show its prepared value in more than half of the shots. "
                         "Close the job with --close")
    built = {"family": native["family"], "ops": native["ops"], "labels": native["labels"], "measured": native["measured"]}
    return bj.submit(EXPERIMENT, __file__, key, opened, listed_programs(built, rounds), {})


def device_key() -> str:
    key = os.environ.get("QFPO_BRAKET_DEVICE")
    if key not in DEVICES:
        raise SystemExit(f"not submitted: set QFPO_BRAKET_DEVICE to one of {', '.join(DEVICES)}")
    hj.e20.require_committed_code()
    return key


def submit(args) -> None:
    key = device_key()
    send(key, bj.open_device(key), again=args.again)


def screen() -> None:
    key = device_key()
    jobs = sum(job["service"] == "braket" and job["device"] == key and job.get("kind") == MAIN_KIND
               for job in bj.jobs_of(hj.load_manifest(EXPERIMENT)))
    if jobs != 1:
        raise SystemExit(f"not submitted: a screen comes before the second job on a device, and {key} has {jobs} jobs")
    send_screen(key, bj.open_device(key), DEVICES[key])


def failed_check(problem: dict, job: dict, tasks: list) -> dict | None:
    """Amendment 1: the calibration figures of a job whose calibration tasks did not pass the check, else None."""
    cal = {task["label"]: logical_counts(task, job["physical"]) for task in tasks
           if task["label"] in CAL and task.get("counts") is not None}
    if set(cal) != set(CAL):
        return None
    check = calibration(cal, problem["n"])
    return None if check["passes"] else check


def analyse() -> None:
    problem = None
    for job, record in bj.to_analyse(EXPERIMENT, STEM):
        if job.get("kind") == SCREEN_KIND:
            screen_result(job, record)
            continue
        problem = problem or e14.qaoa_problem()
        names = ("family", "transpiler_seed", "region", "physical", "qubits_used", "two_qubit_gates", "pulses", "depth",
                 "figures_updated", "figures_read_utc", "listed", "exact_check_largest_difference", "parameters",
                 "native_archive", "native_sha256") + (("screen",) if "screen" in job else ())
        circuit = {name: job[name] for name in names}
        execution = f"{job['device_name']} through Amazon Braket, verbatim native gates"
        check = failed_check(problem, job, record["tasks"])
        if check is not None:
            print(f"{job['device_name']}, job {job['tag']}: the calibration tasks did not pass the check (lowest share "
                  f"of a prepared value {check['lowest_share_of_the_prepared_value']:.3f}, mean readout error "
                  f"{check['mean_assignment_error']:.4f}); the main tasks were not sent and no test is made")
            hj.save_result(f"{STEM}_{job['tag']}", {
                "design": DESIGN, "execution": execution, "circuit": circuit, "test": None,
                "verdict": "the calibration tasks did not pass the check of the plan: the main tasks were not sent "
                           "and no test was made",
                "measured_readout": check, "earlier_rounds": earlier_rounds(), **bj.job_summary(EXPERIMENT, job, __file__)})
            continue
        result = analyse_tasks(problem, job, record["tasks"], point_seed(39, 1, list(DEVICES).index(job["device"])))
        report(f"{job['device_name']}, job {job['tag']}", result)
        hj.save_result(f"{STEM}_{job['tag']}", {
            "design": DESIGN, "execution": execution, "circuit": circuit,
            **result, "earlier_rounds": earlier_rounds(), **bj.job_summary(EXPERIMENT, job, __file__)})


def main() -> None:
    args = hj.parse(hj.parser(__doc__, {"close": "as --collect, for a job whose remaining tasks will not be sent",
                                        "screen": "amendment 2: send the screen that a further job is placed from"}))
    if args.plan:
        plan()
    elif args.dry_run:
        dry_run(args)
    elif args.status:
        bj.status(EXPERIMENT, bj.open_device)
    elif args.submit:
        submit(args)
    elif args.screen:
        screen()
    elif args.collect or args.close:
        bj.collect(EXPERIMENT, bj.open_device, close=args.close)
    else:
        analyse()


if __name__ == "__main__":
    main()
