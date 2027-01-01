"""E37 (paper: P2 and P3): the matched-null test of hardware rounds 2A and 4 on a trapped-ion device.

State when this text was last changed: the plan with its step 0 and its amendments; no task had been sent.
A paid task needs this file committed and pushed first.

Question
    Rounds 2A and 4 ran one 18-qubit QAOA circuit of depth 1 on two superconducting devices. After routing
    it had 214 two-qubit gates, and the devices kept 20% and 40% of the ideal excess of
    constraint-satisfying samples over the nulls. What share does a device keep that needs no routing?

Devices
    IonQ Forte 1 (P2), then IonQ Forte Enterprise 1 (P3), through Amazon Braket, with the platform's session
    and price check (core/braket_session.py) and the helper braket_jobs.py.

Circuit
    The circuit of e14.qaoa_problem(), built by the platform's build_qaoa_circuit, written here in the
    device's native gates and sent as a verbatim program, so that the device runs the gates as written:
      one GPi2 pulse per qubit prepares the equal superposition;
      each of the 45 cost terms is one ZZ gate at its own angle (0.156, 0.312 or 0.331 rad);
      the single-qubit Z rotations are carried in the phases of the later pulses and need no gate;
      two GPi2 pulses per qubit make the mixer.
    That is 45 two-qubit gates and 54 single-qubit pulses. Twelve qubits (4 to 15) get a sign flip, an X
    before and after the cost layer, which makes every ZZ angle positive: the X before the layer does
    nothing to the starting state, and the X after it is part of the mixer pulses, so the strings read
    from the device are those of rounds 2A and 4. native_check() compares the exact output of the program
    with the stored ideal distribution in three ways (Qiskit, the vendor's gate classes, the Braket local
    simulator) and stops at a difference above 1e-10.

Bindings (an amendment: the plan in the paper named the two nulls of rounds 2A and 4)
    trained: gamma*, beta*.    null: gamma*, beta = 0 (the stored arm null_beta).
    The other null of rounds 2A and 4 (gamma = 0, beta*) is not run. On this device a ZZ gate at angle 0 is
    no gate, so that binding would not pass through the two-qubit gates of the trained circuit. The null
    with beta = 0 runs the same 45 ZZ gates at the same angles and the same number of pulses; only the
    phases of the two mixer pulses differ.
    Why verbatim: the vendor's compiler removes gates that cancel. A null sent as abstract gates would
    run a shorter circuit than the trained binding and would not be a matched null.

Tasks
    24 tasks of 100 shots, 12 for each binding, sent in the fixed order trained, null, trained, null, ...
    At the listed price that is 24 x 0.30 + 2,400 x 0.08 = 199.20 dollars; the limit is 200 dollars a device.
    No error mitigation (the device offers none below 2,500 shots a task). No readout calibration tasks: the
    two of round 2A would cost 16.60 dollars at the smallest size, and the test does not need them.
    A task that fails is not sent again; the test uses the shots that exist.

Primary test (as rounds 2A and 4)
    H1: P(constraint-satisfying | trained) > P(constraint-satisfying | null). One-sided Fisher exact test on
    the counts of the two bindings, alpha = 0.01.
    Reported with it: both rates with exact 95% intervals; the kept share of the ideal excess with a
    bootstrap interval; the null rate against the uniform rate (exact binomial test); the counts per task.
    Reading. A rejection says that the trained circuit left a signal on this device. No rejection does not
    say that the device keeps less than the superconducting ones: the interval of the kept share says what
    the data allow.

Step 0, without device time (--step0)
    What share can be expected, and can 2,400 shots decide? The model: after each ZZ gate a two-qubit
    depolarising error, after each pulse a single-qubit one, and each measured bit flipped with the same
    probability in both directions. Under this model both the null and the kept share have a closed
    structure: the null stays uniform, and the rate of the trained binding is a sum over the number of
    errors. The script estimates the mean rate for each number of two-qubit errors (0 to 12) from random
    error patterns, each simulated exactly, and then evaluates any error probability without a new
    simulation. A second scenario adds dephasing of idle qubits from the published T2, with the gates run
    one after another.
    The error probabilities come from the figures the service publishes for the device. They are read in
    two ways: as the share of error-free gates, and as average gate fidelities of a depolarising error
    (the less favourable reading). What the model leaves out is listed in the result (MODEL_LIMITS).
    Rule, fixed here: a device gets its tasks only if the chance to reject is at least 0.8 with the figures
    the service lists for it on that day, read as average gate fidelities, with gate and readout errors.
    --submit computes this from the stored step 0 and refuses below 0.8.

Amendments (28 December 2026, committed and pushed before the first task)
    1. Order of the devices. The founder chose IonQ Forte Enterprise 1 for the first run; Forte 1 was offline
       on that day. P2 is therefore the run on Forte Enterprise 1, and P3 the unchanged repeat on Forte 1.
    2. The vendor's hosted simulator as a cross-check before the tasks (--vendor-sim), free of charge, with the
       same native program. Its exact mode returns the probabilities of the outcomes it draws: each must agree
       with the stored ideal distribution to the seven decimals the service returns. This checks, on the
       vendor's side, the meaning of the gates and the order of the bits. Its noise models of the two devices
       then give the rate of the trained binding from 10,000 shots, and from it the chance that the planned
       test rejects. Rule: where this result is stored, --submit also refuses a device whose chance under the
       vendor's model is below 0.8, and the founder decides with both figures. The vendor does not document
       its models of these two devices; the local step 0 stays the stated model.
    3. The provider's own limit. The account holds a spending limit of 200 dollars on each device at the
       provider, which refuses a task above it. --submit reads it, shows it next to the ledger and stores it.
    4. What is kept and checked. The archive also holds what the provider returns next to the counts and the
       reason of a task that failed. The analysis stops if a task did not measure qubits 0 to 17 in this
       order. A job whose remaining tasks cannot be sent is closed with --close and analysed as it is.

Usage
    python e37_ionq_matched_null.py --plan        # offline: circuit, cost, ledger, the stored step 0
    python e37_ionq_matched_null.py --step0       # simulation and the devices' published figures (free calls)
    python e37_ionq_matched_null.py --vendor-sim  # the vendor's hosted simulator (free; needs IONQ_API_KEY)
    python e37_ionq_matched_null.py --dry-run [--quick] [--noise P]
                                                  # the whole pipeline against a local stand-in; P: error
                                                  # probability of a ZZ gate; --quick: 2 tasks per binding
    QFPO_BRAKET_DEVICE=ionq-forte-enterprise-1 python e37_ionq_matched_null.py --submit
    python e37_ionq_matched_null.py --status | --collect | --close | --analyse
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import braket_jobs as bj
import hardware_jobs as hj
import numpy as np
from common import RESULTS, point_seed, pool_workers, save
from scipy.stats import binom, binomtest, fisher_exact

e14 = hj.e14

EXPERIMENT = "e37"
STEM = "e37_ionq_matched_null"
ALPHA = 0.01
BINDINGS = {"trained": "qaoa", "null": "null_beta"}      # name here: arm of e14.qaoa_problem()
TASKS_PER_BINDING, SHOTS_PER_TASK = 12, 100
QUICK_TASKS = 2                                          # --dry-run --quick
DEVICES = ("ionq-forte-1", "ionq-forte-enterprise-1")
BOUND = 0.8                                              # smallest chance to reject at which a device gets its tasks
BOOT = 2000
K2_MAX = 12                                              # largest number of two-qubit errors that is simulated
PATTERNS = {(0, 0): 300, (1, 0): 80, (0, 1): 150, (0, 2): 80}   # (pulse errors, idle errors): patterns per stratum
CHUNK = 25
EXACT = 1e-10
VENDOR_MODELS = {"ionq-forte-1": "forte-1", "ionq-forte-enterprise-1": "forte-enterprise-1"}
VENDOR_SHOTS = 10_000                                    # per binding and noise model on the vendor's simulator
VENDOR_ROUNDING = 1e-7                                   # the vendor's service returns seven decimals
DESIGN = __doc__.split("\nUsage\n")[0].strip()
MODEL_LIMITS = ("independent depolarising errors only; the same error for a ZZ gate at a small angle as the published "
                "figure states for the device; no crosstalk and no drift; readout flips independent and equal in both "
                "directions; idle errors only in the scenario that names them, and there with the gates run one after "
                "another, which the service does not state. The vendor writes of its own noise models that they should "
                "not be used to predict whether a system can run a circuit")


# --------------------------------------------------------------------------- the circuit in native gates


def cost_terms(circuit) -> tuple:
    """Per unit of gamma: the Z angle of each qubit and the ZZ angle of each pair, read from the platform's circuit."""
    by_name = {p.name: p for p in circuit.parameters}
    bound = circuit.assign_parameters({by_name["gamma"]: 1.0, by_name["beta"]: 0.0})
    data = [(i.operation.name, [bound.find_bit(q).index for q in i.qubits], [float(x) for x in i.operation.params])
            for i in bound.data]
    linear, pairs, k = {}, [], 0
    while k < len(data):
        name, qubits, params = data[k]
        if name == "cx":
            if data[k + 1][:2] != ("rz", [qubits[1]]) or data[k + 2][:2] != ("cx", qubits):
                raise SystemExit("the cost layer is not built from cx, rz, cx blocks: the native form does not apply")
            pairs.append((qubits[0], qubits[1], data[k + 1][2][0]))
            k += 3
            continue
        if name == "rz":
            linear[qubits[0]] = linear.get(qubits[0], 0.0) + params[0]
        elif name not in ("h", "rx", "measure"):
            raise SystemExit(f"gate {name} is not expected in the circuit")
        k += 1
    return linear, pairs


def sign_flips(pairs: list, gamma: float) -> dict:
    """A sign per qubit that makes every ZZ angle positive; stops if the signs of the pairs allow none."""
    near = {}
    for i, j, w in pairs:
        sign = 1 if w * gamma >= 0 else -1
        near.setdefault(i, []).append((j, sign))
        near.setdefault(j, []).append((i, sign))
    signs = {}
    for start in sorted(near):
        if start in signs:
            continue
        signs[start], stack = 1, [start]
        while stack:
            a = stack.pop()
            for b, sign in near[a]:
                if b not in signs:
                    signs[b] = signs[a] * sign
                    stack.append(b)
                elif signs[b] != signs[a] * sign:
                    raise SystemExit("no sign flip makes every ZZ angle positive: the native form needs another step")
    return signs


def native_ops(n: int, linear: dict, pairs: list, gamma: float, beta: float, signs: dict) -> list:
    """The circuit as native gates [(name, qubits, angle in radians)]; Z rotations are carried in the pulse phases."""
    frame, ops = [0.0] * n, []

    def pulse(q: int, phase: float = 0.0) -> None:
        ops.append(("gpi2", (q,), (phase - frame[q]) % (2 * math.pi)))

    for q in range(n):
        pulse(q, math.pi / 2)                                    # RY(pi/2): |0> to |+>
    for q, w in linear.items():
        frame[q] += signs.get(q, 1) * w * gamma
    for i, j, w in pairs:
        angle = signs.get(i, 1) * signs.get(j, 1) * w * gamma
        if not 0 <= angle <= math.pi / 2:
            raise SystemExit(f"ZZ angle {angle:.4f} on ({i}, {j}) is outside 0 to pi/2")
        ops.append(("zz", (i, j), angle))
    for q in range(n):
        # RX(t) = RZ(pi/2) SX RZ(t + pi) SX RZ(pi/2); a flipped qubit gets the X of its flip as t + pi
        frame[q] += math.pi / 2
        pulse(q)
        frame[q] += 2 * beta + (math.pi if signs.get(q, 1) < 0 else 0.0) + math.pi
        pulse(q)
    return ops


def braket_program(ops: list):
    """The native gates as one verbatim box: the device runs them as written."""
    from braket.circuits import Circuit

    inner = Circuit()
    for name, qubits, angle in ops:
        getattr(inner, name)(*qubits, angle)
    return Circuit().add_verbatim_box(inner)


def qiskit_program(n: int, ops: list, errors: dict | None = None):
    """The same gates in Qiskit, with Pauli errors after chosen gates: {gate index: [(qubit, Pauli)]}."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import RGate

    qc = QuantumCircuit(n)
    for k, (name, qubits, angle) in enumerate(ops):
        if name == "gpi2":
            qc.append(RGate(math.pi / 2, angle), [qubits[0]])    # R(pi/2, phi) is GPi2(phi)
        else:
            qc.rzz(angle, *qubits)
        for qubit, pauli in (errors or {}).get(k, ()):
            if pauli != "I":
                getattr(qc, pauli.lower())(qubit)
    return qc


def native(problem: dict) -> dict:
    """The native form of both bindings, with its gate counts."""
    linear, pairs = cost_terms(problem["circuit"])
    signs = sign_flips(pairs, problem["bindings"]["qaoa"]["gamma"])
    ops = {name: native_ops(problem["n"], linear, pairs, problem["bindings"][arm]["gamma"],
                            problem["bindings"][arm]["beta"], signs) for name, arm in BINDINGS.items()}
    shape = {name: [(op[0], op[1]) for op in listed] for name, listed in ops.items()}
    if shape["trained"] != shape["null"] or [op[2] for op in ops["trained"] if op[0] == "zz"] != \
            [op[2] for op in ops["null"] if op[0] == "zz"]:
        raise SystemExit("the two bindings do not run the same gates")
    angles = sorted({round(op[2], 4) for op in ops["trained"] if op[0] == "zz"})
    return {"ops": ops, "flipped_qubits": sorted(q for q, s in signs.items() if s < 0),
            "gates": {"zz": sum(op[0] == "zz" for op in ops["trained"]),
                      "gpi2": sum(op[0] == "gpi2" for op in ops["trained"]), "zz_angles_rad": angles}}


def native_check(problem: dict, built: dict) -> dict:
    """Largest difference between the exact output of the native program and the stored ideal distribution."""
    from qiskit.quantum_info import Statevector

    n, out = problem["n"], {}
    for name, arm in BINDINGS.items():
        ops, ideal = built["ops"][name], problem["ideal"][arm]
        found = {"qiskit": np.abs(Statevector(qiskit_program(n, ops)).data) ** 2,
                 "braket local simulator": bj.exact_probabilities(braket_program(ops))}
        try:
            from qiskit import QuantumCircuit
            from qiskit_ionq import GPI2Gate, ZZGate

            qc = QuantumCircuit(n)
            for gate, qubits, angle in ops:                      # the vendor's classes take turns
                qc.append((GPI2Gate if gate == "gpi2" else ZZGate)(angle / (2 * math.pi)), list(qubits))
            found["vendor gate classes"] = np.abs(Statevector(qc).data) ** 2
        except ImportError:
            pass
        out[name] = {way: float(np.abs(p - ideal).max()) for way, p in found.items()}
        if max(out[name].values()) > EXACT:
            raise SystemExit(f"the native program of the binding {name} differs from the stored ideal distribution: {out[name]}")
    return out


# --------------------------------------------------------------------------- step 0: error patterns


_WORKER: dict = {}


def _start_worker(n: int, ops: list, weights: np.ndarray) -> None:
    from qiskit_aer import AerSimulator

    _WORKER.update(n=n, ops=ops, weights=weights, sim=AerSimulator(method="statevector", max_parallel_threads=1))


def _probabilities(errors: dict) -> np.ndarray:
    """Exact output distribution of the trained program with the given Pauli errors."""
    qc = qiskit_program(_WORKER["n"], _WORKER["ops"], errors)
    qc.save_probabilities()
    return np.asarray(_WORKER["sim"].run(qc).result().data(0)["probabilities"])


def draw_errors(rng, n: int, ops: list, k2: int, pulses: int, idle: int) -> dict:
    """A random pattern: k2 ZZ gates with a two-qubit Pauli, pulses with a Pauli, idle qubits with a Z before the mixer."""
    zz_at = [k for k, op in enumerate(ops) if op[0] == "zz"]
    pulse_at = [k for k, op in enumerate(ops) if op[0] == "gpi2"]
    errors: dict = {}
    for k in rng.choice(zz_at, size=k2, replace=False):
        code = int(rng.integers(1, 16))
        errors.setdefault(int(k), []).extend(zip(ops[k][1], ("IXYZ"[code // 4], "IXYZ"[code % 4])))
    for k in rng.choice(pulse_at, size=pulses, replace=False):
        errors.setdefault(int(k), []).append((ops[k][1][0], "XYZ"[int(rng.integers(3))]))
    for q in rng.choice(n, size=idle, replace=False):
        # a Z after the first pulse passes the diagonal cost layer unchanged: it is a Z before the mixer
        errors.setdefault(int(q), []).append((int(q), "Z"))
    return errors


def _stratum_chunk(task: tuple) -> np.ndarray:
    k2, pulses, idle, chunk, size = task
    rng = np.random.default_rng(point_seed(37, 0, k2, pulses, idle, chunk))
    return np.array([_WORKER["weights"] @ _probabilities(draw_errors(rng, _WORKER["n"], _WORKER["ops"], k2, pulses, idle))
                     for _ in range(size)])


def distance_weights(mask: np.ndarray, n: int) -> np.ndarray:
    """Per string: the number of constraint-satisfying strings at Hamming distance 0, 1 and 2."""
    index, d0 = np.arange(2 ** n), mask.astype(float)
    d1 = sum(d0[index ^ (1 << i)] for i in range(n))
    d2 = sum(d0[index ^ (1 << i) ^ (1 << j)] for i in range(n) for j in range(i + 1, n))
    return np.stack([d0, d1, d2])


def strata(problem: dict, built: dict) -> list:
    """Mean and covariance of (c0, c1, c2) per stratum, c_k = P(a constraint-satisfying string is k bit flips away).

    A stratum is a number of two-qubit errors with (pulse errors, idle errors) from PATTERNS. Seeds are
    point_seed(37, 0, k2, pulse errors, idle errors, chunk).
    """
    n, ops = problem["n"], built["ops"]["trained"]
    if any(ops[q] != ("gpi2", (q,), ops[q][2]) for q in range(n)):
        raise SystemExit("the first pulses are not in qubit order")
    weights = distance_weights(problem["masks"]["feasible"], n)
    tasks, sizes = [], {}
    for k2 in range(K2_MAX + 1):
        for (pulses, idle), patterns in PATTERNS.items():
            size = 1 if (k2, pulses, idle) == (0, 0, 0) else patterns
            sizes[k2, pulses, idle] = size
            tasks += [(k2, pulses, idle, c, min(CHUNK, size - c * CHUNK)) for c in range(math.ceil(size / CHUNK))]
    with ProcessPoolExecutor(max_workers=min(pool_workers(), len(tasks)), initializer=_start_worker,
                             initargs=(n, ops, weights)) as pool:
        parts = list(pool.map(_stratum_chunk, tasks))
    out = []
    for key, size in sizes.items():
        rows = np.concatenate([part for task, part in zip(tasks, parts) if task[:3] == key])
        out.append({"two_qubit_errors": key[0], "pulse_errors": key[1], "idle_errors": key[2], "patterns": size,
                    "mean": rows.mean(axis=0).tolist(),
                    "cov": (np.cov(rows.T) if size > 1 else np.zeros((3, 3))).tolist()})
    return out


def expected(stored: dict, q2: float, q1: float, flip: float, idle: float = 0.0) -> dict:
    """Rate of constraint-satisfying samples of the trained binding under the model, from the stored strata.

    q2, q1: probability of an error after a ZZ gate and after a pulse; flip: of a flipped bit at readout; idle: of a
    Z error on a qubit before the mixer. Patterns that were not simulated count as carrying no signal.
    """
    n, uniform, ideal = stored["qubits"], stored["uniform_rate"], stored["ideal_rate"]
    g2, g1 = stored["gates"]["zz"], stored["gates"]["gpi2"]
    flips = np.array([flip ** k * (1 - flip) ** (n - k) for k in range(3)])
    rate = variance = weight = 0.0
    for s in stored["strata"]:
        w = float(binom.pmf(s["two_qubit_errors"], g2, q2) * binom.pmf(s["pulse_errors"], g1, q1)
                  * binom.pmf(s["idle_errors"], n, idle))
        rate += w * float(flips @ np.array(s["mean"]))
        variance += w * w * float(flips @ np.array(s["cov"]) @ flips) / s["patterns"]
        weight += w
    rate += (1 - weight) * uniform
    return {"rate": rate, "se": math.sqrt(variance), "kept_share": (rate - uniform) / (ideal - uniform),
            "kept_share_se": math.sqrt(variance) / (ideal - uniform), "simulated_weight": weight}


def chance(stored: dict, rate: float, tasks: int = TASKS_PER_BINDING) -> float:
    """Chance that the planned test rejects when the trained binding has this rate and the null the uniform rate."""
    shots = tasks * SHOTS_PER_TASK
    return hj.fisher_power(shots, rate, shots, stored["uniform_rate"], ALPHA)


def readings(figures: dict, gates: dict, n: int) -> dict:
    """Error probabilities from a device's published figures, in the two readings, and its idle error."""
    f1, f2, spam = (figures["fidelity"][name] for name in ("1Q", "2Q", "spam"))
    timing = figures["timing_s"]
    seconds = gates["zz"] * timing["2Q"] + gates["gpi2"] * timing["1Q"]
    return {"error-free share": {"q2": 1 - f2, "q1": 1 - f1, "flip": 1 - spam},
            "average gate fidelity": {"q2": 1.25 * (1 - f2), "q1": 1.5 * (1 - f1), "flip": 1 - spam},
            "idle": (1 - math.exp(-seconds / timing["T2"])) / 2, "circuit_seconds": seconds}


def scenarios(stored: dict, figures: dict) -> list:
    """The rows of step 0 for one device: two readings of the gate figures, and the second with idle dephasing."""
    read = readings(figures, stored["gates"], stored["qubits"])
    rows = []
    for label, reading, idle in (("gate and readout errors, figures as error-free shares", "error-free share", 0.0),
                                 ("gate and readout errors, figures as average gate fidelities", "average gate fidelity", 0.0),
                                 ("the same with idle dephasing", "average gate fidelity", read["idle"])):
        e = expected(stored, idle=idle, **read[reading])
        low = e["rate"] - 1.96 * e["se"]
        rows.append({"scenario": label, **read[reading], "idle": idle, **e, "chance": chance(stored, e["rate"]),
                     "chance_at_lower_end": chance(stored, low)})
    return rows


def largest_error(stored: dict, q1: float, flip: float) -> float:
    """Largest error probability of a ZZ gate at which the chance to reject is still BOUND."""
    low, high = 0.0, 0.5
    for _ in range(30):
        mid = (low + high) / 2
        low, high = (mid, high) if chance(stored, expected(stored, mid, q1, flip)["rate"]) >= BOUND else (low, mid)
    return low


def load_step0() -> dict:
    path = RESULTS / f"{STEM}_step0.json"
    if not path.exists():
        raise SystemExit(f"{path.name} does not exist: run --step0 first")
    return json.loads(path.read_text())


def device_figures(key: str) -> dict:
    """A device's published figures: from the service, else those stored with the last step 0, and it says so."""
    try:
        return bj.published(bj.open_device(key)[1])
    except (SystemExit, ImportError) as exc:
        path = RESULTS / f"{STEM}_step0.json"
        if not path.exists():
            raise
        print(f"{key}: the service was not read ({str(exc)[:90]}); the figures stored with the last step 0 are used")
        return json.loads(path.read_text())["devices"][key]["published"]


def step0() -> None:
    started = time.time()
    problem = e14.qaoa_problem()
    built = native(problem)
    checked = native_check(problem, built)
    feasible = problem["masks"]["feasible"]
    stored = {"qubits": problem["n"], "gates": built["gates"], "flipped_qubits": built["flipped_qubits"],
              "uniform_rate": float(feasible.mean()), "ideal_rate": float(problem["ideal"]["qaoa"][feasible].sum()),
              "strata": strata(problem, built)}
    devices = {}
    for key in DEVICES:
        figures = device_figures(key)
        rows = scenarios(stored, figures)
        read = readings(figures, stored["gates"], stored["qubits"])["average gate fidelity"]
        devices[key] = {"published": figures, "scenarios": rows,
                        "largest_two_qubit_error_for_bound": largest_error(stored, read["q1"], read["flip"]),
                        "passes_rule": bool(rows[1]["chance"] >= BOUND)}
    grid = [round(0.002 * i, 3) for i in range(41)]
    curves = {}
    for key, device in devices.items():
        read = readings(device["published"], stored["gates"], stored["qubits"])
        side = read["average gate fidelity"]
        for name, idle in (("gate and readout errors", 0.0), ("with idle dephasing", read["idle"])):
            points = [expected(stored, q2, side["q1"], side["flip"], idle) for q2 in grid]
            curves[f"{key}: {name}"] = {"kept_share": [p["kept_share"] for p in points],
                                        "chance": [chance(stored, p["rate"]) for p in points]}
    # the vendor's documented simulator model of Forte 1 before September 2025: r1q, r2q of a depolarising channel
    old = expected(stored, 15 / 16 * 0.004949333333333333, 3 / 4 * 0.0002666666666666667, 0.0)
    save(f"{STEM}_step0", {
        "design": DESIGN, "note": "a simulation under a stated model: it carries no measurement of a device",
        "model_limits": MODEL_LIMITS, "alpha": ALPHA, "bound": BOUND,
        "tasks_per_binding": TASKS_PER_BINDING, "shots_per_task": SHOTS_PER_TASK,
        "native_check_largest_difference": checked, **stored, "devices": devices,
        "vendor_simulator_model_forte_1_before_2025_09": {**old, "chance": chance(stored, old["rate"])},
        "curves": {"two_qubit_error": grid, **curves}, "wall_s": round(time.time() - started, 1)})
    report_step0(load_step0())


def report_step0(stored: dict) -> None:
    gates = stored["gates"]
    print(f"Step 0: {gates['zz']} ZZ gates, {gates['gpi2']} pulses, {stored['qubits']} qubits; ideal rate "
          f"{stored['ideal_rate']:.5f}, uniform rate {stored['uniform_rate']:.6f}")
    for row in stored["strata"]:
        if row["pulse_errors"] == row["idle_errors"] == 0 and row["two_qubit_errors"] <= 4:
            kept = (row["mean"][0] - stored["uniform_rate"]) / (stored["ideal_rate"] - stored["uniform_rate"])
            print(f"  {row['two_qubit_errors']} two-qubit errors: kept share {kept:.3f} ({row['patterns']} patterns)")
    for key, device in stored["devices"].items():
        figures = device["published"]
        print(f"{figures['name']} ({figures['status']}), figures of {str(figures['figures_updated'])[:10]}: "
              f"1Q {figures['fidelity']['1Q']}, 2Q {figures['fidelity']['2Q']}, SPAM {figures['fidelity']['spam']}")
        for row in device["scenarios"]:
            print(f"  {row['scenario']}: two-qubit error {row['q2']:.4f}, kept share {row['kept_share']:.3f} "
                  f"(se {row['kept_share_se']:.3f}), chance to reject {row['chance']:.3f} "
                  f"(at the lower end {row['chance_at_lower_end']:.3f}); simulated weight {row['simulated_weight']:.4f}")
        print(f"  chance of {stored['bound']} or more up to a two-qubit error of "
              f"{device['largest_two_qubit_error_for_bound']:.4f}; rule passed: {device['passes_rule']}")
    old = stored["vendor_simulator_model_forte_1_before_2025_09"]
    print(f"For scale, the vendor's simulator model of Forte 1 before September 2025: kept share {old['kept_share']:.3f}, "
          f"chance {old['chance']:.3f}")


# --------------------------------------------------------------------------- the vendor's hosted simulator


def ionq_key() -> str:
    """The key of the vendor's own service, from the environment or the repository's .env. Never printed or stored."""
    if os.environ.get("IONQ_API_KEY"):
        return os.environ["IONQ_API_KEY"]
    env = Path(__file__).resolve().parents[4] / ".env"
    for line in env.read_text().splitlines() if env.exists() else ():
        if line.startswith("IONQ_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no key of the vendor's service (IONQ_API_KEY): nothing was sent or written")


def vendor_circuit(n: int, ops: list):
    """The native program with the vendor's gate classes, which take turns, and a measurement of every qubit."""
    from qiskit import QuantumCircuit
    from qiskit_ionq import GPI2Gate, ZZGate

    qc = QuantumCircuit(n, n)
    for gate, qubits, angle in ops:
        qc.append((GPI2Gate if gate == "gpi2" else ZZGate)(angle / (2 * math.pi)), list(qubits))
    qc.measure(range(n), range(n))
    return qc


def load_vendor_sim() -> dict | None:
    path = RESULTS / f"{STEM}_vendor_sim.json"
    return json.loads(path.read_text()) if path.exists() else None


def vendor_sim() -> None:
    import qiskit_ionq
    from qiskit_ionq import IonQProvider

    started = time.time()
    problem = e14.qaoa_problem()
    built = native(problem)
    native_check(problem, built)
    n = problem["n"]
    key = ionq_key()
    backend = IonQProvider(key).get_backend("ionq_simulator", gateset="native")

    def run(name: str, model: str, seed: int):
        try:
            # the vendor's software kit sends the seed of the noise from the backend's options, not from run()
            backend.set_options(noise_model=model, sampler_seed=seed)
            job = backend.run(vendor_circuit(n, built["ops"][name]), shots=VENDOR_SHOTS, noise_model=model,
                              sampler_seed=seed)
            job.wait_for_final_state(timeout=7200)
            return job
        except Exception as exc:  # noqa: BLE001 - no network, or the service refuses
            raise SystemExit(f"the vendor's simulator did not return the binding {name} under {model} "
                             f"({type(exc).__name__}: {str(exc).replace(key, '<key>')[:200]})") from None

    # the exact mode returns the probabilities of the outcomes it draws: each against the stored ideal distribution
    exact = {}
    for j, (name, arm) in enumerate(BINDINGS.items()):
        job = run(name, "ideal", int(point_seed(37, 3, 0, j) % (2 ** 31 - 1)) + 1)
        probabilities = job.get_probabilities()
        index = np.array([int(str(bits).replace(" ", ""), 2) for bits in probabilities])
        back = np.array(list(probabilities.values()), float)
        exact[name] = {"job_id": job.job_id(), "outcomes_returned": len(back), "probability_returned": float(back.sum()),
                       "largest_difference": float(np.abs(back - problem["ideal"][arm][index]).max())}
        if exact[name]["largest_difference"] > VENDOR_ROUNDING:
            raise SystemExit(f"the vendor's exact simulator differs from the stored ideal distribution for the binding "
                             f"{name}: {exact[name]}")
    devices, each = {}, TASKS_PER_BINDING * SHOTS_PER_TASK
    for i, (device, model) in enumerate(VENDOR_MODELS.items(), start=1):
        runs, tasks = {}, []
        for j, name in enumerate(BINDINGS):
            seed = int(point_seed(37, 3, i, j) % (2 ** 31 - 1)) + 1
            job = run(name, model, seed)
            counts = {str(bits).replace(" ", ""): int(c) for bits, c in job.get_counts().items()}
            path = hj.write_archive(RESULTS / "raw" / f"e37_vendor_sim_{model}_{name}_{job.job_id()}.json.gz",
                                    {"experiment": EXPERIMENT, "service": "the vendor's hosted simulator",
                                     "noise_model": model, "binding": name, "job_id": job.job_id(), "seed": seed,
                                     "bit_order": "qubit 0 is the last character", "counts": counts})
            runs[name] = {"job_id": job.job_id(), "seed": seed, "archive": path.name}
            tasks.append({"index": j, "label": name, "counts": counts})
            print(f"  {model}, {name}: {sum(counts.values()):,} shots returned", flush=True)
        # the analysis of a device job, on the two runs of this noise model
        result = analyse_tasks(problem, tasks)
        trained, null = (result["arms"][name]["feasible"] for name in BINDINGS)
        chances = [hj.fisher_power(each, rate, each, null["rate"], ALPHA) for rate in (trained["rate"], trained["ci95"][0])]
        devices[device] = {"noise_model": model, "runs": runs, **result, "chance": chances[0],
                           "chance_at_lower_end": chances[1], "passes_rule": bool(chances[0] >= BOUND)}
    save(f"{STEM}_vendor_sim", {
        "design": DESIGN, "note": "the vendor's hosted simulator with the vendor's noise models: no measurement of a device",
        "software": {"qiskit_ionq": qiskit_ionq.__version__}, "shots_per_run": VENDOR_SHOTS, "rounding": VENDOR_ROUNDING,
        "alpha": ALPHA, "bound": BOUND,
        "chance_is": f"chance that the planned test rejects with {each} shots of each binding at the two rates of the runs",
        "exact": exact, "devices": devices, "wall_s": round(time.time() - started, 1)})
    report_vendor(load_vendor_sim())


def report_vendor(stored: dict) -> None:
    print(f"The vendor's hosted simulator ({stored['shots_per_run']:,} shots per run):")
    for name, row in stored["exact"].items():
        print(f"  exact mode, binding {name}: {row['outcomes_returned']:,} outcomes returned, largest difference to the "
              f"stored ideal distribution {row['largest_difference']:.1e}")
    for device in stored["devices"].values():
        report(f"  noise model {device['noise_model']}", device)
        print(f"  chance that the planned test rejects: {device['chance']:.3f} (at the lower end of the trained rate "
              f"{device['chance_at_lower_end']:.3f}); rule passed: {device['passes_rule']}")


# --------------------------------------------------------------------------- tasks and analysis


def programs(built: dict, tasks: int) -> list:
    """(label, program, shots) in the order of sending: trained, null, trained, null, ..."""
    return [(name, braket_program(built["ops"][name]), SHOTS_PER_TASK) for _ in range(tasks) for name in BINDINGS]


def analyse_tasks(problem: dict, tasks: list) -> dict:
    """The planned test and what is reported with it, from the counts of the completed tasks."""
    pooled, per_task = {name: Counter() for name in BINDINGS}, []
    feasible, n = problem["masks"]["feasible"], problem["n"]
    for task in tasks:
        if task.get("counts") is None:
            continue
        measured = task.get("measured_qubits")
        if (measured is not None and list(measured) != list(range(n))) or any(len(bits) != n for bits in task["counts"]):
            raise SystemExit(f"task {task['index']} did not measure qubits 0 to {n - 1} in this order "
                             f"(measured: {measured}): its counts are not read")
        pooled[task["label"]].update(task["counts"])
        hits = int(e14.counts_vector(task["counts"], n)[feasible].sum())
        per_task.append({"index": task["index"], "label": task["label"], "shots": sum(task["counts"].values()),
                         "constraint_satisfying": hits})
    if not all(pooled.values()):
        raise SystemExit("a binding has no completed task: nothing to test")
    arms = {name: e14.qaoa_arm(problem, dict(pooled[name]), problem["ideal"][arm]) for name, arm in BINDINGS.items()}
    (k1, n1), (k0, n0) = ((arms[name]["feasible"]["count"], arms[name]["shots"]) for name in ("trained", "null"))
    uniform = float(feasible.mean())
    excess = arms["trained"]["feasible"]["ideal_rate"] - uniform
    rng = np.random.default_rng(point_seed(37, 1))
    boot = (rng.binomial(n1, k1 / n1, BOOT) / n1 - rng.binomial(n0, k0 / n0, BOOT) / n0) / excess
    p = float(fisher_exact([[k1, n1 - k1], [k0, n0 - k0]], alternative="greater").pvalue)
    return {"test": {"hypothesis": "P(constraint-satisfying | trained) > P(constraint-satisfying | null)",
                     "method": "one-sided Fisher exact test", "p": p, "alpha": ALPHA, "rejects": bool(p <= ALPHA)},
            "kept_share_of_ideal_excess": {"estimate": (k1 / n1 - k0 / n0) / excess,
                                           "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])]},
            "null_against_uniform": {"uniform_rate": uniform, "p": float(binomtest(k0, n0, uniform).pvalue)},
            "arms": arms, "tasks": per_task}


def report(title: str, result: dict) -> None:
    test, kept = result["test"], result["kept_share_of_ideal_excess"]
    print(title)
    for name in BINDINGS:
        f = result["arms"][name]["feasible"]
        print(f"  {name}: {f['count']} constraint-satisfying of {result['arms'][name]['shots']:,} shots "
              f"(rate {f['rate']:.5f}, 95% interval {f['ci95'][0]:.5f} to {f['ci95'][1]:.5f}; ideal {f['ideal_rate']:.5f})")
    print(f"  {test['method']}: p = {test['p']:.3g}; rejects at alpha {test['alpha']}: {test['rejects']}")
    print(f"  kept share of the ideal excess: {kept['estimate']:.3f} (95% interval {kept['ci95'][0]:.3f} to "
          f"{kept['ci95'][1]:.3f}); null against the uniform rate: p = {result['null_against_uniform']['p']:.3g}")


# --------------------------------------------------------------------------- --plan


def plan() -> None:
    from core import braket_session as bs

    problem = e14.qaoa_problem()
    built = native(problem)
    checked = native_check(problem, built)
    gates, tasks = built["gates"], 2 * TASKS_PER_BINDING
    print("E37, the matched-null test of rounds 2A and 4 on a trapped-ion device: one job per device")
    print(f"  native program: {gates['zz']} ZZ gates at {gates['zz_angles_rad']} rad, {gates['gpi2']} GPi2 pulses, "
          f"{problem['n']} qubits; sign flip on qubits {built['flipped_qubits']}")
    for name, ways in checked.items():
        print(f"  binding {name}: largest difference to the stored ideal distribution "
              + ", ".join(f"{way} {value:.1e}" for way, value in ways.items()))
    for key in DEVICES:
        device = bs.DEVICES[key]
        cost = bs.submit_cost(tasks, SHOTS_PER_TASK, device.usd_per_shot)
        print(f"  {key}: {tasks} tasks of {SHOTS_PER_TASK} shots = USD {cost:.2f} at the price of the platform's table "
              f"(USD {device.usd_per_shot} a shot); ledger USD {bj.spent(key):.2f} of USD {bj.LIMIT_USD:.2f}")
    print(f"Test: one-sided Fisher exact, {TASKS_PER_BINDING * SHOTS_PER_TASK:,} shots of each binding, alpha {ALPHA}.")
    path = RESULTS / f"{STEM}_step0.json"
    if path.exists():
        report_step0(json.loads(path.read_text()))
    else:
        print("Step 0 has not been run (--step0).")
    vendor = load_vendor_sim()
    if vendor is not None:
        report_vendor(vendor)


# --------------------------------------------------------------------------- --dry-run


def _noisy_counts(n: int, ops: list, shots: int, q2: float, seed: int) -> dict:
    """shots strings of a program whose ZZ gates each fail with probability q2, in Braket's bit order."""
    rng = np.random.default_rng(seed)
    zz_gates = sum(op[0] == "zz" for op in ops)
    counts: Counter = Counter()
    for _ in range(shots):
        p = _probabilities(draw_errors(rng, n, ops, int(rng.binomial(zz_gates, q2)), 0, 0))
        counts[format(int(rng.choice(len(p), p=p / p.sum())), f"0{n}b")[::-1]] += 1
    return dict(counts)


def dry_run(args) -> None:
    started = time.time()
    problem = e14.qaoa_problem()
    built = native(problem)
    checked = native_check(problem, built)
    n, tasks = problem["n"], QUICK_TASKS if args.quick else TASKS_PER_BINDING
    listed = programs(built, tasks)
    exact = {name: bj.exact_probabilities(braket_program(built["ops"][name])) for name in BINDINGS}

    def counts(program, shots: int, index: int) -> dict:
        name = listed[index][0]
        if args.noise:
            _start_worker(n, built["ops"][name], None)
            return _noisy_counts(n, built["ops"][name], shots, args.noise, point_seed(37, 2, index))
        return bj.sampled(exact[name], shots, point_seed(37, 2, index))

    price, real_out = 0.08, hj.OUT
    hj.OUT = Path(tempfile.mkdtemp(prefix="e37_dryrun_"))
    try:
        # rehearsal 1: the stand-in refuses the fourth task; the job is continued and no task is sent twice
        device = bj.LocalDevice("local stand-in", price, counts, fail_at=4)
        try:
            bj.submit(EXPERIMENT, __file__, "local", (None, device), listed, {"kind": "dry run"})
            raise AssertionError("the refusal was not noticed")
        except SystemExit as stop:
            print(f"  rehearsal, a refused task: {stop}")
        assert bj.spent("local", "local") == round(3 * (0.30 + SHOTS_PER_TASK * price), 2)
        job = bj.submit(EXPERIMENT, __file__, "local", (None, device), listed, {"kind": "dry run"})
        assert len({t["task_id"] for t in job["tasks"]}) == len(listed) == len(device.tasks)
        cost = round(len(listed) * (0.30 + SHOTS_PER_TASK * price), 2)
        assert bj.spent("local", "local") == cost, (bj.spent("local", "local"), cost)
        # rehearsal 2: a further job would pass the limit, or needs --again
        try:
            bj.submit(EXPERIMENT, __file__, "local", (None, device), listed, {"kind": "dry run"}, again=not args.quick)
            raise AssertionError("a second job was accepted")
        except SystemExit as stop:
            print(f"  rehearsal, a second job: {stop}")
        # rehearsal 3: a call that ends without an answer blocks the job until a person has looked
        other = bj.LocalDevice("local stand-in 2", price, counts, fail_at=2, failure=RuntimeError)
        for expect in ("ended without an answer", "not continued"):
            try:
                bj.submit(EXPERIMENT, __file__, "local-2", (None, other), listed[:4], {"kind": "dry run"})
                raise AssertionError("the unknown task was not noticed")
            except SystemExit as stop:
                assert expect in str(stop), stop
                print(f"  rehearsal, a call without an answer: {str(stop)[:110]}...")
        assert bj.spent("local-2", "local") == round(2 * (0.30 + SHOTS_PER_TASK * price), 2)
        # rehearsal 4: a job whose remaining tasks cannot be sent is closed and keeps the tasks that exist
        third = bj.LocalDevice("local stand-in 3", price, counts, fail_at=3)
        try:
            bj.submit(EXPERIMENT, __file__, "local-3", (None, third), listed[:4], {"kind": "dry run"})
            raise AssertionError("the refusal was not noticed")
        except SystemExit:
            pass
        manifest = (hj.OUT / f"{EXPERIMENT}_submission.json").read_text()
        assert "arn:aws" not in manifest
        stand_ins = {"local": device, "local-2": other, "local-3": third}
        bj.collect(EXPERIMENT, lambda key: (None, stand_ins[key]), close=True)
        found = {job["device"]: archived for job, archived in bj.to_analyse(EXPERIMENT, STEM)}
        assert sorted(found) == ["local", "local-3"], sorted(found)
        closed = [task["state"] for task in found["local-3"]["tasks"]]
        assert closed == ["COMPLETED", "COMPLETED", "WITHDRAWN", "WITHDRAWN"], closed
        assert bj.spent("local-3", "local") == round(2 * (0.30 + SHOTS_PER_TASK * price), 2)
        print(f"  rehearsal, a closed job: tasks {closed}, ledger USD {bj.spent('local-3', 'local'):.2f}")
        record = found["local"]
    finally:
        hj.OUT = real_out
    result = analyse_tasks(problem, record["tasks"])
    execution = ("the Braket local simulator, exact output sampled with a seed" if not args.noise else
                 f"exact simulation of random error patterns, error probability {args.noise} of each ZZ gate")
    report(f"dry run ({execution}; {tasks} tasks of {SHOTS_PER_TASK} shots per binding)", result)
    print(f"  ledger of the stand-in after the job: USD {cost:.2f}; the limit is USD {bj.LIMIT_USD:.2f}")
    hj.save_result(hj.dry_run_name(STEM, args), {
        "design": DESIGN, "execution": execution,
        "note": "dry run: it validates the pipeline and the analysis and carries no information about a device",
        "verdict": "dry run, no verdict", "gates": built["gates"], "native_check_largest_difference": checked,
        "tasks_per_binding": tasks, "shots_per_task": SHOTS_PER_TASK, "stand_in_cost_usd": cost,
        **result, "wall_s": round(time.time() - started, 1)})


# --------------------------------------------------------------------------- the device


def chance_today(figures: dict) -> dict:
    """The row of the rule for a device's figures of the day, from the stored step 0."""
    return scenarios(load_step0(), figures)[1]


def submit(args) -> None:
    key = os.environ.get("QFPO_BRAKET_DEVICE")
    if key not in DEVICES:
        raise SystemExit(f"not submitted: set QFPO_BRAKET_DEVICE to one of {', '.join(DEVICES)}")
    hj.e20.require_committed_code()
    opened = bj.open_device(key)
    figures = bj.published(opened[1])
    row = chance_today(figures)
    print(f"{figures['name']}: figures of {str(figures['figures_updated'])[:10]}, two-qubit error {row['q2']:.4f} as an "
          f"average gate fidelity; kept share {row['kept_share']:.3f}, chance to reject {row['chance']:.3f}")
    if row["chance"] < BOUND:
        raise SystemExit(f"not submitted: the chance to reject is below {BOUND} with the figures the service lists today")
    vendor = load_vendor_sim()
    vendor_row = None
    if vendor is not None:
        mine = vendor["devices"][key]
        vendor_row = {"noise_model": mine["noise_model"], "kept_share": mine["kept_share_of_ideal_excess"]["estimate"],
                      "chance": mine["chance"], "chance_at_lower_end": mine["chance_at_lower_end"]}
        print(f"the vendor's noise model {mine['noise_model']}: kept share {vendor_row['kept_share']:.3f}, chance to "
              f"reject {mine['chance']:.3f}")
        if mine["chance"] < BOUND:
            raise SystemExit(f"not submitted: under the vendor's noise model the chance to reject is below {BOUND}; "
                             "the founder decides with both figures")
    problem = e14.qaoa_problem()
    built = native(problem)
    checked = native_check(problem, built)
    bj.submit(EXPERIMENT, __file__, key, opened, programs(built, TASKS_PER_BINDING),
              {"kind": "matched null", "gates": built["gates"], "flipped_qubits": built["flipped_qubits"],
               "parameters": dict(problem["bindings"]["qaoa"]), "native_check_largest_difference": checked,
               "rule_row": row, "vendor_model_row": vendor_row}, again=args.again)


def analyse() -> None:
    problem = None
    for job, record in bj.to_analyse(EXPERIMENT, STEM):
        problem = problem or e14.qaoa_problem()
        result = analyse_tasks(problem, record["tasks"])
        report(f"{job['device_name']}, job {job['tag']}", result)
        hj.save_result(f"{STEM}_{job['tag']}", {
            "design": DESIGN, "execution": f"{job['device_name']} through Amazon Braket, verbatim native gates",
            "gates": job["gates"], "rule_row_at_submission": job["rule_row"],
            "vendor_model_row_at_submission": job.get("vendor_model_row"), **result,
            **bj.job_summary(EXPERIMENT, job, __file__)})


def main() -> None:
    args = hj.parse(hj.parser(__doc__, {
        "step0": "simulation of error patterns and the devices' published figures",
        "vendor-sim": "the native program on the vendor's hosted simulator, exact and with its noise models",
        "close": "as --collect, for a job whose remaining tasks will not be sent"}))
    if args.plan:
        plan()
    elif args.step0:
        step0()
    elif args.vendor_sim:
        vendor_sim()
    elif args.dry_run:
        dry_run(args)
    elif args.status:
        bj.status(EXPERIMENT, bj.open_device)
    elif args.submit:
        submit(args)
    elif args.collect or args.close:
        bj.collect(EXPERIMENT, bj.open_device, close=args.close)
        analyse()
    else:
        analyse()


if __name__ == "__main__":
    main()
