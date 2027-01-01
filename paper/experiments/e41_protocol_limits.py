"""E41 - protocols of quantum communication against their proven limits, on gate devices of several vendors.

Analysis plan fixed before any task of this script was sent.
State when this text was last changed: no task and no job of this script exists.

Question
    On the seven workloads of the paper no quantum method came out above its best classical method. Nobody has
    proven that one can. For the protocols of quantum communication there is such a proof: without entanglement
    or superposition the measured value cannot pass a known limit, whatever the program. Do the devices pass
    these limits, does a control that differs in one angle stay below them, how far do the protocols reach, and
    what does the proof cost on each device?

    No computational advantage is tested. All qubits of a run sit on one chip. A result describes how well the
    chip prepares, couples and reads the qubits of a protocol. It is no transmission over a distance.

Devices
    Every gate device the accounts reach whose spending limit leaves room: IQM Garnet, IQM Emerald, Rigetti
    Cepheus-1-108Q and AQT Ibex-Q1 through Amazon Braket, and the Heron r2 devices of IBM that are operational.
    IonQ Forte Enterprise 1 is left out: USD 0.80 of its limit of USD 200 is left. A device that is closed or
    whose queue does not move is reported as not measured.

What is run. The circuits of the platform's workspace (core/quantum_security/protocols.py), compiled and sent by
the platform's own code.
  - bell        two pairs side by side, 4 qubits: ZZ, XX and the four settings of the CHSH value S; two copies
  - teleport    six states over one pair, 3 qubits
  - chain       1 to 6 links joined in their nodes, 2 to 12 qubits, the two ends read in Z, X and Y
  - key         BB84, 64 bits on 8 qubits at a time; an eavesdropper measures half of them, each with a qubit
                of her own, in a basis of her choice; bits and bases are balanced
  - factoring   order finding for 2 modulo 15, 7 qubits; three copies of each circuit
  - random      8 qubits in an equal superposition; six copies; no control on the device
    Each protocol but random has a control arm: the same gates at the same places with the angle zero where the
    protocol creates superposition. 100 circuits in all.
  - All circuits of a protocol that have the same gates are one program with open angles. The provider compiles
    it once. So all settings and the control run on the same qubits with the same two-qubit gates.
  - The provider's compiler chooses the qubits (Amazon Braket). On IBM Qiskit does, at level 3 with the data of
    the device and the transpiler seed 41, with dynamical decoupling (XY4) and gate twirling, as the platform
    does it. No error mitigation, no selection of shots: every shot counts.
  - One job is one program set: 200 shots for each circuit, 80 on AQT Ibex-Q1, where a shot costs 16 times as
    much as on IQM Garnet. --plan states the cost and the chance to pass each test.
  - Two jobs for each device on two different days (UTC); one on AQT Ibex-Q1, because of its limit.

Tests, for each job on its own, alpha = 0.01 for each protocol
  - bell. Each round of the CHSH game is won with a probability of at most 3/4 without entanglement; the share of
    wins is 1/2 + S/8. Exact binomial test of the wins of each pair against 3/4. Passed when both pairs reject.
  - teleport. A state that is measured and sent on arrives with an average fidelity of at most 2/3 (the six
    states have the average of all states). Exact binomial test of the arrived states against 2/3.
  - chain. A pair without entanglement has a fidelity of at most 1/2 with a perfect pair, which is a mean error of
    at least 1/3 over the three bases. Exact binomial test of the errors against 1/3, for 1, 2, 3, ... links in
    this order until one does not reject. The reach is the last length that rejects; the order keeps the chance
    of a reach that is too long at alpha. Passed when one link rejects.
  - key. Two conditions, both needed. (a) The error rate of the bits nobody read is below 11.0% in Z and in X, so
    a secret key is left on this link. (b) The eavesdropper is seen: the errors of the bits she read, less those
    she left alone, are larger than the same difference in the control. The control takes away what her gate
    does without any superposition. Bits of one shot may depend on each other, so the bounds are one-sided 99%
    bootstrap bounds over shots, 10,000 draws.
  - factoring. No limit is proven here, a classical program factors 15 at once. The test asks whether a signal is
    left: outcomes that lead to the order are more frequent than in random numbers (exact binomial test
    against 1/4) and more frequent than in the control (one-sided Fisher exact test). Both are needed.
    For bell, teleport and chain the settings have different chances; the binomial test against their mean is
    then conservative (Hoeffding 1956). The tests take shots as independent of each other.
  - Five tests a job: at most 0.05 false passes are expected in a job. No joint statement is made.

Checks that can void a result
  - Control. The control goes through the same test. If it passes (bell: one pair is enough), the protocol is
    reported as not interpretable on that job, whatever its own test said.
  - No signalling. On one chip the setting of one side could act on the other. For each pair and side the share of
    ones must not depend on the other side's setting: 8 two-sided Fisher exact tests, each at 0.01/8. If one
    rejects, bell passes only if S less the four changes of the mean values is still above 2 for that pair (the
    bound for systems with direct influences: Dzhafarov, Kujala and Larsson 2015, Theorem 35).

Reported descriptively only, whatever the outcome
  - S, its standard error and S less the four changes, for each pair; the errors in ZZ and XX and the key they
    allow; fidelities of each state and of each chain with standard errors; the decay of the chain with the
    links and the length at which it would reach 1/2; what the eavesdropper knows; the share of the signal of the
    factoring that is left; min-entropy, bias and correlation of the random numbers next to a generator whose
    seed is public;
  - rounds of the CHSH game and dollars that a pass of the bell test needs with a chance of 90%, from the
    measured share of wins;
  - what the provider returns of the compiled programs and the figures it lists for its gates, archived with the
    job. Whether listed figures predict the measured values is looked at afterwards and marked as exploratory.
  - No test is made between devices: they differ in day, qubits, compiler and suppression of errors.

No run is excluded. Every job is listed in results/e41_submission.json or results/e41ibm_submission.json and in
every result. Raw counts are archived before any analysis, and a device result is never replaced.

    python e41_protocol_limits.py --plan
    python e41_protocol_limits.py --dry-run [--noise 0.03]
    python e41_protocol_limits.py --submit --device iqm-garnet      (or ibm_fez)
    python e41_protocol_limits.py --status | --collect | --analyse
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from common import point_seed
from scipy.stats import binom, fisher_exact

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "backend" / "src" / "main" / "python"))

import braket_jobs as bj  # noqa: E402
import hardware_jobs as hj  # noqa: E402

from core.optimizers.quantum.shared import braket_runner as br  # noqa: E402
from core.optimizers.quantum.shared.circuit_groups import group  # noqa: E402
from core.quantum_security import protocols as p  # noqa: E402
from core.quantum_security import randomness, rates  # noqa: E402

EXPERIMENT, IBM_EXPERIMENT, STEM = "e41", "e41ibm", "e41_protocol_limits"
SHOTS = {"iqm-garnet": 200, "iqm-emerald": 200, "rigetti-cepheus": 200, "aqt-ibex": 80}
IBM_SHOTS, IBM_MAX_SECONDS, TRANSPILER_SEED = 200, 300, 41
JOBS_PER_DEVICE = {"aqt-ibex": 1}
ALPHA, BOOTSTRAP = 0.01, 10_000
LINKS, PAIRS, SEED = tuple(range(1, 7)), 2, 41
KEY_LIMIT = rates.LIMITS["key"]


def design() -> dict:
    """Each part with its circuits and how often each circuit is repeated."""
    return {
        "bell": (p.bell_test(PAIRS), 2),
        "teleport": (p.teleportation(), 1),
        "chain": (p.repeater_chain(LINKS), 1),
        "key": (p.key_exchange(8, 0.5, SEED), 1),
        "factoring": (p.order_finding(), 3),
        "random": (p.random_numbers(8, control=False), 6),
    }


def circuits_total(parts: dict) -> int:
    return sum(len(plan.circuits) * copies for plan, copies in parts.values())


# --------------------------------------------------------------------------- tests


def upper(wins: int, n: int, limit: float) -> float:
    """Chance of at least this many successes where each has at most the chance of the limit."""
    return float(binom.sf(wins - 1, n, limit))


def lower(errors: int, n: int, limit: float) -> float:
    return float(binom.cdf(errors, n, limit))


def _bits(counts: dict) -> list:
    return list(p._shots(counts))


def read_bell(plan, counts: list, arm: str) -> dict:
    """The CHSH game of each pair, and whether one side depends on the setting of the other."""
    pairs, by_setting = plan.meta["pairs"], {t["setting"]: _bits(c) for t, c in plan.arms(counts, arm)}
    shots = {name: sum(times for _, times in rows) for name, rows in by_setting.items()}

    def ones(name: str, qubit: int) -> int:
        return sum(times for word, times in by_setting[name] if word[qubit])

    out = []
    for k in range(pairs):
        left, right = 2 * k, 2 * k + 1
        agree = {n: sum(times for w, times in by_setting[n] if w[left] == w[right]) for n in ("A0B0", "A0B1", "A1B0", "A1B1")}
        wins = agree["A0B0"] + agree["A0B1"] + agree["A1B0"] + shots["A1B1"] - agree["A1B1"]
        n = sum(shots[name] for name in agree)
        value = {name: 2.0 * agree[name] / shots[name] - 1.0 for name in agree}
        s = value["A0B0"] + value["A0B1"] + value["A1B0"] - value["A1B1"]
        changes, tests = [], []
        for side, first, second in (("A0", "A0B0", "A0B1"), ("A1", "A1B0", "A1B1"), ("B0", "A0B0", "A1B0"), ("B1", "A0B1", "A1B1")):
            qubit = left if side[0] == "A" else right
            a, b = ones(first, qubit), ones(second, qubit)
            changes.append(2.0 * abs(a / shots[first] - b / shots[second]))
            tests.append(float(fisher_exact([[a, shots[first] - a], [b, shots[second] - b]])[1]))
        out.append({"s": s, "s_error": math.sqrt(sum((1.0 - value[name] ** 2) / shots[name] for name in agree)),
                    "wins": wins, "rounds": n, "p": upper(wins, n, 0.75), "correlations": value,
                    "changes": changes, "s_less_changes": s - sum(changes), "p_no_signalling": tests})
    return {"pairs": out, "whole": p.read_bell_test(plan, counts, arm)}


def read_teleport(plan, counts: list, arm: str) -> dict:
    read, arrived, total = p.read_teleportation(plan, counts, arm), 0, 0
    for tag, measured in plan.arms(counts, arm):
        n = sum(measured.values())
        arrived, total = arrived + round(read["each"][tag["state"]] * n), total + n
    return {**read, "arrived": arrived, "sent": total, "p": upper(arrived, total, 2.0 / 3.0)}


def read_chain(plan, counts: list, arm: str) -> dict:
    rows, reach = p.read_repeater_chain(plan, counts, arm), 0
    shots = {(t["links"], t["basis"]): sum(c.values()) for t, c in plan.arms(counts, arm)}
    for row in rows:
        n = {basis: shots[(row["links"], basis)] for basis in "ZXY"}
        errors = sum(round(row[f"error_{basis.lower()}"] * n[basis]) for basis in "ZXY")
        row.update(errors=errors, rounds=sum(n.values()), p=lower(errors, sum(n.values()), 1.0 / 3.0))
    for row in rows:
        if row["p"] >= ALPHA:
            break
        reach = row["links"]
    # (4F - 1)/3 is 1 for a perfect pair and falls by the same factor with every link if the links are alike.
    points = [(row["links"], (4.0 * row["fidelity"] - 1.0) / 3.0) for row in rows]
    good = [(k, v) for k, v in points if v > 0.05]
    decay = None
    if len(good) >= 2:
        slope, start = np.polyfit([k for k, _ in good], [math.log(v) for _, v in good], 1)
        decay = {"factor_per_link": math.exp(slope), "start": math.exp(start), "lengths_used": [k for k, _ in good],
                 "links_at_one_half": (math.log(1.0 / 3.0) - start) / slope if slope < 0 else None}
    return {"rows": rows, "reach": reach, "decay": decay}


def _key_table(plan, counts: list, arm: str) -> list:
    """For each circuit: times of each word, its errors by (basis, read by her), and the bits of one shot by the same."""
    out = []
    for tag, measured in plan.arms(counts, arm):
        kept = [(i, row) for i, row in enumerate(tag["rows"]) if row["alice"] == row["bob"]]
        bits = np.zeros(4)
        for _, row in kept:
            bits[2 * row["alice"] + row["attacked"]] += 1
        rows = _bits(measured)
        wrong = np.zeros((len(rows), 4))
        for r, (word, _) in enumerate(rows):
            for i, row in kept:
                wrong[r, 2 * row["alice"] + row["attacked"]] += word[i] != row["bit"]
        out.append((np.array([times for _, times in rows]), wrong, bits))
    return out


def _rates(errors: np.ndarray, bits: np.ndarray) -> dict:
    """Error rates from errors and bits by (Z free, Z read, X free, X read); errors may have a leading axis."""
    return {"free_z": errors[..., 0] / bits[0], "free_x": errors[..., 2] / bits[2],
            "gap": (errors[..., 1] + errors[..., 3]) / (bits[1] + bits[3]) - (errors[..., 0] + errors[..., 2]) / (bits[0] + bits[2])}


def read_key(plan, counts: list, seed: int) -> dict:
    """Both conditions with bounds over shots. In the control all bits are sent in Z, so its X columns are empty."""
    rng, value, draws = np.random.default_rng(seed), {}, {}
    for arm in (p.QUANTUM, p.CONTROL):
        table = _key_table(plan, counts, arm)
        bits = sum(times.sum() * per_shot for times, _, per_shot in table)
        errors = sum(times @ wrong for times, wrong, _ in table)
        drawn = sum(rng.multinomial(times.sum(), times / times.sum(), size=BOOTSTRAP) @ wrong for times, wrong, _ in table)
        full = np.maximum(bits, 1e-9)
        value[arm], draws[arm] = _rates(errors, full), _rates(drawn, full)
    top = 100.0 * (1.0 - ALPHA)
    bound = {name: float(np.percentile(draws[p.QUANTUM][name], top)) for name in ("free_z", "free_x")}
    gap = value[p.QUANTUM]["gap"] - value[p.CONTROL]["gap"]
    gap_low = float(np.percentile(draws[p.QUANTUM]["gap"] - draws[p.CONTROL]["gap"], 100.0 * ALPHA))
    return {
        "quantum": p.read_key_exchange(plan, counts, p.QUANTUM), "control": p.read_key_exchange(plan, counts, p.CONTROL),
        "free_error": {name: {"rate": float(value[p.QUANTUM][name]), "upper_99": bound[name]} for name in bound},
        "disturbance": {"quantum": float(value[p.QUANTUM]["gap"]), "control": float(value[p.CONTROL]["gap"]),
                        "difference": float(gap), "lower_99": gap_low, "exact": 0.25},
        "key_left": all(b < KEY_LIMIT for b in bound.values()), "eavesdropper_seen": gap_low > 0.0,
    }


def _merge(counts: list, copies: int) -> list:
    """Counts of the repeats of a circuit added up."""
    out = []
    for k in range(0, len(counts), copies):
        total: Counter = Counter()
        for one in counts[k:k + copies]:
            total.update(one)
        out.append(dict(total))
    return out


def rounds_for_a_pass(share: float, power: float = 0.9) -> int | None:
    """Rounds of the CHSH game after which one pair passes with this chance; None where it never does."""
    if share <= 0.755:
        return None
    n = 20
    while n < 2_000_000:
        need = int(binom.isf(ALPHA, n, 0.75)) + 1
        if binom.sf(need - 1, n, share) >= power:
            return n
        n = int(n * 1.05) + 1
    return None


def analyse_counts(counts: dict, seed: int) -> dict:
    """Everything the plan names, from the counts of each part (repeats already apart)."""
    parts = design()
    merged = {name: _merge(counts[name], copies) for name, (_, copies) in parts.items()}
    plan = {name: part for name, (part, _) in parts.items()}

    bell = {arm: read_bell(plan["bell"], merged["bell"], arm) for arm in (p.QUANTUM, p.CONTROL)}
    signal = [any(t < ALPHA / 8 for t in pair["p_no_signalling"]) for pair in bell[p.QUANTUM]["pairs"]]
    bell_ok = all(pair["p"] < ALPHA and (not flagged or pair["s_less_changes"] > 2.0)
                  for pair, flagged in zip(bell[p.QUANTUM]["pairs"], signal))
    teleport = {arm: read_teleport(plan["teleport"], merged["teleport"], arm) for arm in (p.QUANTUM, p.CONTROL)}
    chain = {arm: read_chain(plan["chain"], merged["chain"], arm) for arm in (p.QUANTUM, p.CONTROL)}
    key = read_key(plan["key"], merged["key"], seed)

    factoring = {arm: p.read_order_finding(plan["factoring"], merged["factoring"], arm) for arm in (p.QUANTUM, p.CONTROL)}
    hits = {arm: round(f["share"] * f["shots"]) for arm, f in factoring.items()}
    table = [[hits[arm], factoring[arm]["shots"] - hits[arm]] for arm in (p.QUANTUM, p.CONTROL)]
    p_random = {arm: upper(hits[arm], factoring[arm]["shots"], 0.25) for arm in factoring}
    p_control = float(fisher_exact(table, alternative="greater")[1])

    words = randomness.words(merged["random"][0], 8)
    known = randomness.examine(randomness.known_bits(len(words), 8, SEED))
    share = min(pair["wins"] / pair["rounds"] for pair in bell[p.QUANTUM]["pairs"])

    passed = {
        "bell": bell_ok, "teleport": teleport[p.QUANTUM]["p"] < ALPHA, "chain": chain[p.QUANTUM]["reach"] >= 1,
        "key": key["key_left"] and key["eavesdropper_seen"],
        "factoring": p_random[p.QUANTUM] < ALPHA and p_control < ALPHA,
    }
    control_passes = {
        "bell": any(pair["p"] < ALPHA for pair in bell[p.CONTROL]["pairs"]), "teleport": teleport[p.CONTROL]["p"] < ALPHA,
        "chain": chain[p.CONTROL]["reach"] >= 1, "key": False, "factoring": p_random[p.CONTROL] < ALPHA,
    }
    return {
        "verdict": {name: "not interpretable: the control passes" if control_passes[name] else "passed" if ok else "not passed"
                    for name, ok in passed.items()},
        "bell": {**bell, "depends_on_the_other_side": signal,
                 "rounds_for_a_pass": rounds_for_a_pass(share), "lowest_share_of_wins": share},
        "teleport": teleport, "chain": chain, "key": key,
        "factoring": {**factoring, "p_against_random": p_random, "p_against_control": p_control,
                      "signal_left": (factoring[p.QUANTUM]["share"] - 0.25) / 0.25},
        "random": {"measured": randomness.examine(words), "known_generator": known},
    }


# --------------------------------------------------------------------------- what is sent


def braket_set() -> tuple:
    """(executions in the order they are sent, the part of each)."""
    sent, owner = [], []
    for name, (plan, copies) in design().items():
        found = br.executions(plan.circuits, copies)
        sent += found
        owner += [name] * len(found)
    return sent, owner


def sources(sent: list) -> list:
    """The programs as text with the values of their inputs, for the record."""
    from braket.circuits.serialization import IRType

    out, seen = [], {}
    for e in sent:
        if id(e.program) not in seen:
            seen[id(e.program)] = len(out)
            out.append({"source": e.program.to_ir(ir_type=IRType.OPENQASM).source, "inputs": list(e.names), "pairs": e.pairs, "values": []})
        out[seen[id(e.program)]]["values"].append(list(e.values))
    return out


def ibm_pubs(backend) -> tuple:
    """(pubs, [(part, circuit)] of every binding). Each group is compiled once, as the platform does it."""
    from qiskit.transpiler import generate_preset_pass_manager

    manager = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=TRANSPILER_SEED)
    pubs, order = [], []
    for name, (plan, copies) in design().items():
        for entry in group(plan.circuits):
            compiled = manager.run(entry.template)
            rows = [(k, dict(zip(entry.names, row))) for k, row in zip(entry.members, entry.values) for _ in range(copies)]
            if compiled.parameters:
                known = {q.name for q in compiled.parameters}
                pubs.append((compiled, [{n: v for n, v in row.items() if n in known} for _, row in rows], IBM_SHOTS))
                order.append([(name, k) for k, _ in rows])
            else:
                for k, _ in rows:
                    pubs.append((compiled, None, IBM_SHOTS))
                    order.append([(name, k)])
    return pubs, order


def by_part(records: list) -> dict:
    """Counts of each part, repeats of a circuit next to each other."""
    out: dict = {name: [] for name in design()}
    for part, circuit, counts in sorted(records, key=lambda r: (list(out).index(r[0]), r[1])):
        out[part].append(counts)
    return out


# --------------------------------------------------------------------------- plan and rehearsal


def chances() -> dict:
    """Chance to pass the bell, teleport and one-link tests for a few error rates of a link."""
    out = {}
    for shots in sorted(set(SHOTS.values())):
        for q in (0.02, 0.04, 0.06, 0.08, 0.10, 0.12):
            n = 4 * shots * design()["bell"][1]
            need = int(binom.isf(ALPHA, n, 0.75)) + 1
            bell = float(binom.sf(need - 1, n, 0.5 + rates.chsh_of(q) / 8.0)) ** PAIRS
            n = 6 * shots
            need = int(binom.isf(ALPHA, n, 2.0 / 3.0)) + 1
            teleport = float(binom.sf(need - 1, n, 1.0 - q))
            n = 3 * shots
            most = int(binom.ppf(ALPHA, n, 1.0 / 3.0)) - 1
            out[f"{shots} shots, error rate {q:.2f}"] = {"bell": round(bell, 3), "teleport": round(teleport, 3),
                                                       "one link": round(float(binom.cdf(most, n, q)), 3)}
    return out


def plan() -> None:
    from core.braket_session import DEVICES, submit_cost

    parts, sent = design(), braket_set()[0]
    total = circuits_total(parts)
    print(f"{total} circuits in {len(sources(sent))} programs; widest circuit {max(q.qubits for q, _ in parts.values())} qubits")
    for name, (part, copies) in parts.items():
        print(f"  {name:10s} {len(part.circuits):3d} circuits x {copies:2d}, {part.qubits} qubits, {len(group(part.circuits))} programs")
    for key, shots in SHOTS.items():
        price = {"iqm-garnet": 0.00145, "iqm-emerald": 0.0016, "rigetti-cepheus": 0.000425, "aqt-ibex": 0.0235}[key]
        jobs = JOBS_PER_DEVICE.get(key, 2)
        cost = submit_cost(1, total * shots, price)
        print(f"  {DEVICES[key].name if hasattr(DEVICES[key], 'name') else key}: {total * shots:,} shots, USD {cost:.2f} a job at the "
              f"listed price, {jobs} job{'s' if jobs > 1 else ''}; ledger so far USD {bj.spent(key):.2f} of USD {bj.LIMIT_USD:.0f}")
    print(f"  IBM: {total * IBM_SHOTS:,} shots a job, account plan, at most {IBM_MAX_SECONDS} s")
    print("chance to pass at alpha = 0.01, for links that flip a result with this rate:")
    for label, row in chances().items():
        print(f"  {label}: " + ", ".join(f"{k} {v:.2f}" for k, v in row.items()))


class SetDevice:
    """A device whose shot limit is the one it lists for a program set."""

    def __init__(self, device, limits=None):
        self._device, self._limits = device, limits or br.task_limits(device)

    def __getattr__(self, name):
        return getattr(self._device, name)

    def published(self) -> dict:
        own = self._device.__dict__.get("stand_in_facts") if hasattr(self._device, "__dict__") else None
        facts = own or bj.published(self._device)
        return {**facts, "max_shots": self._limits.max_set_shots, "max_shots_of_a_circuit": self._limits.max_shots}


class StandIn:
    """Runs the program set on the provider's local simulator; with noise, a share of results behind a link is flipped."""

    service, status, name = "local", "ONLINE", "local stand-in"

    def __init__(self):
        self.tasks = {}
        self.stand_in_facts = {"name": self.name, "status": "ONLINE", "usd_per_shot": 0.001, "unit": "shot", "min_shots": 1,
                               "max_shots": 20_000, "fidelity": {}, "timing_s": None, "figures_updated": None, "native_gates": None,
                               "read_utc": bj._utc()}

    def run(self, program, shots: int, **_):
        from braket.devices import LocalSimulator

        task = LocalSimulator("braket_sv").run(program, shots=shots)
        made = SimpleNamespace(id=f"local-{len(self.tasks)}", state=lambda: "COMPLETED", result=task.result)
        self.tasks[made.id] = made
        return made

    def task(self, task_id: str):
        return self.tasks[task_id]


def report(title: str, result: dict) -> None:
    bell, tele, chain, key = (result[k] for k in ("bell", "teleport", "chain", "key"))
    print(title)
    print("  verdict: " + "; ".join(f"{k} {v}" for k, v in result["verdict"].items()))
    for arm in (p.QUANTUM, p.CONTROL):
        print(f"  {arm:8s} S " + ", ".join(f"{q['s']:.2f} ({q['s_error']:.2f}, p {q['p']:.1e}, less changes {q['s_less_changes']:.2f})"
                                         for q in bell[arm]["pairs"])
              + f" | teleport {tele[arm]['fidelity']:.3f} ({tele[arm]['fidelity_error']:.3f}, p {tele[arm]['p']:.1e})"
              + f" | chain reach {chain[arm]['reach']}, F " + " ".join(f"{r['fidelity']:.2f}" for r in chain[arm]["rows"]))
    free, seen = key["free_error"], key["disturbance"]
    print(f"  key: free bits Z {free['free_z']['rate']:.3f} (<{free['free_z']['upper_99']:.3f}), X {free['free_x']['rate']:.3f} "
          f"(<{free['free_x']['upper_99']:.3f}); disturbance {seen['quantum']:.3f} against {seen['control']:.3f}, difference >{seen['lower_99']:.3f}")
    f = result["factoring"]
    print(f"  factoring {f['quantum']['share']:.3f} against {f['control']['share']:.3f}, p {f['p_against_random']['quantum']:.1e} and "
          f"{f['p_against_control']:.1e} | min-entropy {result['random']['measured']['min_entropy']:.3f} | rounds for a pass "
          f"{bell['rounds_for_a_pass']}")


def dry_run(args) -> None:
    started, noise = time.time(), args.noise or 0.0
    real_out, hj.OUT = hj.OUT, Path(tempfile.mkdtemp(prefix="e41_dryrun_"))
    try:
        device = StandIn()
        job = send_braket("iqm-garnet", (None, device))
        collect_braket(lambda _key: (None, device))
        entry = next(j for j in bj.jobs_of(hj.load_manifest(EXPERIMENT)) if j["tag"] == job["tag"])
        record = hj.read_archive(hj.OUT / "raw" / entry["archive"])
        counts = by_part([(r["part"], r["circuit"], r["counts"]) for r in record["circuits"]])
        if noise:
            rng = np.random.default_rng(point_seed(41, 9))
            for name, (part, copies) in design().items():
                if name in ("bell", "teleport", "chain", "key"):
                    flipped = p.noisy(part, _merge(counts[name], copies), noise, rng)
                    counts[name] = [c for one in flipped for c in [one] + [{}] * (copies - 1)]
        result = analyse_counts(counts, point_seed(41, 1))
    finally:
        hj.OUT = real_out
    if not noise:
        assert all(v == "passed" for v in result["verdict"].values()) and result["chain"]["quantum"]["reach"] == max(LINKS), result["verdict"]
        assert result["chain"]["control"]["reach"] == 0 and abs(result["key"]["disturbance"]["quantum"] - 0.25) < 0.04
    report(f"dry run, error rate of a link {noise}", result)
    hj.save_result(hj.dry_run_name(STEM, args), {
        "design": __doc__, "execution": "the program set on the provider's local simulator" + (f", a share {noise} of the results behind a link flipped" if noise else ""),
        "note": "dry run: it validates the pipeline and the analysis and carries no information about a device",
        "verdict": "dry run, no verdict", "result": result, "chances": chances(), "wall_s": round(time.time() - started, 1)})


# --------------------------------------------------------------------------- devices


def refuse_same_day(jobs: list, limit: int, day_of) -> None:
    """At most ``limit`` jobs for a device, on different days."""
    today = time.strftime("%Y-%m-%d", time.gmtime())
    if len(jobs) >= limit:
        raise SystemExit(f"not submitted: the plan has {limit} job(s) for this device, and it has {len(jobs)}")
    if any(day_of(job)[:10] == today for job in jobs):
        raise SystemExit("not submitted: this device has a job of today (UTC); the plan puts the second on another day")


def send_braket(key: str, opened: tuple) -> dict:
    access, device = opened
    wrapped = SetDevice(device, br.TaskLimits(100, 1, 20_000, 200_000) if access is None else None)
    service = getattr(device, "service", "braket")
    mine = [j for j in bj.jobs_of(hj.load_manifest(EXPERIMENT)) if j["service"] == service and j["device"] == key
            and any(t["state"] not in bj.NOT_SENT for t in j["tasks"])]
    refuse_same_day(mine, JOBS_PER_DEVICE.get(key, 2), lambda j: j["planned_utc"])
    if access is not None and not br.device_state(device)["open"]:
        raise SystemExit(f"not submitted: {key} is closed now, {br.device_state(device)}")
    sent, owner = braket_set()
    shots = SHOTS[key] * len(sent)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    name = f"{EXPERIMENT}_{key}_{stamp}_set.json.gz"
    figures = None if access is None else json.loads(device.properties.json()).get("provider")
    hj.write_archive(hj.OUT / "raw" / name, {"experiment": EXPERIMENT, "device": key, "programs": sources(sent), "listed_figures": figures,
                                            "order": [[part, e.index] for part, e in zip(owner, sent)]})
    facts = {"kind": "protocols", "set_archive": name, "circuits": len(sent), "shots_per_circuit": SHOTS[key]}
    return bj.submit(EXPERIMENT, __file__, key, (access, wrapped), [("set", br.task_program(sent), shots)], facts, again=bool(mine))


def compiled_programs(result) -> list:
    """What the vendor returns next to the counts of each program: the compiled text where it gives one."""
    out = []
    for entry in result.entries:
        try:
            out.append(json.loads(bj._masked(entry.additional_metadata.json())))
        except Exception:  # noqa: BLE001 - bookkeeping only; the stand-in returns none
            out.append(None)
    return out


def collect_braket(opened_for) -> None:
    """Archive the counts of every finished program set, circuit by circuit. Nothing is analysed here."""
    manifest = hj.load_manifest(EXPERIMENT)
    bj.refresh(manifest, opened_for)
    for job in bj.jobs_of(manifest):
        (task,) = job["tasks"]
        if job.get("archive") or task["state"] not in bj.FINAL:
            print(f"job {job['tag']}: {'archived' if job.get('archive') else task['state']}")
            continue
        access, device = opened_for(job["device"])
        handle = bj._handle(access, device, task)
        record = {"experiment": EXPERIMENT, "tag": job["tag"], "device": job["device"], "device_name": job["device_name"],
                  "task_id": task["task_id"], "state": task["state"], "bit_order": "classical bit 0 is the last character", "circuits": []}
        if task["state"] == "COMPLETED":
            result = handle.result()
            entries = [e for program in result.entries for e in program.entries]
            sent, owner = braket_set()
            order = hj.read_archive(hj.OUT / "raw" / job["set_archive"])["order"]
            assert [[part, e.index] for part, e in zip(owner, sent)] == order and len(entries) == len(sent), "the set is not the one that was sent"
            parts = design()
            for entry, part, e in zip(entries, owner, sent):
                if not hasattr(entry, "counts"):
                    raise SystemExit(f"a circuit of {part} failed: the job {job['tag']} needs a person")
                bits = parts[part][0].circuits[e.index].num_clbits
                record["circuits"].append({"part": part, "circuit": e.index, "measured_qubits": [int(q) for q in entry.measured_qubits],
                                          "counts": br.to_qiskit_counts(dict(entry.counts), entry.measured_qubits, e.pairs, bits)})
            meta = result.task_metadata
            record["times"] = {name: str(getattr(meta, name, None)) for name in ("createdAt", "endedAt")}
            record["compiled"] = compiled_programs(result)
        else:
            record["failure_reason"] = bj._failure_reason(handle)
        path = hj.write_archive(hj.OUT / "raw" / f"{EXPERIMENT}_{job['tag']}_counts.json.gz", record)
        job["archive"], job["state"] = path.name, "DONE"
        hj.store_manifest(manifest)
        print(f"archived job {job['tag']} as {path.name}: {len(record['circuits'])} circuits")


def submit(args) -> None:
    key = args.device
    if key in SHOTS:
        send_braket(key, bj.open_device(key))
        return
    if not (key or "").startswith("ibm_"):
        raise SystemExit(f"--submit needs --device: {', '.join(SHOTS)} or the name of an IBM device")
    os.environ["QFPO_IBM_BACKEND"] = key
    mine = [j for j in hj.load_manifest(IBM_EXPERIMENT)["jobs"] if j["device"] == key]
    refuse_same_day(mine, 2, lambda j: j["submitted_utc"])
    opened, backend = hj.device()
    pubs, order = ibm_pubs(backend)
    layout = [sorted({c.find_bit(q).index for i in c.data if i.operation.name not in ("barrier", "delay") for q in i.qubits}) for c, _, _ in pubs]
    facts = {"kind": "protocols", "order": order, "shots_per_circuit": IBM_SHOTS, "qubits": layout,
             "two_qubit_gates": [int(sum(n for g, n in c.count_ops().items() if g in ("cz", "ecr", "rzz"))) for c, _, _ in pubs]}
    hj.submit(IBM_EXPERIMENT, __file__, opened, backend, pubs, IBM_MAX_SECONDS, facts, again=bool(mine))


def analyse() -> None:
    done = 0
    for job, record in bj.to_analyse(EXPERIMENT, STEM):
        summary = bj.job_summary(EXPERIMENT, job, __file__)
        if record["state"] != "COMPLETED":
            hj.save_result(f"{STEM}_{job['tag']}", {"design": __doc__, "verdict": "the task failed", "reason": record.get("failure_reason"), **summary})
            continue
        result = analyse_counts(by_part([(r["part"], r["circuit"], r["counts"]) for r in record["circuits"]]), point_seed(41, 1))
        price = job["published"]["usd_per_shot"]
        rounds = result["bell"]["rounds_for_a_pass"]
        result["bell"]["usd_for_a_pass"] = None if rounds is None else round(job["task_fee_usd"] + rounds * price, 2)
        report(f"{job['device_name']}, job {job['tag']}", result)
        hj.save_result(f"{STEM}_{job['tag']}", {"design": __doc__, **result, "times": record.get("times"), **summary})
        done += 1
    for entry, record in hj.to_analyse(IBM_EXPERIMENT, STEM):
        flat = [(part, circuit, counts) for places, pub in zip(entry["order"], record["counts"]) for (part, circuit), counts in zip(places, pub)]
        result = analyse_counts(by_part(flat), point_seed(41, 1))
        report(f"{entry['device']}, job {entry['tag']}", result)
        hj.save_result(f"{STEM}_{entry['tag']}", {"design": __doc__, **result, **hj.job_summary(IBM_EXPERIMENT, entry, __file__)})
        done += 1
    if not done:
        print("nothing to analyse")


def main() -> None:
    parser = hj.parser(__doc__)
    parser.add_argument("--device", help="with --submit: a device of the plan or the name of an IBM device")
    args = hj.parse(parser)
    if args.plan:
        plan()
    elif args.dry_run:
        dry_run(args)
    elif args.submit:
        submit(args)
    elif args.status:
        bj.status(EXPERIMENT, bj.open_device)
        if hj.load_manifest(IBM_EXPERIMENT)["jobs"]:
            opened = hj.service()
            manifest = hj.load_manifest(IBM_EXPERIMENT)
            hj.refresh(manifest, opened)
            for entry in manifest["jobs"]:
                print(f"{entry['device']} {entry['tag']}: {entry['state']}, QPU seconds {entry['usage_s']}")
    elif args.collect:
        collect_braket(bj.open_device)
        if any(not e.get("archive") for e in hj.load_manifest(IBM_EXPERIMENT)["jobs"]):
            hj.collect(IBM_EXPERIMENT, hj.service())
        analyse()
    elif args.analyse:
        analyse()


if __name__ == "__main__":
    main()
