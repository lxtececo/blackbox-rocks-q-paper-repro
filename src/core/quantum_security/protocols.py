"""The circuits of each protocol, and what their counts say.

Every protocol runs as two arms. ``quantum`` is the protocol. ``control`` is the same circuit with the
angle zero where the protocol creates superposition, so without entanglement: it can reach the classical
limit and never pass it. All circuits of a protocol have the same gates at the same places and differ in
angles only. A device compiles them once, so every setting and the control run on the same qubits.
Corrections that a protocol sends as classical bits are applied to the counts, so no device needs to act
on a measurement while a circuit runs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import numpy as np
from qiskit import QuantumCircuit

from core.quantum_security import rates

QUANTUM, CONTROL = "quantum", "control"
Bits = Tuple[int, ...]
_RIGHT = math.pi / 2


@dataclass
class Plan:
    """Circuits to measure, with what each of them means (``tags``, in the same order)."""

    circuits: List[QuantumCircuit]
    tags: List[Dict[str, Any]]
    qubits: int
    meta: Dict[str, Any] = field(default_factory=dict)

    def arms(self, counts: Sequence[Dict[str, int]], arm: str) -> Iterator[Tuple[Dict[str, Any], Dict[str, int]]]:
        return ((tag, count) for tag, count in zip(self.tags, counts) if tag["arm"] == arm)


def _shots(counts: Dict[str, int]) -> Iterator[Tuple[Bits, int]]:
    """``(bits, times)`` with bit 0 first."""
    for word, times in counts.items():
        yield tuple(int(c) for c in reversed(word.replace(" ", ""))), int(times)


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _arm_names(control: bool) -> Tuple[str, ...]:
    return (QUANTUM, CONTROL) if control else (QUANTUM,)


# --------------------------------------------------------------------------- key exchange (BB84)


#: Positions of one key exchange. With 64 every combination of bit and bases comes equally often, for each
#: quarter of the positions that is attacked, so no luck of the draw enters the error rate.
POSITIONS = 64


def key_exchange(links: int, eavesdropped: float, seed: int, control: bool = True) -> Plan:
    """Bits in two bases on ``links`` qubits at a time; a share of them passes an eavesdropper.

    She measures in a basis of her choice and sends on what she found. Her result is written to a qubit of
    its own, which is the same as measuring on the way. The control sends and reads in one basis only, as a
    classical link does."""
    tapped = round(4 * eavesdropped) * POSITIONS // 4
    rows = [dict(zip(("bit", "alice", "bob", "eve"), combo), attacked=True)
            for combo in product((0, 1), repeat=4)] * (tapped // 16)
    rows += [dict(zip(("bit", "alice", "bob"), combo), eve=0, attacked=False)
             for combo in product((0, 1), repeat=3)] * ((POSITIONS - tapped) // 8)
    rng = np.random.default_rng(seed)
    # Tapped bits are spread evenly over the circuits, because each needs a qubit more.
    read, free = (iter(rng.permutation(n)) for n in (tapped, POSITIONS - tapped))
    order = [next(read) if (k + 1) * tapped // POSITIONS > k * tapped // POSITIONS else tapped + next(free)
             for k in range(POSITIONS)]
    circuits, tags, width = [], [], 0
    for arm in _arm_names(control):
        one_basis = {} if arm == QUANTUM else {"alice": 0, "bob": 0, "eve": 0}
        for start in range(0, POSITIONS, links):
            sent = [{**rows[k], **one_basis} for k in order[start:start + links]]
            spies = [i for i, row in enumerate(sent) if row["attacked"]]
            qc = QuantumCircuit(links + len(spies), links + len(spies))
            for i, row in enumerate(sent):
                # One turn prepares each of the four states: 0, 1, + and -.
                qc.ry(math.pi * row["bit"] if not row["alice"] else _RIGHT - math.pi * row["bit"], i)
            qc.barrier()
            for j, i in enumerate(spies):
                qc.ry(-_RIGHT * sent[i]["eve"], i)
                qc.cx(i, links + j)
                qc.ry(_RIGHT * sent[i]["eve"], i)
                sent[i]["reads"] = links + j
            qc.barrier()
            for i, row in enumerate(sent):
                qc.ry(-_RIGHT * row["bob"], i)
            qc.measure(range(qc.num_qubits), range(qc.num_qubits))
            circuits.append(qc)
            tags.append({"arm": arm, "rows": sent, "crossed": {i: 1 for i in range(links)}})
            width = max(width, qc.num_qubits)
    return Plan(circuits, tags, width, {"links": links})


def read_key_exchange(plan: Plan, counts: Sequence[Dict[str, int]], arm: str) -> Dict[str, Any]:
    """Errors of the sifted bits by basis and by attack, and what the eavesdropper read."""
    errors = {(b, a): 0 for b in (0, 1) for a in (False, True)}
    total = dict(errors)
    sent = known = tapped = 0
    for tag, measured in plan.arms(counts, arm):
        for word, times in _shots(measured):
            for i, row in enumerate(tag["rows"]):
                sent += times
                if row["alice"] != row["bob"]:
                    continue
                place = (row["alice"], row["attacked"])
                total[place] += times
                errors[place] += times * (word[i] != row["bit"])
                if row["attacked"]:
                    tapped += times
                    known += times * (word[row["reads"]] == row["bit"])

    def share(places: Sequence[Tuple[int, bool]]) -> Dict[str, Any]:
        wrong, all_ = sum(errors[p] for p in places), sum(total[p] for p in places)
        low, high = rates.wilson(wrong, all_)
        return {"errors": wrong, "bits": all_, "rate": wrong / all_ if all_ else None, "low": low, "high": high}

    return {
        "sent": sent,
        "sifted": sum(total.values()),
        "error": share(list(total)),
        "error_z": share([(0, False), (0, True)]),
        "error_x": share([(1, False), (1, True)]),
        "attacked": share([(0, True), (1, True)]),
        "untouched": share([(0, False), (1, False)]),
        "eavesdropper_knows": known / tapped if tapped else None,
    }


# --------------------------------------------------------------------------- pairs, Bell test, chain

#: Direction of a measurement in the plane of Z and X, as an angle: 0 is Z, a right angle is X.
_ALICE = {"0": 0.0, "1": _RIGHT}
_BOB = {"0": math.pi / 4, "1": -math.pi / 4}


def _superposition(qc: QuantumCircuit, qubit: int, arm: str) -> None:
    """From 0 to an equal superposition, or the same gate with the angle zero."""
    qc.ry(_RIGHT if arm == QUANTUM else 0.0, qubit)


def _pair(qc: QuantumCircuit, a: int, b: int, arm: str) -> None:
    _superposition(qc, a, arm)
    qc.cx(a, b)


def bell_test(pairs: int, control: bool = True) -> Plan:
    """``pairs`` entangled pairs side by side: two settings that make a key, four that test S."""
    circuits, tags = [], []
    settings: List[Tuple[str, float, float]] = [("ZZ", 0.0, 0.0), ("XX", _RIGHT, _RIGHT)]
    settings += [(f"A{a}B{b}", _ALICE[a], _BOB[b]) for a, b in product("01", "01")]
    for arm, (name, left, right) in product(_arm_names(control), settings):
        qc = QuantumCircuit(2 * pairs, 2 * pairs)
        for k in range(pairs):
            _pair(qc, 2 * k, 2 * k + 1, arm)
        qc.barrier()
        for k in range(pairs):
            qc.ry(-left, 2 * k)
            qc.ry(-right, 2 * k + 1)
        qc.measure(range(2 * pairs), range(2 * pairs))
        circuits.append(qc)
        tags.append({"arm": arm, "setting": name, "crossed": {2 * k + 1: 1 for k in range(pairs)}})
    return Plan(circuits, tags, 2 * pairs, {"pairs": pairs})


def read_bell_test(plan: Plan, counts: Sequence[Dict[str, int]], arm: str) -> Dict[str, Any]:
    """S and the two error rates: for each pair and over all pairs."""
    pairs = plan.meta["pairs"]
    same = {}
    for tag, measured in plan.arms(counts, arm):
        agree, total = [0] * pairs, 0
        for word, times in _shots(measured):
            total += times
            for k in range(pairs):
                agree[k] += times * (word[2 * k] == word[2 * k + 1])
        same[tag["setting"]] = (agree, total)

    def correlation(name: str, k: int) -> float:
        agree, total = same[name]
        return 2.0 * agree[k] / total - 1.0

    def chsh(k: int) -> float:
        return correlation("A0B0", k) + correlation("A0B1", k) + correlation("A1B0", k) - correlation("A1B1", k)

    each = [chsh(k) for k in range(pairs)]
    variance = sum(
        (1.0 - correlation(name, k) ** 2) / same[name][1] for name in ("A0B0", "A0B1", "A1B0", "A1B1") for k in range(pairs)
    ) / pairs ** 2

    def error(name: str) -> Dict[str, Any]:
        agree, total = same[name]
        wrong, all_ = total * pairs - sum(agree), total * pairs
        low, high = rates.wilson(wrong, all_)
        return {"errors": wrong, "bits": all_, "rate": wrong / all_, "low": low, "high": high}

    return {
        "s": _mean(each), "s_error": math.sqrt(max(variance, 0.0)), "s_each": each,
        "correlations": {name: _mean([correlation(name, k) for k in range(pairs)]) for name in ("A0B0", "A0B1", "A1B0", "A1B1")},
        "error_z": error("ZZ"), "error_x": error("XX"),
    }


def repeater_chain(links: Sequence[int], control: bool = True) -> Plan:
    """One entangled pair for each link, joined at the nodes; the two ends are read in Z, X and Y.

    The pairs lie on a line of qubits, and every neighbouring pair of qubits meets once: the depth does
    not grow with the number of links."""
    circuits, tags = [], []
    for arm, k, basis in product(_arm_names(control), links, "ZXY"):
        n = 2 * k
        qc = QuantumCircuit(n, n)
        for i in range(k):
            _pair(qc, 2 * i, 2 * i + 1, arm)
        for i in range(k - 1):
            qc.cx(2 * i + 1, 2 * i + 2)
            qc.h(2 * i + 1)
        for end in (0, n - 1):
            qc.rz(-_RIGHT if basis == "Y" else 0.0, end)
            qc.ry(0.0 if basis == "Z" else -_RIGHT, end)
        qc.measure(range(n), range(n))
        circuits.append(qc)
        tags.append({"arm": arm, "links": k, "basis": basis, "crossed": {n - 1: k}})
    return Plan(circuits, tags, 2 * max(links), {"links": list(links)})


def read_repeater_chain(plan: Plan, counts: Sequence[Dict[str, int]], arm: str) -> List[Dict[str, Any]]:
    """Fidelity of the pair between the two ends, for each number of links."""
    measured: Dict[Tuple[int, str], Tuple[int, int]] = {}
    for tag, count in plan.arms(counts, arm):
        k, wrong, total = tag["links"], 0, 0
        for word, times in _shots(count):
            phase = sum(word[2 * i + 1] for i in range(k - 1)) % 2
            parity = sum(word[2 * i + 2] for i in range(k - 1)) % 2
            flip = {"Z": parity, "X": phase, "Y": parity ^ phase ^ 1}[tag["basis"]]
            total += times
            wrong += times * (word[0] ^ word[2 * k - 1] ^ flip)
        measured[(k, tag["basis"])] = (wrong, total)
    rows = []
    for k in plan.meta["links"]:
        q = {basis: measured[(k, basis)][0] / measured[(k, basis)][1] for basis in "ZXY"}
        spread = sum(q[b] * (1.0 - q[b]) / measured[(k, b)][1] for b in "ZXY")
        rows.append({
            "links": k, "fidelity": 1.0 - sum(q.values()) / 2.0, "fidelity_error": math.sqrt(spread) / 2.0,
            "error_z": q["Z"], "error_x": q["X"], "error_y": q["Y"],
            "key_fraction": rates.key_fraction(q["Z"], q["X"]),
        })
    return rows


# --------------------------------------------------------------------------- teleportation

#: Each state as two turns of 0: first about Y, then about Z.
_STATES = {"0": (0.0, 0.0), "1": (math.pi, 0.0), "+": (_RIGHT, 0.0), "-": (-_RIGHT, 0.0), "+i": (_RIGHT, _RIGHT), "-i": (-_RIGHT, _RIGHT)}


def teleportation(control: bool = True) -> Plan:
    """Six states, whose average is the average over all states, sent over one pair."""
    circuits, tags = [], []
    for arm, (state, (tilt, turn)) in product(_arm_names(control), _STATES.items()):
        qc = QuantumCircuit(3, 3)
        qc.ry(tilt, 0)
        qc.rz(turn, 0)
        _pair(qc, 1, 2, arm)
        qc.barrier()
        qc.cx(0, 1)
        qc.h(0)
        qc.rz(-turn, 2)
        qc.ry(-tilt, 2)
        qc.measure(range(3), range(3))
        circuits.append(qc)
        tags.append({"arm": arm, "state": state, "crossed": {2: 1}})
    return Plan(circuits, tags, 3)


def read_teleportation(plan: Plan, counts: Sequence[Dict[str, int]], arm: str) -> Dict[str, Any]:
    each, spread = {}, 0.0
    for tag, measured in plan.arms(counts, arm):
        state, good, total = tag["state"], 0, 0
        for (phase, parity, out), times in _shots(measured):
            flip = parity if state in "01" else phase if state in "+-" else parity ^ phase
            total += times
            good += times * (out ^ flip == 0)
        each[state] = good / total
        spread += each[state] * (1.0 - each[state]) / total
    return {"fidelity": _mean(list(each.values())), "fidelity_error": math.sqrt(spread) / len(each), "each": each}


# --------------------------------------------------------------------------- order finding for 15

#: Outcomes of the three counting qubits that give the order 4 of 2 modulo 15: 2/8 and 6/8.
_ORDER_FOUND = (2, 6)


def order_finding(control: bool = True) -> Plan:
    """Powers of 2 modulo 15 on four qubits, and a Fourier transform on three.

    The multiplications are written for the values 1, 2, 4 and 8 only, which takes knowledge that an
    attacker of a large number does not have."""
    circuits, tags = [], []
    for arm in _arm_names(control):
        qc = QuantumCircuit(7, 3)
        for k in range(3):
            _superposition(qc, k, arm)
        qc.x(3)  # the number 1
        # Times 4, controlled by the second counting qubit: 1 becomes 4.
        qc.cx(1, 3)
        qc.cx(1, 5)
        # Times 2, controlled by the first: 1 becomes 2, and 4 becomes 8. The short form of the Toffoli gate
        # turns the phase of every branch it acts on by the same angle, which one gate takes back.
        for low in (3, 5):
            qc.rccx(0, low, low + 1)
            qc.cx(low + 1, low)
        qc.s(0)
        # Times 16 is times 1: the third counting qubit controls nothing.
        qc.barrier()
        qc.h(2)
        qc.cp(-math.pi / 2, 2, 1)
        qc.h(1)
        qc.cp(-math.pi / 4, 2, 0)
        qc.cp(-math.pi / 2, 1, 0)
        qc.h(0)
        qc.measure([2, 1, 0], [0, 1, 2])
        circuits.append(qc)
        tags.append({"arm": arm})
    return Plan(circuits, tags, 7)


def read_order_finding(plan: Plan, counts: Sequence[Dict[str, int]], arm: str) -> Dict[str, Any]:
    seen = [0] * 8
    for _, measured in plan.arms(counts, arm):
        for (a, b, c), times in _shots(measured):
            seen[a + 2 * b + 4 * c] += times
    total = sum(seen)
    share = sum(seen[y] for y in _ORDER_FOUND) / total
    return {"share": share, "share_error": math.sqrt(share * (1.0 - share) / total), "outcomes": [n / total for n in seen], "shots": total}


# --------------------------------------------------------------------------- random numbers


def random_numbers(qubits: int, control: bool = True) -> Plan:
    circuits, tags = [], []
    for arm in _arm_names(control):
        qc = QuantumCircuit(qubits, qubits)
        if arm == QUANTUM:
            qc.h(range(qubits))
        qc.measure(range(qubits), range(qubits))
        circuits.append(qc)
        tags.append({"arm": arm})
    return Plan(circuits, tags, qubits)


# --------------------------------------------------------------------------- the link in a simulation


def noisy(plan: Plan, counts: Sequence[Dict[str, int]], q: float, rng: np.random.Generator) -> List[Dict[str, int]]:
    """Counts as links with the error rate ``q`` would return them.

    A depolarizing link flips the result of a measured qubit with the probability ``q``, whatever the
    basis. ``crossed`` in a tag names the results behind a link, and how many links they crossed."""
    if q <= 0.0:
        return [dict(c) for c in counts]
    out = []
    for tag, measured in zip(plan.tags, counts):
        crossed = tag.get("crossed") or {}
        places = list(crossed)
        chance = np.array([rates.chained_error(q, crossed[i]) for i in places])
        mixed: Dict[str, int] = {}
        for bits, times in sorted(_shots(measured)):  # a fixed order, so a seed gives the same run on every machine
            words = np.tile(np.array(bits, dtype=int), (times, 1))
            words[:, places] ^= (rng.random((times, len(places))) < chance).astype(int)
            for row in words:
                name = "".join(map(str, row[::-1]))
                mixed[name] = mixed.get(name, 0) + 1
        out.append(mixed)
    return out
