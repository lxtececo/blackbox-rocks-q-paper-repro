"""The table of the eight devices of the hardware rounds, and a check of every count of rounds, jobs and devices.

Each row comes from the stored results and the raw counts, not from the text of the paper:
  jobs, QPU time   the submission records of E22 to E36 and E41; for rounds 1 and 2 the record of the service as the
                   methods section lists it (ROUNDS_1_AND_2), because those scripts stored no time
  shots            the sum of every stored histogram; round 1 and the training jobs of round 6 stored none
  cost             the list price: fee of each task and price of each shot, for IBM its price of a second of QPU time
  results          the kept share of round 2A, 4, 12 and 13, the protocols of round 14, the raw shots of round 15 and the
                   largest circuit that a planned or named comparison with a null told apart

    python device_overview.py            print the rows and the phrases
    python device_overview.py --check    every row and phrase stands in main.tex, and no phrase of an older count
Offline; sends nothing.
"""

from __future__ import annotations

import gzip
import json
import re
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from common import RESULTS
from hardware_device_tables import (ACCESS, IBM_NEIGHBOURS, IBM_QUBITS, IBM_ROUND_SECONDS, SURVEY, columns, load, money, paid,
                                    thousands)

MAIN_TEX = RESULTS.parent.parent / "main.tex"
DEVICES = ("ibm_marrakesh", "ibm_kingston", "ibm_fez", "ionq-forte-enterprise-1", "iqm-garnet", "iqm-emerald", "rigetti-cepheus",
           "quera-aquila")
NAMES = {"ibm_marrakesh": r"\texttt{ibm\_\allowbreak marrakesh}", "ibm_kingston": r"\texttt{ibm\_\allowbreak kingston}", "ibm_fez": r"\texttt{ibm\_fez}",
         "ionq-forte-enterprise-1": "Forte Enterprise~1", "iqm-garnet": "Garnet", "iqm-emerald": "Emerald",
         "rigetti-cepheus": "Cepheus-1-108Q", "quera-aquila": "Aquila"}
VENDOR = {"ibm": "IBM", "ionq": "IonQ", "iqm": "IQM", "rigetti": "Rigetti", "quera": "QuEra"}
ROUNDS_1_AND_2 = {1: 10, 2: 5}                                     # jobs; their QPU time is in IBM_ROUND_SECONDS
ROUND_OF = {"e22": 3, "e26": 4, "e27": 5, "e28": 6, "e29": 7, "e30": 8, "e33": 9, "e34": 10, "e36": 11, "e41ibm": 14}
PRICING, MOLECULES, PORTFOLIOS, FACILITIES, PROTOCOLS = "option pricing", "molecules", "portfolios", "facility location", "protocols"
PROBLEMS = {1: (PRICING, MOLECULES, FACILITIES), 2: (FACILITIES, PRICING, MOLECULES), 3: (PORTFOLIOS,), 4: (FACILITIES,), 5: (PRICING,),
            6: (PORTFOLIOS,), 7: (MOLECULES,), 8: (FACILITIES,), 9: (PORTFOLIOS,), 10: (PORTFOLIOS,), 11: (MOLECULES,), 12: (FACILITIES,),
            13: (FACILITIES,), 14: (PROTOCOLS,), 15: ("site selection",)}
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 8: "eight", 10: "ten", 11: "eleven", 14: "fourteen", 15: "fifteen"}


def result(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def raw(name: str):
    with gzip.open(RESULTS / "raw" / name, "rt") as file:
        return json.load(file)


def shots_in(node) -> int:
    """The sum of every histogram below a node: a mapping from texts of bits, or from numbers, to counts."""
    if isinstance(node, dict):
        if node and all(isinstance(v, (int, float)) for v in node.values()) and all(re.fullmatch(r"[01]+|\d+", k) for k in node):
            return int(sum(node.values()))
        return sum(shots_in(v) for v in node.values())
    return sum(shots_in(v) for v in node) if isinstance(node, list) else 0


def usage() -> dict:
    """Rounds, jobs, shots, seconds and list price of every device."""
    out = {key: {"rounds": set(), "jobs": 0, "shots": 0, "seconds": 0, "usd": Decimal(0)} for key in DEVICES}
    for number, jobs in ROUNDS_1_AND_2.items():
        out["ibm_marrakesh"]["rounds"].add(number)
        out["ibm_marrakesh"]["jobs"] += jobs
        out["ibm_marrakesh"]["seconds"] += IBM_ROUND_SECONDS[number - 1]
    for stem, number in ROUND_OF.items():
        jobs = result(f"{stem}_submission.json")["jobs"]
        jobs = list(jobs.values()) if isinstance(jobs, dict) else jobs
        for job in jobs:
            device = out[job.get("device") or job["backend"]]
            device["rounds"].add(number)
            device["jobs"] += 1
            device["seconds"] += round(job["usage_s"])
        if number <= len(IBM_ROUND_SECONDS):
            assert sum(round(job["usage_s"]) for job in jobs) == IBM_ROUND_SECONDS[number - 1], stem
    fee = result(SURVEY)["task_fee_usd"]
    for pattern, number in (("e37_ionq_matched_null_ionq*Z.json", 12), ("e39_braket_matched_null_*Z.json", 13),
                            ("e41_protocol_limits_*-*Z.json", 14), ("e40_aquila_site_selection_quera-aquila_*Z.json", 15)):
        for path in sorted(RESULTS.glob(pattern)):
            stored = json.loads(path.read_text())
            device = out[stored["job"]["device"]]
            device["rounds"].add(number)
            device["jobs"] += 1
            price = Decimal(str(stored["job"]["cost_usd"])).quantize(Decimal("0.01"))
            device["usd"] += paid(stored, fee) if number in (12, 13) else price
    a_second = Decimal(result(ACCESS)["list_prices"]["pay_as_you_go"]["usd_per_minute"]) / 60
    for key in DEVICES[:3]:
        out[key]["usd"] = a_second * out[key]["seconds"]
    skip = re.compile(r"sim|snapshot|program|native|_set|lucj_exact|uniform|e38_runs")
    for path in sorted((RESULTS / "raw").glob("*.json.gz")):
        if skip.search(path.name):
            continue
        stored = raw(path.name)
        device = stored.get("device") or stored.get("backend")
        out[device]["shots"] += shots_in(stored.get("counts") or stored.get("tasks") or stored.get("circuits") or [])
    return out


def listed_fidelity(cols: dict) -> dict:
    """Median two-qubit fidelity that the provider listed when a job was planned; for the ions the vendor's mean."""
    fez = result("e34_submission.json")["jobs"][0]["devices_of_the_plan"]
    figure = next(d for d in fez if d["device"] == "ibm_fez")
    emerald = raw(sorted(p.name for p in (RESULTS / "raw").glob("e41_iqm-emerald_*_set.json.gz"))[0])["listed_figures"]["properties"]["two_qubit"]
    return {"ibm_marrakesh": cols["2A"]["fidelity"], "ibm_kingston": cols["4"]["fidelity"],
            "ibm_fez": 1.0 - figure["median_two_qubit_error"], "ionq-forte-enterprise-1": cols["12"]["fidelity"],
            "iqm-garnet": cols["garnet"]["fidelity"], "iqm-emerald": statistics.median(pair["fCZ"] for pair in emerald.values() if "fCZ" in pair),
            "rigetti-cepheus": cols["cepheus"]["fidelity"]}


def protocols() -> dict:
    """The jobs of round 14 on each device, in the order of their days."""
    out: dict = {}
    for path in sorted(RESULTS.glob("e41_protocol_limits_*Z.json"), key=lambda p: p.stem.rsplit("_", 1)[1]):
        stored = json.loads(path.read_text())
        out.setdefault(stored["job"]["device"], []).append(stored)
    assert all(len(jobs) == 2 for jobs in out.values())
    return out


def largest() -> dict:
    """The circuit with the most two-qubit gates whose answer was better than its null: its qubits and its gates."""
    circuits = result("e22_hardware_portfolio_qaoa.json")["circuits"]
    n = max(c["n"] for c in circuits)
    out = {"ibm_marrakesh": (n, max(c["two_qubit_gates"] for c in circuits if c["n"] == n))}
    for key, name in (("ibm_kingston", "e33_summary.json"), ("ibm_fez", "e34_summary.json")):
        cells = result(name)["table"]
        cell = max(cells, key=lambda c: max(c["two_qubit_gates"]))
        assert cell["n"] == 24 and len(cells) == 10
        out[key] = (24, max(cell["two_qubit_gates"]))
    return out


def build() -> tuple:
    data = load()
    by_round = dict(zip(("2A", "4", "12", "garnet", "cepheus"), columns(data)))
    used, survey = usage(), {d["key"]: d for d in data["survey"]["devices"]}
    fidelity, round_14, big = listed_fidelity(by_round), protocols(), largest()
    one = {"ibm_marrakesh": by_round["2A"], "ibm_kingston": by_round["4"], "ionq-forte-enterprise-1": by_round["12"],
           "iqm-garnet": by_round["garnet"], "rigetti-cepheus": by_round["cepheus"]}
    for key, col in one.items():
        big.setdefault(key, (18, col["gates"]))
    site = result(sorted(p.name for p in RESULTS.glob("e40_aquila_site_selection_quera-aquila_*Z.json"))[0])["test"]["T1a"]

    def row(label: str, cell) -> str:
        return f"{label} & " + " & ".join(cell(key) for key in DEVICES) + r" \\"

    vendor = lambda key: VENDOR[re.split(r"[-_]", key)[0]]  # noqa: E731
    size = lambda key: (f"{IBM_QUBITS}; up to {IBM_NEIGHBOURS}" if key.startswith("ibm") else  # noqa: E731
                        "256 sites; by distance" if key == "quera-aquila" else
                        f"{survey[key]['qubits']}; " + ("all others" if survey[key]["fully_connected"] else f"up to {survey[key]['most_neighbours']}"))
    kind = {"IBM": "super\\-conducting", "IQM": "super\\-conducting", "Rigetti": "super\\-conducting", "IonQ": "trapped ions", "QuEra": "neutral atoms"}
    gate = {"IBM": "CZ", "IQM": "CZ", "Rigetti": "CZ", "IonQ": "ZZ", "QuEra": "none, one drive"}
    both = lambda key, value, failed="": ", ".join(value(job) + (r"$^{\circ}$" if failed and job["verdict"][failed] != "passed" else "")  # noqa: E731
                                                  for job in round_14[key]) if key in round_14 else "-"
    kept = lambda col: col["tests"]["retained_fraction_of_feasible_excess"]  # noqa: E731
    problems = lambda key: ", ".join(dict.fromkeys(p for number in sorted(used[key]["rounds"]) for p in PROBLEMS[number]))  # noqa: E731
    price = lambda key: f"{survey[key]['usd_per_shot']:g}"  # noqa: E731
    rows = [
        row("Device", NAMES.get),
        row("Vendor", vendor),
        row("Kind of qubit", lambda key: kind[vendor(key)]),
        row("Qubits; neighbours of a qubit", size),
        row("Native two-qubit gate", lambda key: gate[vendor(key)]),
        row("Its fidelity, as listed", lambda key: f"{fidelity[key]:.3f}" if key in fidelity else "-"),
        row("Hardware rounds", lambda key: ", ".join(map(str, sorted(used[key]["rounds"])))),
        row("Problems", problems),
        row("Jobs", lambda key: str(used[key]["jobs"])),
        row("Shots with stored counts", lambda key: thousands(used[key]["shots"])),
        row("QPU time (s)", lambda key: thousands(used[key]["seconds"]) if used[key]["seconds"] else "-"),
        row("All jobs at list prices (USD)", lambda key: money(used[key]["usd"])),
        row("List price of a shot (USD)", lambda key: "by time" if key.startswith("ibm") else price(key)),
        row("18-qubit circuit: two-qubit gates", lambda key: str(one[key]["gates"]) if key in one else "-"),
        row("Kept share of its ideal excess", lambda key: f"{kept(one[key])['estimate']:.2f} [{kept(one[key])['ci95'][0]:.2f}, {kept(one[key])['ci95'][1]:.2f}]"
            if key in one else "-"),
        row("Most two-qubit gates ahead of a null: qubits; gates", lambda key: f"{big[key][0]}; {thousands(big[key][1])}" if key in big else "-"),
        row("Bell test, $S$ (limit 2)", lambda key: both(key, lambda job: f"{job['bell']['quantum']['whole']['s']:.2f}", "bell")),
        row("Teleportation, mean fidelity (limit $2/3$)", lambda key: both(key, lambda job: f"{job['teleport']['quantum']['fidelity']:.3f}", "teleport")),
        row("Longest entangled chain, links of 6", lambda key: both(key, lambda job: str(job["chain"]["quantum"]["reach"]), "chain")),
        row("Site selection: optimal raw shots; on the simulator",
            lambda key: rf"{100 * site['first']['mean']:.0f}\%; {100 * site['second']['mean']:.0f}\%" if key == "quera-aquila" else "-"),
    ]
    return rows, used, one, round_14


def phrases(used: dict, one: dict, round_14: dict) -> dict:
    """Counts that the paper states in words or in totals; each has to stand in main.tex."""
    rounds = sorted(set().union(*(u["rounds"] for u in used.values())))
    assert rounds == list(range(1, 16))
    ibm = [used[key] for key in DEVICES[:3]]
    others = sum((used[key]["usd"] for key in DEVICES[3:]), Decimal(0))
    vendors = len({re.split(r"[-_]", key)[0] for key in used})
    seconds = sum(u["seconds"] for u in ibm)
    shared = sorted(set(one) & set(round_14))
    assert shared == ["ibm_kingston", "iqm-garnet", "rigetti-cepheus"]
    return {
        "rounds": f"{WORDS[len(rounds)]} hardware",
        "devices and vendors": f"{WORDS[len(used)]} devices of {WORDS[vendors]} vendors",
        "devices of the one circuit": f"{WORDS[len(one)]} devices of {WORDS[len({re.split(r'[-_]', k)[0] for k in one})]} vendors",
        "devices of round 14": f"{WORDS[len(round_14)]} devices of {WORDS[len({re.split(r'[-_]', k)[0] for k in round_14})]} vendors",
        "QPU time in all": f"{thousands(seconds)}\\,s on IBM devices",
        "list price of the QPU time": f"{money(sum((u['usd'] for u in ibm), Decimal(0)))}~dollars",
        "cost of the others": f"{money(others)}~dollars",
        "jobs in all": f"{sum(u['jobs'] for u in used.values())} jobs",
    }


#: counts of earlier versions of the paper; none may be left
STALE = (r"\b(?:thirteen|fourteen) hardware\s+rounds", r"seven devices of (?:four|five) vendors", r"nine devices", r"planned, P3", r"\bP3 (?:runs|repeats|uses|can)\b",
         r"E1 to~?E4[1-6]\b", r"AQT Ibex Q1")


def main() -> None:
    rows, used, one, round_14 = build()
    quoted = phrases(used, one, round_14)
    if "--check" not in sys.argv:
        print("\n".join(rows))
        print("\n".join(f"% {name}: {phrase}" for name, phrase in quoted.items()))
        return
    text = MAIN_TEX.read_text()
    flat = " ".join(text.split())
    wrong = [f"NOT IN main.tex: {row}" for row in rows if row not in text]
    wrong += [f"NOT IN main.tex: {name}: {phrase}" for name, phrase in quoted.items() if phrase not in flat]
    wrong += [f"OLD COUNT in main.tex: {found.group(0)}" for pattern in STALE for found in re.finditer(pattern, flat)]
    total = len(rows) + len(quoted)
    print("\n".join(wrong) or f"{total} of {total} rows and counts of the {len(used)} devices stand in main.tex, and no older count")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
