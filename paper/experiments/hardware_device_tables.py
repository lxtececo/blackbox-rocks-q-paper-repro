"""Tables and quoted figures of hardware round 13 (E39) and of the comparison of the devices.

Round 13 sent the circuit of round 2A to IQM Garnet, where the planned test was made, and to Rigetti
Cepheus-1-108Q. There a first job ended at the check of the plan with no main task, and a further job,
placed from a screen of the readout (amendment 2 of E39), made the test.
The script prints, for pasting into main.tex: the rows of the tables on Garnet and on Cepheus-1-108Q, the rows of the table
that sets the devices of rounds 2A, 4, 12 and 13 side by side, the rows of the table of the devices
in the platform's table, and the figures the text quotes. With ``--check`` it verifies instead that
every row is in main.tex character for character, that the section on round 13 and the section on
the devices side by side each hold every figure they quote, and that the main text holds the figures
it quotes from them.

Sources: the stored results of E14 (round 2A), E26 (round 4), E37 (round 12) and E39 with its raw
archives, the survey of 29 December 2026 (braket_device_survey.py) and the record of the IBM access
with IBM's list prices of that day (ibm_access_record.py). The lean of the nulls towards 0
is computed here from the raw counts of E39, and the errors of the screen by the value of the
neighbours from its stored shares. Neither is part of the plan of E39.
The list price of the IBM devices is their price of QPU time at the QPU time that a shot of round 4
used; the rounds themselves ran on an allocation without a charge.
Offline; sends nothing.
"""

from __future__ import annotations

import functools
import gzip
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime

from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from common import RESULTS
from hardware_ion_tables import one, power_of_ten, running, share, shots_of

MAIN_TEX = RESULTS.parent.parent / "main.tex"
SECTION_13 = r"\subsection{Round 13: round 2A on superconducting devices of two further vendors}"
SECTION_SIDE = r"\subsection{The devices side by side}"
SURVEY = "braket_device_survey_20261229.json"
ACCESS = "ibm_access_20261229.json"
#: round 13 on Rigetti Cepheus-1-108Q: the first job, the screen and the further job
CEPHEUS = {"first": "e39_braket_matched_null_rigetti-cepheus_20261229T110352Z.json",
           "screen": "e39_braket_matched_null_rigetti-cepheus_20261229T223441Z.json",
           "further": "e39_braket_matched_null_rigetti-cepheus_20261229T223634Z.json"}
EQUAL_TASKS, EQUAL_SHOTS = 15, 2000           # the main tasks of round 13: the design priced on every device
IBM_ROUND_SECONDS = (41, 124, 400, 37, 156, 310, 37, 48, 869, 850, 55)   # QPU time of rounds 1 to 11, as the paper lists it
BINDINGS = (("qaoa", r"Device, $(\gamma^\ast,\beta^\ast)$"), ("null_beta", r"Device, null $\beta = 0$"),
            ("null_gamma", r"Device, null $\gamma = 0$"))
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
         11: "eleven", 12: "twelve"}
IBM_QUBITS, IBM_NEIGHBOURS = 156, 3          # the heavy-hex lattice of the Heron processors, from the vendor
KIND = {"IonQ": "trapped ions", "AQT": "trapped ions", "IQM": "superconducting", "Rigetti": "superconducting",
        "QuEra": "neutral atoms"}
#: devices of the survey in the order of the paper's table, with what the paper has for each
SURVEYED = (("ionq-forte-enterprise-1", "round~12"), ("ionq-forte-1", "none"), ("aqt-ibex", "none"),
            ("iqm-garnet", "rounds~13, 14"), ("iqm-emerald", "round~14"), ("rigetti-cepheus", "rounds~13, 14"),
            ("quera-aquila", "round~15"))
DAYS = {"Weekdays": 5, "Everyday": 7}


def stamp(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


@functools.lru_cache(maxsize=1)
def problem() -> dict:
    import e39_braket_matched_null as e39

    return e39.e14.qaoa_problem()


def unrouted_cz() -> int:
    """CZ gates of the circuit when every pair of qubits is coupled: what the native gate costs before any routing."""
    from qiskit import transpile

    circuit = transpile(problem()["circuit"], basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=0)
    return int(circuit.count_ops()["cz"])


def percent(count: int, shots: int) -> str:
    """A count as a percentage with three decimals, a half rounded up, as the tables of rounds 2A and 4 write it."""
    return str((Decimal(100 * count) / Decimal(shots)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)) + r"\%"


def thousands(number: int) -> str:
    return f"{number:,}".replace(",", r"\,")


def money(amount) -> str:
    """Dollars with two decimals, a half rounded up."""
    return f"{Decimal(str(amount)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,}".replace(",", r"\,")


def plain(value: float, digits: int = 3) -> str:
    """A number with fixed decimals; one that rounds to zero carries no sign."""
    text = f"{value:.{digits}f}"
    return text.lstrip("-") if float(text) == 0 else text


def ibm_prices(d: dict) -> dict:
    """IBM's list prices a second, and the QPU time and the pay-as-you-go price of a shot of the job of round 4."""
    listed, job = d["ibm"]["list_prices"], d["4"]
    shots = 3 * job["shots"] + 2 * job["calibration_shots"]
    a_second = {plan: Decimal(listed[plan]["usd_per_minute"]) / 60 for plan in ("pay_as_you_go", "flex", "premium")}
    seconds = Decimal(str(job["job"]["usage_s"]))
    return {"a_second": a_second, "job_seconds": seconds, "job_shots": shots, "seconds_a_shot": seconds / shots,
            "a_shot": a_second["pay_as_you_go"] * seconds / shots}


def equal_cost(d: dict, usd_per_shot=None) -> Decimal:
    """List price of the design priced on every device: of its tasks and shots, or of its shots on an IBM device."""
    shots = EQUAL_TASKS * EQUAL_SHOTS
    if usd_per_shot is None:
        return ibm_prices(d)["a_shot"] * shots
    return EQUAL_TASKS * Decimal(str(d["survey"]["task_fee_usd"])) + shots * Decimal(str(usd_per_shot))


def archive_of(result: dict) -> dict:
    return json.loads(gzip.open(RESULTS / "raw" / result["job"]["archive"], "rt").read())


def paid(result: dict, task_fee) -> Decimal:
    """What the tasks that ran cost at the listed price: the fee and the shots of each, summed and then rounded.

    The ledger of a job (its ``cost_usd``) rounds every task to the cent first. A task that ends on half a cent
    loses it there: the two calibration tasks on Cepheus-1-108Q are 0.725 dollars each, 1.45 and not 1.44.
    """
    price = Decimal(str(result["job"]["published"]["usd_per_shot"]))
    ran = [task for task in archive_of(result)["tasks"] if task["state"] == "COMPLETED"]
    assert len(ran) == result["job"]["tasks"]["completed"]
    exact = sum(Decimal(str(task_fee)) + task["shots"] * price for task in ran)
    assert abs(exact - Decimal(str(result["job"]["cost_usd"]))) <= Decimal("0.005") * len(ran)
    return exact.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def load() -> dict:
    return {"2A": json.loads((RESULTS / "e14_ibm_hardware_controls_qaoa.json").read_text())["qaoa"],
            "4": one("e26_hardware_qaoa_replication_ibm_kingston_*.json"),
            "12": one("e37_ionq_matched_null_ionq-forte-enterprise-1_*.json"),
            "garnet": one("e39_braket_matched_null_iqm-garnet_*.json"),
            "cepheus": json.loads((RESULTS / CEPHEUS["first"]).read_text()),
            "screen": json.loads((RESULTS / CEPHEUS["screen"]).read_text()),
            "cepheus2": json.loads((RESULTS / CEPHEUS["further"]).read_text()),
            "survey": json.loads((RESULTS / SURVEY).read_text()),
            "ibm": json.loads((RESULTS / ACCESS).read_text())}


# --------------------------------------------------------------------------- round 13, IQM Garnet


def device_rows(result: dict) -> list:
    """The three device rows of the table on a device of round 13, in the columns of the tables of rounds 2A, 4 and 12."""
    out = []
    for name, label in BINDINGS:
        arm, valid = result["arms"][name], result["arms"][name]["feasible"]
        low, high = (100 * end for end in valid["ci95"])
        out.append(f"{label} & ${plain(arm['approx_ratio'])} \\pm {arm['approx_ratio_ci95']:.3f}$ & "
                   f"{share(valid['rate'], 3)} [{low:.2f}, {high:.2f}] & {share(arm['top']['rate'], 2)} & "
                   f"{shots_of(arm['ground']['count'])} & {shots_of(arm['optimum']['count'])} \\\\")
    return out


def lean(garnet: dict) -> dict:
    """Not in the plan of E39: how far the samples lean towards 0, and what independent bits with the same shares give."""
    import e39_braket_matched_null as e39

    n, energies, feasible = problem()["n"], problem()["energies"], problem()["masks"]["feasible"]
    lowest, mean = float(energies.min()), float(energies.mean())
    bits = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(float)
    ones_of_string = bits.sum(axis=1)
    ratio = lambda prob: float((mean - prob @ energies) / (mean - lowest))  # noqa: E731
    independent = lambda ones: np.prod(np.where(bits == 1, ones, 1 - ones), axis=1)  # noqa: E731
    pooled = {arm: Counter() for arm in e39.ARMS}
    for task in archive_of(garnet)["tasks"]:
        if task["label"] in pooled:
            pooled[task["label"]].update(e39.logical_counts(task, garnet["circuit"]["physical"]))
    out = {}
    for arm, counts in pooled.items():
        v = e39.e14.counts_vector(dict(counts), n)
        ones = (v @ bits) / v.sum()
        prob = independent(ones)
        out[arm] = {"ones": float(ones.mean()), "ratio": ratio(prob), "valid": float(prob[feasible].sum() * v.sum())}
    read = garnet["measured_readout"]
    p10, p01 = np.array(read["p_read1_given0"]), np.array(read["p_read0_given1"])
    ones = 0.5 * (1 - p01) + 0.5 * p10                   # uniform strings read with the measured errors
    prob = independent(ones)
    out["readout"] = {"ones": float(ones.mean()), "ratio": ratio(prob), "p10": float(p10.mean()), "p01": float(p01.mean())}
    out["by_ones"] = {w: float((mean - energies[ones_of_string == w].mean()) / (mean - lowest)) for w in (4, 10)}
    out["ideal_ones"] = float((problem()["ideal"]["qaoa"] @ bits).mean())
    return out


def timing(result: dict) -> dict:
    """From the times in the raw archive: the day, and how long the tasks took."""
    tasks = [task for task in archive_of(result)["tasks"] if task.get("times")]
    made, ended = [stamp(t["times"]["createdAt"]) for t in tasks], [stamp(t["times"]["endedAt"]) for t in tasks]
    days = {f"{s.day}~{s:%B %Y}" for s in made + ended}
    assert len(days) == 1, days
    return {"day": days.pop(), "tasks": len(tasks),
            "minutes": math.ceil((max(ended) - min(made)).total_seconds() / 60),
            "longest_s": math.ceil(max((e - m).total_seconds() for m, e in zip(made, ended)))}


def age(circuit: dict) -> float:
    """Seconds between the date of the listed figures and the read that planned the job."""
    return (stamp(circuit["figures_read_utc"]) - stamp(circuit["figures_updated"])).total_seconds()


def listing(values: list) -> str:
    return ", ".join(str(v) for v in values[:-1]) + f" and {values[-1]}"


def quoted_13(d: dict) -> dict:
    """Phrases of the section on round 13, built from the stored results."""
    import e39_braket_matched_null as e39

    g, c = d["garnet"], d["cepheus"]
    arms, tests, circuit, read = g["arms"], g["tests"], g["circuit"], g["measured_readout"]
    trained, pooled, kept = arms["qaoa"]["feasible"], tests["pooled_null_feasible"], tests["retained_fraction_of_feasible_excess"]
    per_task = {name: [t["constraint_satisfying"] for t in g["tasks"] if t["label"] == name] for name, _ in BINDINGS}
    run, bias = timing(g), lean(g)
    chance = e39.chances(problem(), arms["qaoa"]["shots"])
    garnet_survey = next(x for x in d["survey"]["devices"] if x["key"] == "iqm-garnet")
    expected = pooled["shots"] * tests["uniform_feasible_rate"]
    assert not g["job"]["analysis_code_changed_since_submission"] and read["passes"]
    assert max(circuit["exact_check_largest_difference"].values()) <= e39.EXACT
    out = {
        "plan, chances": f"a chance of {chance['0.1']:.2f} at a kept share of 0.10 and of {chance['0.05']:.2f} at 0.05",
        "garnet, circuit": f"{circuit['two_qubit_gates']} CZ gates and {circuit['pulses']} single-qubit pulses at depth "
                           f"{circuit['depth']}, on {len(circuit['physical'])} of the {garnet_survey['qubits']} qubits",
        "garnet, age of the figures": f"{WORDS[round(age(circuit) / 3600)]} hours old",
        "garnet, listed gates": f"the chance that no CZ gate fails is {circuit['listed']['p_no_two_qubit_error']:.2f}",
        "garnet, listed readout": f"all 18 bits are read correctly {circuit['listed']['p_all_bits_read_correctly']:.2f}",
        "garnet, tasks": f"The {run['tasks']} tasks were sent on {run['day']} and all had ended within "
                         f"{WORDS[run['minutes']]} minutes",
        "garnet, longest task": f"no task took more than {WORDS[run['longest_s']]} seconds",
        "garnet, check": f"the lowest share of a prepared value was {read['lowest_share_of_the_prepared_value']:.2f}",
        "garnet, readout error": rf"the mean readout error {100 * read['mean_assignment_error']:.1f}\%",
        "garnet, measured readout": f"all 18 bits are read correctly {read['p_all_bits_read_correctly']:.2f}",
        "garnet, cost": f"{paid(g, d['survey']['task_fee_usd'])}~dollars",
        "counts": f"{trained['count']} constraint-satisfying samples in the {arms['qaoa']['shots']:,} shots".replace(",", r"\,"),
        "null counts": f"against {pooled['count']} in the {pooled['shots']:,} shots of the two nulls".replace(",", r"\,"),
        "test": f"$p = {power_of_ten(g['test']['p'])}$",
        "kept share": rf"{round(100 * kept['estimate'])}\% of the ideal excess",
        "kept share, interval": rf"{round(100 * kept['ci95'][0])}\% to {round(100 * kept['ci95'][1])}\%",
        "per task, trained": listing(per_task["qaoa"]),
        "per task, mixer off": listing(per_task["null_beta"]),
        "per task, cost off": listing(per_task["null_gamma"]),
        "nulls, each": f"{arms['null_beta']['feasible']['count']} and {arms['null_gamma']['feasible']['count']}, "
                       f"$p = {tests['nulls_differ_fisher_p']:.2f}$",
        "nulls against uniform": f"{pooled['count']} where {expected:.1f} are expected, $p = {pooled['p_vs_uniform']:.4f}$",
        "nulls, ratios": f"{arms['null_beta']['approx_ratio']:.3f} and {arms['null_gamma']['approx_ratio']:.3f}",
        "lean, shares of ones": rf"{100 * bias['null_beta']['ones']:.1f}\% of its readings and of the null with the cost "
                                rf"off in {100 * bias['null_gamma']['ones']:.1f}\%",
        "lean, by ones": f"ratio {bias['by_ones'][4]:.2f}, among those with ten ${bias['by_ones'][10]:.2f}$",
        "lean, independent bits": f"{bias['null_beta']['ratio']:.3f} and {bias['null_gamma']['ratio']:.3f}",
        "lean, independent counts": f"{round(bias['null_beta']['valid'])} and {round(bias['null_gamma']['valid'])} "
                                    "constraint-satisfying samples",
        "lean, readout errors": rf"read as 0 in {100 * bias['readout']['p01']:.1f}\% of the cases and a 0 as 1 in "
                                rf"{100 * bias['readout']['p10']:.1f}\%",
        "lean, readout alone": rf"{100 * bias['readout']['ones']:.1f}\% ones and a ratio of {bias['readout']['ratio']:.3f}",
        "against uniform strings": rf"{arms['qaoa']['approx_ratio']:.3f} of the trained binding would read as "
                                   rf"{round(100 * arms['qaoa']['approx_ratio'] / arms['qaoa']['ideal_approx_ratio'])}\%",
        **cepheus_phrases(c, d["survey"]["task_fee_usd"]),
        **further_phrases(d),
    }
    return out


# --------------------------------------------------------------------------- round 13, Rigetti Cepheus-1-108Q


def cepheus_phrases(c: dict, task_fee: float) -> dict:
    import e39_braket_matched_null as e39

    circuit, read = c["circuit"], c["measured_readout"]
    native = json.loads(gzip.open(RESULTS / "raw" / circuit["native_archive"], "rt").read())
    p10, p01 = read["p_read1_given0"], read["p_read0_given1"]
    pattern = set(e39.PATTERN)
    zero_first = [k for k in range(len(p10)) if k not in pattern]            # prepared in 0 by the first task
    bad = sorted((k for k in zero_first if p10[k] > 0.25), key=lambda k: -p10[k])
    fidelity = [native["figures"]["qubits"][str(circuit["physical"][k])]["readout"] for k in bad]
    counts = {task["label"]: e39.logical_counts(task, circuit["physical"]) for task in archive_of(c)["tasks"]
              if task.get("counts") is not None}
    prepared = "".join("0" if k in pattern else "1" for k in range(len(p10) - 1, -1, -1))   # qubit 0 is the last character
    top, top_count = max(counts["cal_complement"].items(), key=lambda item: item[1])
    assert top == prepared and not read["passes"] and c["test"] is None
    main_tasks = c["job"]["tasks"]["planned"] - c["job"]["tasks"]["completed"]
    unsent = main_tasks * (task_fee + e39.SHOTS_PER_TASK * c["job"]["published"]["usd_per_shot"])
    return {
        "cepheus, day": f"The two calibration tasks ran on {timing(c)['day']}",
        "cepheus, circuit": f"{circuit['two_qubit_gates']} CZ gates and {circuit['pulses']} single-qubit pulses at depth "
                            f"{circuit['depth']}, on {len(circuit['qubits_used'])} qubits of a region of {len(circuit['region'])}",
        "cepheus, age of the figures": f"{WORDS[round(age(circuit) / 60)]} minutes old",
        "cepheus, listed gates": f"no CZ gate fails is {circuit['listed']['p_no_two_qubit_error']:.2f}",
        "cepheus, listed readout": f"all 18 bits are read correctly {circuit['listed']['p_all_bits_read_correctly']:.2f}",
        "cepheus, misread": f"{WORDS[len(bad)]} of the {WORDS[len(zero_first)]} qubits prepared in 0 were read as 1 in more than a "
                            f"quarter of the shots ({listing([f'{p10[k]:.2f}' for k in bad])} of them)",
        "cepheus, their listed readout": f"between {min(fidelity):.3f} and {max(fidelity):.3f}",
        "cepheus, the other task": f"more than {max(p10[k] for k in pattern):.2f} of the shots",
        "cepheus, most frequent string": f"{top_count} of the {read['shots']['cal_complement']:,} shots".replace(",", r"\,"),
        "cepheus, read 0 when 1": f"more than {max(p01):.2f}",
        "cepheus, lowest share": f"{read['lowest_share_of_the_prepared_value']:.3f} of the shots",
        "cepheus, measured readout": f"all 18 bits are read correctly is {read['p_all_bits_read_correctly']:.2f}",
        "cepheus, main tasks": f"the {main_tasks} main tasks",
        "cepheus, cost": f"{paid(c, task_fee)}~dollars",
        "cepheus, not spent": f"{unsent:.2f}~dollars",
    }


def screen_figures(screen: dict) -> dict:
    """Not in the plan of E39: the errors of the screen by the prepared value and by the value of the neighbours."""
    manifest = json.loads((RESULTS / "e39_submission.json").read_text())
    job = next(j for j in manifest["jobs"] if j.get("tag") == screen["job"]["tag"])
    even = set(job["ones"]["screen_even"])
    assert not even & set(job["ones"]["screen_odd"]) and sorted(even | set(job["ones"]["screen_odd"])) == job["qubits"]
    rows = screen["screen"]["qubits"]
    error = {"0, alike": [], "0, unlike": [], "1, alike": [], "1, unlike": []}
    for row in rows:
        as_one, as_zero = ("screen_even", "screen_odd") if row["qubit"] in even else ("screen_odd", "screen_even")
        error["0, alike"].append(1 - row["screen_zeros"])
        error["0, unlike"].append(1 - row[as_zero])
        error["1, alike"].append(1 - row["screen_ones"])
        error["1, unlike"].append(1 - row[as_one])
    return {"qubits": len(rows), "error": error, "above": screen["screen"]["qubits_at_or_above_a_floor"],
            "listed": [row["listed_readout_fidelity"] for row in rows]}


def further_phrases(d: dict) -> dict:
    """Phrases on the screen and on the further job on Cepheus-1-108Q (amendment 2 of E39)."""
    import e39_braket_matched_null as e39

    first, screen, c, fee = d["cepheus"], d["screen"], d["cepheus2"], d["survey"]["task_fee_usd"]
    arms, tests, circuit, read, placed = c["arms"], c["tests"], c["circuit"], c["measured_readout"], c["circuit"]["screen"]
    trained, pooled, kept = arms["qaoa"]["feasible"], tests["pooled_null_feasible"], tests["retained_fraction_of_feasible_excess"]
    per_task = {name: [t["constraint_satisfying"] for t in c["tasks"] if t["label"] == name] for name, _ in BINDINGS}
    seen, run, bias, sizes = screen_figures(screen), timing(c), lean(c), placed["region_size_by_floor"]
    median = lambda name: rf"{100 * float(np.median(seen['error'][name])):.1f}\%"  # noqa: E731
    over = lambda name, level: sum(e > level for e in seen["error"][name])  # noqa: E731
    created = lambda result: min(stamp(task["times"]["createdAt"]) for task in archive_of(result)["tasks"] if task.get("times"))  # noqa: E731
    hours = (created(screen) - created(first)).total_seconds() / 3600
    expected = pooled["shots"] * tests["uniform_feasible_rate"]
    assert placed["tag"] == screen["job"]["tag"] and c["test"]["rejects"] and read["passes"] and c["test"]["alpha"] == e39.ALPHA
    assert not c["job"]["analysis_code_changed_since_submission"]
    assert max(circuit["exact_check_largest_difference"].values()) <= e39.EXACT
    assert list(sizes) == ["0.95", "0.9", "0.85"] and sizes["0.95"] == sizes["0.9"] and sizes["0.85"] == len(circuit["region"])
    return {
        "screen, day": f"The screen ran on {timing(screen)['day']}, more than {WORDS[int(hours)]} hours after the first job",
        "screen, qubits and cost": f"all {seen['qubits']} qubits, for {paid(screen, fee)}~dollars",
        "screen, a 0 next to 0 and next to 1": f"a median of {median('0, alike')} of the shots when its neighbours were prepared in 0, "
                                               f"and of {median('0, unlike')} when they were prepared in 1",
        "screen, misread": f"{over('0, unlike', 0.25)} of the {seen['qubits']} qubits were read as 1 in more than a quarter of "
                           f"the shots and {over('0, unlike', 0.5)} in more than half",
        "screen, a 1": f"a median of {median('1, alike')} and {median('1, unlike')} of the shots",
        "screen, listed": f"a median readout fidelity of {float(np.median(seen['listed'])):.3f}",
        "screen, time": f"all four tasks of the screen ran within {WORDS[timing(screen)['minutes']]} minute",
        "screen, scores": f"{seen['above']['0.95']} had a score of at least 0.95, {seen['above']['0.9']} of at least 0.90 and "
                          f"{seen['above']['0.85']} of at least 0.85",
        "further, planned": f"planned {WORDS[round(placed['minutes_after_the_last_screen_task'])]} minutes after the screen",
        "further, floors": f"At the floors 0.95 and 0.90 the region had {sizes['0.95']} qubits; at 0.85 it reached its "
                           f"{sizes['0.85']}, among the {placed['qubits_at_or_above_the_floor']} qubits that passed",
        "further, circuit": f"{circuit['two_qubit_gates']} CZ gates and {circuit['pulses']} single-qubit pulses at depth "
                            f"{circuit['depth']}, on {len(circuit['qubits_used'])} qubits of that region",
        "further, gates more": f"{circuit['two_qubit_gates'] - first['circuit']['two_qubit_gates']} CZ gates more than the "
                               "circuit of the first job",
        "further, age of the figures": f"{WORDS[round(age(circuit) / 60)]} minutes old",
        "further, listed gates": f"no CZ gate fails is {circuit['listed']['p_no_two_qubit_error']:.2f}",
        "further, listed readout": f"all 18 bits are read correctly {circuit['listed']['p_all_bits_read_correctly']:.2f}",
        "further, readout from the screen": "from the screen the latter is "
                                            f"{float(np.prod(placed['mean_share_of_the_prepared_value'])):.2f}",
        "further, check": f"the lowest share of a prepared value was {read['lowest_share_of_the_prepared_value']:.3f} where "
                          f"the screen had {min(placed['lowest_share_of_the_prepared_value']):.3f} for these qubits",
        "further, readout error": rf"the mean readout error {100 * read['mean_assignment_error']:.1f}\%",
        "further, measured readout": f"all 18 bits are read correctly {read['p_all_bits_read_correctly']:.2f}",
        "further, tasks": f"The {run['tasks']} tasks all had ended within {WORDS[run['minutes']]} minutes",
        "further, cost": f"The job cost {paid(c, fee)}~dollars",
        "further, counts": f"{trained['count']} constraint-satisfying samples in the {arms['qaoa']['shots']:,} shots".replace(",", r"\,"),
        "further, null counts": f"against {pooled['count']} in the {pooled['shots']:,} shots of the two nulls".replace(",", r"\,"),
        "further, test": rf"$p = {power_of_ten(c['test']['p'])}$, with $\alpha = {c['test']['alpha']}$",
        "further, kept share": rf"{round(100 * kept['estimate'])}\% of the ideal excess",
        "further, kept share, interval": rf"{round(100 * kept['ci95'][0])}\% to {round(100 * kept['ci95'][1])}\%",
        "further, per task, trained": listing(per_task["qaoa"]),
        "further, per task, mixer off": listing(per_task["null_beta"]),
        "further, per task, cost off": listing(per_task["null_gamma"]),
        "further, nulls, each": f"{arms['null_beta']['feasible']['count']} and {arms['null_gamma']['feasible']['count']}, "
                                f"$p = {tests['nulls_differ_fisher_p']:.2f}$",
        "further, nulls against uniform": f"{pooled['count']} where {expected:.1f} are expected, $p = {pooled['p_vs_uniform']:.2f}$",
        "further, ratios": f"is {plain(arms['qaoa']['approx_ratio'])}, and that of the null with the mixer off "
                           f"{plain(arms['null_beta']['approx_ratio'])}",
        "further, ratio of the other null": f"has {plain(arms['null_gamma']['approx_ratio'])}",
        "further, shares of ones": rf"in {100 * bias['null_beta']['ones']:.1f}\% of its readings",
        "further, shares of ones, cost off": rf"has {100 * bias['null_gamma']['ones']:.1f}\%",
        "what the round shows, cepheus": rf"with {round(100 * kept['estimate'])}\% of the ideal excess kept and an interval "
                                         rf"that starts at {round(100 * kept['ci95'][0])}\%",
    }


# --------------------------------------------------------------------------- the devices side by side


def all_read(errors) -> float:
    return float(np.prod([1.0 - e for e in errors]))


def measured_read(read: dict) -> float:
    return float(np.prod([1.0 - (a + b) / 2 for a, b in zip(read["p_read1_given0"], read["p_read0_given1"])]))


def device_median(result: dict) -> float:
    """The median of the CZ fidelities that the service listed for all connections of the device when the job was planned."""
    figures = json.loads(gzip.open(RESULTS / "raw" / result["circuit"]["native_archive"], "rt").read())["figures"]
    return float(np.median([f for f in (figures.get("connections_listed") or figures["connections"]).values() if f is not None]))


def columns(d: dict) -> list:
    """One entry for each device the circuit was sent to, from the stored results. Cepheus-1-108Q: its further job."""
    a, b, ion, g, c = d["2A"], d["4"], d["12"], d["garnet"], d["cepheus2"]
    surveyed = {x["key"]: x for x in d["survey"]["devices"]}
    fidelity = ion["job"]["published"]["fidelity"]
    ibm_shot = f"{ibm_prices(d)['a_shot']:.5f}"
    priced = lambda result: {"price": f"{result['job']['published']['usd_per_shot']:g}",  # noqa: E731
                             "cost": f"{paid(result, d['survey']['task_fee_usd'])}",
                             "equal": money(equal_cost(d, result["job"]["published"]["usd_per_shot"]))}
    ibm = lambda block, calibration, read: {  # noqa: E731
        "vendor": "IBM", "kind": "superconducting", "size": f"{IBM_QUBITS}; up to {IBM_NEIGHBOURS}", "gate": "CZ",
        "suppression": "yes", "p_gates": calibration["p_no_two_qubit_error"],
        "fidelity": 1.0 - calibration["median_two_qubit_error"],
        "read_listed": all_read(calibration["reported_readout_error"]), "read_measured": measured_read(read),
        "arms": [block["arms"][name] for name, _ in BINDINGS], "tests": block["tests"], "price": ibm_shot, "cost": "none",
        "equal": money(equal_cost(d))}
    braket = lambda key: (f"{surveyed[key]['qubits']}; " + ("all others" if surveyed[key]["fully_connected"]  # noqa: E731
                                                            else f"up to {surveyed[key]['most_neighbours']}"))
    out = [
        {"round": "2A", "device": r"\texttt{ibm\_marrakesh}", "gates": a["two_qubit_gates"],
         **ibm(a, a["calibration"], a["calibration"]["measured"])},
        {"round": "4", "device": r"\texttt{ibm\_kingston}", "gates": b["circuit"]["two_qubit_gates"],
         **ibm(b, b["circuit"], b["measured_readout"])},
        {"round": "12", "device": "Forte Enterprise~1", "vendor": "IonQ", "kind": "trapped ions",
         "size": braket("ionq-forte-enterprise-1"), "fidelity": fidelity["2Q"],
         "gate": "ZZ", "gates": ion["gates"]["zz"], "suppression": "no", "p_gates": fidelity["2Q"] ** ion["gates"]["zz"],
         "read_listed": fidelity["spam"] ** 18, "read_measured": None, "arms": [ion["arms"]["trained"], ion["arms"]["null"]],
         "tests": {"feasible_qaoa_vs_pooled_null_fisher_p": ion["test"]["p"],
                   "retained_fraction_of_feasible_excess": ion["kept_share_of_ideal_excess"]}, **priced(ion)},
        {"round": "13", "device": "Garnet", "vendor": "IQM", "kind": "superconducting", "size": braket("iqm-garnet"), "gate": "CZ",
         "fidelity": device_median(g),
         "gates": g["circuit"]["two_qubit_gates"], "suppression": "no", "p_gates": g["circuit"]["listed"]["p_no_two_qubit_error"],
         "read_listed": g["circuit"]["listed"]["p_all_bits_read_correctly"],
         "read_measured": g["measured_readout"]["p_all_bits_read_correctly"],
         "arms": [g["arms"][name] for name, _ in BINDINGS], "tests": g["tests"], **priced(g)},
        {"round": "13", "device": "Cepheus-1-108Q", "vendor": "Rigetti", "kind": "superconducting", "size": braket("rigetti-cepheus"),
         "fidelity": device_median(c),
         "gate": "CZ", "gates": c["circuit"]["two_qubit_gates"], "suppression": "no",
         "p_gates": c["circuit"]["listed"]["p_no_two_qubit_error"],
         "read_listed": c["circuit"]["listed"]["p_all_bits_read_correctly"],
         "read_measured": c["measured_readout"]["p_all_bits_read_correctly"],
         "arms": [c["arms"][name] for name, _ in BINDINGS], "tests": c["tests"], **priced(c)},
    ]
    assert len(a["calibration"]["reported_readout_error"]) == len(b["circuit"]["reported_readout_error"]) == 18
    return out


def side_rows(cols: list) -> list:
    """The rows of the table that sets the devices side by side: one column for each device."""
    def row(label: str, cell) -> str:
        return f"{label} & " + " & ".join(cell(col) for col in cols) + r" \\"

    ran = lambda col, text: text(col) if col["arms"] else "-"  # noqa: E731
    nulls = lambda col: col["arms"][1:]  # noqa: E731
    pooled = lambda col: percent(sum(arm["feasible"]["count"] for arm in nulls(col)), sum(arm["shots"] for arm in nulls(col)))  # noqa: E731
    kept = lambda col: col["tests"]["retained_fraction_of_feasible_excess"]  # noqa: E731
    return [
        row("Round", lambda col: col["round"]),
        row("Device", lambda col: col["device"]),
        row("Vendor", lambda col: col["vendor"]),
        row("Kind of qubit", lambda col: col["kind"]),
        row("Qubits; neighbours of a qubit", lambda col: col["size"]),
        row("Two-qubit gates of the circuit", lambda col: f"{col['gates']} {col['gate']}"),
        row("Decoupling and twirling", lambda col: col["suppression"]),
        row("Listed: fidelity of a two-qubit gate", lambda col: f"{col['fidelity']:.3f}"),
        row("Listed: no two-qubit gate fails", lambda col: f"{col['p_gates']:.2f}"),
        row("Listed: all 18 bits read correctly", lambda col: f"{col['read_listed']:.2f}"),
        row("The same, measured in the job", lambda col: "not measured" if col["read_measured"] is None
            else f"{col['read_measured']:.2f}"),
        row("Shots of each binding", lambda col: thousands(col["arms"][0]["shots"]) if col["arms"] else "none sent"),
        row("Ratio $r$, trained", lambda col: ran(col, lambda c: f"${plain(c['arms'][0]['approx_ratio'])}$")),
        row("Ratio $r$, nulls", lambda col: ran(col, lambda c: ", ".join(f"${plain(arm['approx_ratio'])}$" for arm in nulls(c)))),
        row("Constraint-satisfying, trained", lambda col: ran(
            col, lambda c: percent(c["arms"][0]["feasible"]["count"], c["arms"][0]["shots"]))),
        row("Constraint-satisfying, nulls", lambda col: ran(col, pooled)),
        row("Planned test, $p$", lambda col: ran(col, lambda c: f"${power_of_ten(c['tests']['feasible_qaoa_vs_pooled_null_fisher_p'])}$")
            if col["arms"] else "not made"),
        row("Kept share of the excess", lambda col: ran(
            col, lambda c: f"{kept(c)['estimate']:.2f} [{kept(c)['ci95'][0]:.2f}, {kept(c)['ci95'][1]:.2f}]")),
        row("Paid for the job (USD)", lambda col: col["cost"]),
        row("List price of a shot (USD)", lambda col: col["price"]),
        row(rf"{thousands(EQUAL_TASKS * EQUAL_SHOTS)} shots at list prices (USD)", lambda col: col["equal"]),
    ]


def hours_a_week(windows: list) -> int:
    """The hours of a week in which the device runs tasks, from the windows the service lists."""
    seconds = lambda text: sum(int(part) * unit for part, unit in zip(text.split(":"), (3600, 60, 1)))  # noqa: E731
    total = 0.0
    for window in windows:
        length = seconds(window["to"]) - seconds(window["from"])
        total += DAYS.get(window["day"], 1) * (length + (1 if window["to"].endswith(":59") else 0))
    return round(total / 3600)


def duration(seconds: float) -> str:
    if seconds >= 0.01:
        return f"{seconds:g}\\,s"
    return f"{1e6 * seconds:.0f}\\,$\\mu$s"


def survey_rows(survey: dict) -> list:
    """The rows of the table of the devices in the platform's table: one column for each device, as listed on the day."""
    devices = {x["key"]: x for x in survey["devices"]}
    cols = [(devices[key], used) for key, used in SURVEYED]

    def row(label: str, cell) -> str:
        return f"{label} & " + " & ".join(cell(device, used) for device, used in cols) + r" \\"

    def gates(device: dict, _used) -> str:
        if device["kind"] == "analog":
            return "none: one drive for all atoms"
        return ", ".join(g.upper() for g in device["native_gates"] if g.lower() in ("gpi", "gpi2", "zz", "prx", "xx", "rz", "cz", "rx"))

    def two_qubit(device: dict, _used) -> str:
        listed = device["listed"]
        if "vendor_means" in listed:
            return f"{listed['vendor_means']['2Q']:.3f}"
        value = (listed.get("per_qubit_records") or {}).get("two_qubit_fidelity_median", {}).get("CZ")
        return "-" if value is None else f"{value:.3f}"

    def readout(device: dict, _used) -> str:
        listed = device["listed"]
        if "vendor_means" in listed:
            return f"{listed['vendor_means']['spam']:.3f}"
        value = (listed.get("per_qubit_records") or {}).get("one_qubit_fidelity_median", {}).get("READOUT")
        return "-" if value is None else f"{value:.3f}"

    def coherence(device: dict, _used) -> str:
        listed = device["listed"]
        if "vendor_timing_s" in listed:
            return f"{duration(listed['vendor_timing_s']['T1'])}; {duration(listed['vendor_timing_s']['T2'])}"
        records = listed.get("per_qubit_records") or {}
        if records.get("t1_median_s") is None:
            return "-"
        return f"{duration(records['t1_median_s'])}; {duration(records['t2_median_s'])}"

    def links(device: dict, _used) -> str:
        if device["kind"] == "analog":
            return "set by the positions"
        return "all pairs" if device["fully_connected"] else f"{device['connections']}; up to {device['most_neighbours']} a qubit"

    return [
        row("", lambda device, _: f"{device['provider']} {device['name']}".replace("IBEX ", "Ibex-")),
        row("Kind", lambda device, _: f"{'gates' if device['kind'] == 'gate' else 'analog'}, {KIND[device['provider']]}"),
        row("Qubits or sites", lambda device, _: str(device["qubits"])),
        row("Connections", links),
        row("Native gates", gates),
        row("Two-qubit fidelity", two_qubit),
        row("Readout fidelity", readout),
        row("$T_1$; $T_2$", coherence),
        row("Price of a shot (USD)", lambda device, _: f"{device['usd_per_shot']:g}"),
        row("Shots of a task", lambda device, _: f"{thousands(device['shots_range'][0])} to {thousands(device['shots_range'][1])}"),
        row("Hours a week", lambda device, _: str(hours_a_week(device["windows_utc"]))),
        row("State at the read", lambda device, _: device["status"].lower()),
        row("In this paper", lambda _, used: used),
    ]


def quoted_side(d: dict, cols: list) -> dict:
    """Phrases of the section that sets the devices side by side."""
    by = {col["device"]: col for col in cols}
    marrakesh, kingston, forte, garnet, cepheus = (by[name] for name in (
        r"\texttt{ibm\_marrakesh}", r"\texttt{ibm\_kingston}", "Forte Enterprise~1", "Garnet", "Cepheus-1-108Q"))
    kept = lambda col: col["tests"]["retained_fraction_of_feasible_excess"]["estimate"]  # noqa: E731
    product = lambda col: col["p_gates"] * (col["read_measured"] if col["read_measured"] is not None else col["read_listed"])  # noqa: E731
    g, ion, round_4 = d["garnet"], d["12"], d["4"]
    first, c2, fee = d["cepheus"], d["cepheus2"], d["survey"]["task_fee_usd"]
    survey = {x["key"]: x for x in d["survey"]["devices"]}
    ion_time, iqm = survey["ionq-forte-enterprise-1"]["listed"]["vendor_timing_s"], survey["iqm-garnet"]["listed"]["per_qubit_records"]
    run = timing(g)
    ion_shots = sum(arm["shots"] for arm in ion["arms"].values())
    garnet_shots = sum(sum(task["counts"].values()) for task in archive_of(g)["tasks"] if task.get("counts"))
    tasks_fee = d["survey"]["task_fee_usd"] * g["job"]["tasks"]["completed"]
    hours = {key: hours_a_week(survey[key]["windows_utc"]) for key, _ in SURVEYED}
    span = lambda col: col["tests"]["retained_fraction_of_feasible_excess"]["ci95"]  # noqa: E731
    read = g["measured_readout"]
    lean_factor = float(np.mean(read["p_read0_given1"]) / np.mean(read["p_read1_given0"]))
    read2 = c2["measured_readout"]
    cepheus_shots = sum(sum(task["counts"].values()) for task in archive_of(c2)["tasks"] if task.get("counts"))
    pct = lambda value: round(100 * value)  # noqa: E731
    assert cepheus_shots == garnet_shots and span(cepheus)[0] <= product(cepheus) <= span(cepheus)[1]
    assert round(float(np.mean(read2["p_read0_given1"]) / np.mean(read2["p_read1_given0"]))) == 2   # "about twice as often"
    floor = unrouted_cz()
    assert floor == 2 * forte["gates"], floor
    prices, access = ibm_prices(d), d["ibm"]
    listed, a_second = access["list_prices"], prices["a_second"]
    period_end, read_on = (datetime.fromisoformat(text) for text in (access["usage_period"]["end"], listed["read"]))
    per_shot = {"garnet": Decimal(garnet["price"]), "ion": Decimal(forte["price"]), "cepheus": Decimal(cepheus["price"])}
    assert access["plan"] == "open" and access["pricing_type"] == "free" and per_shot["cepheus"] < prices["a_shot"]
    free_minutes = int(re.search(r"(\d+) minutes", listed["open"]["terms"]).group(1))
    months = sum(IBM_ROUND_SECONDS) / 60 / free_minutes
    assert math.ceil(months) - months < 0.25 and prices["seconds_a_shot"] * EQUAL_TASKS * EQUAL_SHOTS < 60 * free_minutes
    return {
        "ibm, allocation": f"an allocation of {access['usage_allocation_seconds'] // 60} minutes of QPU time",
        "ibm, period": f"the year to {period_end.day}~{period_end:%B %Y}",
        "ibm, open plan": listed["open"]["terms"],
        "ibm, read": f"on {read_on.day}~{read_on:%B %Y}",
        "ibm, plans": f"{listed['pay_as_you_go']['usd_per_minute']}, {listed['flex']['usd_per_minute']} and "
                      f"{listed['premium']['usd_per_minute']}~dollars a minute",
        "ibm, a second": f"{money(a_second['pay_as_you_go'])}~dollars a second",
        "ibm, job of round 4": f"the job of round~4 is {money(a_second['pay_as_you_go'] * prices['job_seconds'])}~dollars",
        "ibm, all rounds": f"the {thousands(sum(IBM_ROUND_SECONDS))}\\,s of the eleven IBM rounds are "
                           f"{money(a_second['pay_as_you_go'] * sum(IBM_ROUND_SECONDS))}~dollars",
        "ibm, other plans": f"{money(a_second['flex'] * sum(IBM_ROUND_SECONDS))} and "
                            f"{money(a_second['premium'] * sum(IBM_ROUND_SECONDS))}~dollars",
        "ibm, a shot": f"{1000 * prices['seconds_a_shot']:.2f}\\,ms of QPU time, which is {prices['a_shot']:.5f}~dollars",
        "ibm, against the others": f"a shot on Garnet at {round(per_shot['garnet'] / prices['a_shot'])} times and a shot on "
                                   f"the trapped-ion device at {round(per_shot['ion'] / prices['a_shot'])} times",
        "equal, design": f"{EQUAL_TASKS} tasks of {thousands(EQUAL_SHOTS)} shots, {thousands(EQUAL_TASKS * EQUAL_SHOTS)} shots",
        "equal, QPU time": f"about {WORDS[round(prices['seconds_a_shot'] * EQUAL_TASKS * EQUAL_SHOTS)]} seconds of QPU time",
        "ibm, minutes of all rounds": f"{round(sum(IBM_ROUND_SECONDS) / 60)} minutes in all",
        "ibm, months of free minutes": f"almost {WORDS[math.ceil(months)]} months of them",
        "equal, costs": f"{marrakesh['equal']}~dollars on an IBM device, {cepheus['equal']} on Cepheus-1-108Q, "
                        f"{garnet['equal']} on Garnet and {forte['equal']} on the trapped-ion device",
        "gates before routing": f"two CZ gates elsewhere, {floor} in all",
        "gates from routing": f"the routing added {garnet['gates'] - floor}, {cepheus['gates'] - floor} and "
                              f"{marrakesh['gates'] - floor} CZ gates",
        "listed fidelities": f"{marrakesh['fidelity']:.3f}, {kingston['fidelity']:.3f}, {forte['fidelity']:.3f}, "
                             f"{garnet['fidelity']:.3f} and {cepheus['fidelity']:.3f}",
        "ion, minutes": running(ion)["span of the endings"],
        "ion, cost": f"{paid(ion, d['survey']['task_fee_usd'])}~dollars",
        "intervals": f"{span(forte)[0]:.2f} to {span(forte)[1]:.2f} against {span(garnet)[0]:.2f} to {span(garnet)[1]:.2f}",
        "lean of the readout": f"about {WORDS[round(lean_factor)]} times as often",
        "gates": f"{forte['gates']} two-qubit gates where every pair of qubits is coupled, {garnet['gates']} and "
                 f"{cepheus['gates']} where a qubit has up to four neighbours, and {marrakesh['gates']} where it has up to three",
        "products": f"{product(marrakesh):.2f}, {product(kingston):.2f}, {product(forte):.2f}, {product(garnet):.2f} and "
                    f"{product(cepheus):.2f}",
        "kept shares": f"{kept(marrakesh):.2f}, {kept(kingston):.2f}, {kept(forte):.2f}, {kept(garnet):.2f} and "
                       f"{kept(cepheus):.2f}",
        "ion, lower end": f"{forte['tests']['retained_fraction_of_feasible_excess']['ci95'][0]:.2f}",
        "ibm, readout errors": rf"{100 * d['2A']['calibration']['measured']['mean_assignment_error']:.1f}\% and "
                               rf"{100 * round_4['measured_readout']['mean_assignment_error']:.1f}\%",
        "garnet, readout error": rf"{100 * g['measured_readout']['mean_assignment_error']:.1f}\%",
        "nulls, ratios elsewhere": f"${min(arm['approx_ratio'] for col in (marrakesh, kingston, forte) for arm in col['arms'][1:]):.2f}$ "
                                   f"and ${max(arm['approx_ratio'] for col in (marrakesh, kingston, forte) for arm in col['arms'][1:]):.2f}$",
        "nulls, ratios on garnet": f"{garnet['arms'][1]['approx_ratio']:.2f} and {garnet['arms'][2]['approx_ratio']:.2f}",
        "listed coherence, ions": f"{ion_time['T1']:g}\\,s and {ion_time['T2']:g}\\,s",
        "listed coherence, garnet": f"{1e6 * iqm['t1_median_s']:.0f} and {1e6 * iqm['t2_median_s']:.0f}\\,$\\mu$s",
        "listed gate time, ions": f"{1e6 * ion_time['2Q']:.0f}\\,$\\mu$s",
        "ibm, speed": f"{thousands(round_4['shots'] * 3 + 2 * round_4['calibration_shots'])} shots in "
                      f"{round_4['job']['usage_s']:.0f}\\,s",
        "ion, shots": f"{thousands(ion_shots)} shots",
        "garnet, shots": f"{thousands(garnet_shots)} shots",
        "garnet, minutes": f"within {WORDS[run['minutes']]} minutes",
        "price ratio": f"{round(float(forte['price']) / float(garnet['price']))} times",
        "garnet, fee share": f"{tasks_fee:.2f} of the {paid(g, d['survey']['task_fee_usd'])}~dollars",
        "listed and measured readout": f"{garnet['read_listed']:.2f} listed and {garnet['read_measured']:.2f} measured on Garnet",
        "listed and measured readout, first job": f"{first['circuit']['listed']['p_all_bits_read_correctly']:.2f} listed and "
                                                  f"{first['measured_readout']['p_all_bits_read_correctly']:.2f} measured in the "
                                                  "first job",
        "listed and measured readout, further job": f"{cepheus['read_listed']:.2f} listed and {cepheus['read_measured']:.2f} "
                                                    "measured in the further job",
        "cepheus, ages of the figures": f"{WORDS[round(age(first['circuit']) / 60)]} and "
                                        f"{WORDS[round(age(c2['circuit']) / 60)]} minutes old",
        "cepheus, regions": f"gave {first['circuit']['two_qubit_gates']} CZ gates; the region of the further job, grown among "
                            f"the {c2['circuit']['screen']['qubits_at_or_above_the_floor']} qubits that passed the screen, "
                            f"gave {cepheus['gates']}",
        "cepheus, gates for the readout": f"cost {cepheus['gates'] - first['circuit']['two_qubit_gates']} gates",
        "cepheus, shots and time": f"{thousands(cepheus_shots)} shots as well, had all ended within "
                                   f"{WORDS[timing(c2)['minutes']]} minutes, for {paid(c2, fee)}~dollars",
        "cepheus, fee share": f"{fee * c2['job']['tasks']['completed']:.2f} of the {paid(c2, fee)} on Cepheus-1-108Q",
        "cepheus, readout error": rf"it was {100 * read2['mean_assignment_error']:.1f}\%",
        "nulls, ratios on cepheus": f"{plain(cepheus['arms'][1]['approx_ratio'], 2)} and "
                                    f"{plain(cepheus['arms'][2]['approx_ratio'], 2)}",
        "kept, range": rf"kept between {min(pct(kept(col)) for col in cols)}\% and {max(pct(kept(col)) for col in cols)}\% "
                       "of the signal",
        "hours a week": f"from {min(hours.values())} to {max(hours.values())} hours a week",
    }


def quoted_main(d: dict, cols: list) -> dict:
    """Phrases that the main text quotes on round 13 and on the devices: overview, glance, findings, methods, results, discussion."""
    by = {col["device"]: col for col in cols}
    marrakesh, kingston, forte, garnet, cepheus = (by[name] for name in (
        r"\texttt{ibm\_marrakesh}", r"\texttt{ibm\_kingston}", "Forte Enterprise~1", "Garnet", "Cepheus-1-108Q"))
    g, c, ion = d["garnet"], d["cepheus"], d["12"]
    c2, screen, fee = d["cepheus2"], d["screen"], d["survey"]["task_fee_usd"]
    trained, pooled = g["arms"]["qaoa"], g["tests"]["pooled_null_feasible"]
    trained2, pooled2 = c2["arms"]["qaoa"], c2["tests"]["pooled_null_feasible"]
    cell = lambda col: col["tests"]["retained_fraction_of_feasible_excess"]  # noqa: E731
    pct = lambda value: round(100 * value)  # noqa: E731
    kept, low, high = pct(cell(garnet)["estimate"]), pct(cell(garnet)["ci95"][0]), pct(cell(garnet)["ci95"][1])
    kept2, low2, high2 = pct(cell(cepheus)["estimate"]), pct(cell(cepheus)["ci95"][0]), pct(cell(cepheus)["ci95"][1])
    ion_kept, ion_low, ion_high = pct(cell(forte)["estimate"]), pct(cell(forte)["ci95"][0]), pct(cell(forte)["ci95"][1])
    superconducting = [marrakesh, kingston, garnet, cepheus]
    seen = screen_figures(screen)
    half = lambda name: rf"{100 * float(np.median(seen['error'][name])):.1f}\%"  # noqa: E731
    null_ratios = [arm["approx_ratio"] for col in (marrakesh, kingston, forte) for arm in col["arms"][1:]]
    garnet_shots = sum(sum(task["counts"].values()) for task in archive_of(g)["tasks"] if task.get("counts"))
    ion_shots = sum(arm["shots"] for arm in ion["arms"].values())
    read = c["measured_readout"]
    misread = sum(1 for k, p in enumerate(read["p_read1_given0"]) if p > 0.25)
    minutes = WORDS[round(age(c["circuit"]) / 60)]
    nulls = f"approximation ratios of {garnet['arms'][1]['approx_ratio']:.2f} and {garnet['arms'][2]['approx_ratio']:.2f}"
    return {
        "overview, gates": f"with {garnet['gates']} and {cepheus['gates']} two-qubit gates",
        "overview, counts": f"{trained['feasible']['count']} constraint-satisfying samples in {thousands(trained['shots'])} shots "
                            f"against {pooled['count']} in the {thousands(pooled['shots'])} null shots "
                            f"($p = {power_of_ten(g['test']['p'])}$)",
        "overview, kept share": rf"kept {kept}\% of the ideal excess (95\% interval {low}\% to {high}\%)",
        "glance and findings, kept shares": rf"kept {pct(cell(marrakesh)['estimate'])}\%, {pct(cell(kingston)['estimate'])}\%, "
                                            rf"{ion_kept}\%, {kept}\% and {kept2}\% of the ideal excess",
        "results, kept share": rf"the device kept {kept}\% ({low}\% to {high}\%)",
        "results and discussion, nulls": nulls,
        "methods, tasks": f"{g['job']['tasks']['completed']} tasks and {thousands(garnet_shots)} shots",
        "methods, cost": f"cost {paid(g, fee)}~dollars; on the second, the first job, the screen and the further job cost "
                         f"{paid(c, fee)}, {paid(screen, fee)} and {paid(c2, fee)}~dollars",
        "overview, further job": f"{trained2['feasible']['count']} such samples in {thousands(trained2['shots'])} shots against "
                                 f"{pooled2['count']} in the {thousands(pooled2['shots'])} null shots "
                                 rf"($p = {power_of_ten(c2['test']['p'])}$); the device kept {kept2}\% ({low2}\% to {high2}\%)",
        "results, further job": rf"($p = {power_of_ten(c2['test']['p'])}$ at $\alpha = {c2['test']['alpha']}$) and the device "
                                rf"kept {kept2}\% ({low2}\% to {high2}\%)",
        "results, gates on cepheus": f"the circuit has {cepheus['gates']} two-qubit gates there",
        "results, screen": rf"a median of {half('0, alike')} of the shots when its neighbours were prepared in 0 and of "
                           rf"{half('0, unlike')} when they were prepared in 1",
        "results, nulls on cepheus": f"scored {cepheus['arms'][1]['approx_ratio']:.2f} where the trained circuit scored "
                                     f"{cepheus['arms'][0]['approx_ratio']:.2f}",
        "discussion, screen": f"four tasks for {paid(screen, fee)}~dollars",
        "limitations, further job": rf"rejected with $p = {power_of_ten(c2['test']['p'])}$",
        "caption, the other jobs on cepheus": f"its first job and its screen cost {paid(c, fee)} and {paid(screen, fee)}~dollars",
        "finding, round 13, further job": rf"close to its threshold, with {kept2}\% of the ideal excess kept",
        "results, gates on garnet": f"the circuit has {garnet['gates']} two-qubit gates",
        "results, test": f"($p = {power_of_ten(g['test']['p'])}$) and the device kept",
        "results, gates on ions": f"are {forte['gates']} two-qubit gates on trapped ions",
        "results, gates before routing": f"In CZ gates they are {unrouted_cz()} before routing",
        "results, gates elsewhere": f"{garnet['gates']} and {cepheus['gates']} where a qubit has up to four neighbours and "
                                    f"{marrakesh['gates']} where it has up to three",
        "results, price": f"{round(float(forte['price']) / float(garnet['price']))} times the price of a shot",
        "results, against uniform strings": rf"scored {pct(trained['approx_ratio'] / trained['ideal_approx_ratio'])}\% of the ideal ratio",
        "results, against the nulls": rf"it kept {kept}\% of the ideal excess",
        "results, readout on cepheus": f"{c['measured_readout']['p_all_bits_read_correctly']:.2f} measured against "
                                       f"{c['circuit']['listed']['p_all_bits_read_correctly']:.2f} listed",
        "caption, ideal and uniform": f"are {trained['ideal_approx_ratio']:.3f} and {share(trained['feasible']['ideal_rate'], 2)} for the "
                                      f"noiseless trained circuit and 0 and {share(g['tests']['uniform_feasible_rate'], 3)} for uniform strings",
        "finding, round 12": rf"kept {ion_kept}\% of the ideal excess, with an interval from {ion_low}\% to {ion_high}\%",
        "finding, round 13": rf"rejected with {kept}\% of the ideal excess kept",
        "discussion, listed figures": f"Figures listed {minutes} minutes before the job",
        "discussion, misread": f"of which {WORDS[misread]} were then read wrongly in more than a quarter of the shots",
        "discussion, cost of the check": f"for {paid(c, d['survey']['task_fee_usd'])}~dollars",
        "discussion, gates": f"became {min(col['gates'] for col in superconducting)} to {max(col['gates'] for col in superconducting)} "
                             "two-qubit gates",
        "discussion, kept shares": rf"kept {min(pct(cell(col)['estimate']) for col in superconducting)}\% to "
                                   rf"{max(pct(cell(col)['estimate']) for col in superconducting)}\% of the ideal excess",
        "discussion, ions": rf"kept the most, {ion_kept}\%",
        "discussion, price": f"a shot cost {round(float(forte['price']) / float(garnet['price']))} times a shot",
        "discussion, shots": rf"{thousands(ion_shots)} shots leave an interval from {ion_low}\% to {ion_high}\%",
        "discussion, nulls elsewhere": f"within {max(abs(r) for r in null_ratios):.2f} of zero",
        "limitations, shots": f"One job of {thousands(garnet_shots)} shots",
        "overview, QPU seconds": listing(list(IBM_ROUND_SECONDS)) + r"\,s of QPU time",
        "contributions, QPU seconds": thousands(sum(IBM_ROUND_SECONDS)) + r"\,s",
        "methods, allocation": f"an allocation of {d['ibm']['usage_allocation_seconds'] // 60}~minutes of QPU time",
        "results, the same shots": f"{marrakesh['equal']}~dollars on an IBM device, {cepheus['equal']} on Cepheus-1-108Q, "
                                   f"{garnet['equal']} on Garnet and {forte['equal']} on the trapped-ion device",
        "caption, list price": f"{money(ibm_prices(d)['a_second']['pay_as_you_go'])}~dollars a second",
    }


def main() -> None:
    d = load()
    cols = columns(d)
    tables = {"round 13, IQM Garnet": device_rows(d["garnet"]),
              "round 13, Rigetti Cepheus-1-108Q, the further job": device_rows(d["cepheus2"]),
              "the devices side by side": side_rows(cols),
              "the devices of the platform's table": survey_rows(d["survey"])}
    elsewhere = quoted_main(d, cols)
    caption = {name: elsewhere.pop(name) for name in ("caption, the other jobs on cepheus", "caption, ideal and uniform")}
    sections = {SECTION_13: quoted_13(d), SECTION_SIDE: quoted_side(d, cols) | caption}
    if "--check" in sys.argv:
        text = MAIN_TEX.read_text()
        missing = [f"row of {name}: {row}" for name, rows in tables.items() for row in rows if row not in text]
        for title, phrases in sections.items():
            start = text.index(title)
            ends = [at for at in (text.find(r"\subsection{", start + 1), text.find(r"\end{supplement}", start)) if at > 0]
            section = " ".join(text[start:min(ends)].split())
            missing += [f"{title}: {name}: {phrase}" for name, phrase in phrases.items() if phrase not in section]
        opens = text.index(r"\begin{supplement}{hw}")
        outside = " ".join((text[:opens] + text[text.index(r"\end{supplement}", opens):]).split())
        missing += [f"the main text: {name}: {phrase}" for name, phrase in elsewhere.items() if phrase not in outside]
        for line in missing:
            print(f"NOT IN main.tex: {line}")
        total = (sum(len(rows) for rows in tables.values()) + sum(len(phrases) for phrases in sections.values())
                 + len(elsewhere))
        print(f"{total - len(missing)} of {total} rows and quoted figures of round 13 and of the devices side by side are in main.tex")
        raise SystemExit(1 if missing else 0)
    for name, rows in tables.items():
        print(f"% --- {name}")
        print("\n".join(rows))
    for title, phrases in {**sections, "the main text": elsewhere}.items():
        print(f"% --- quoted in {title}")
        print("\n".join(f"% {name}: {phrase}" for name, phrase in phrases.items()))


if __name__ == "__main__":
    main()
