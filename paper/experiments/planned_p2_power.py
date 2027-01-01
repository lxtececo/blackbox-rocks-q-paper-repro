"""What 2,400 shots can decide in hardware round 12 (planned as P2; its repeat P3 on a second device was dropped).

P2 repeats the test of rounds 2A and 4 on a trapped-ion device: one QAOA
circuit bound with the exact-optimal angles and as the null with the mixer
off, and a one-sided Fisher exact test on the counts of
constraint-satisfying samples. The spending limit of 200 dollars allows 24
tasks of 100 shots, twelve for each binding. This script states, from the
counts of round 4, the chance that the test rejects at alpha = 0.01 for a
given kept share of the excess. It also quotes the step-0 simulation of
e37_ionq_matched_null.py and its cross-check on the vendor's hosted
simulator from their stored results.

It reads no device result and sends no job. Usage::

    python planned_p2_power.py            # the numbers quoted in the paper
    python planned_p2_power.py --check    # fail if main.tex does not quote them
    python planned_p2_power.py --budget   # the same test at other numbers of shots
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from scipy.stats import binom, fisher_exact

ALPHA = 0.01
TRAINED = (447, 40_000)        # round 4: constraint-satisfying samples, shots of the trained binding
NULLS = (57, 80_000)           # round 4: the two nulls together
TASKS = 24                     # of 100 shots each: what 200 dollars buy
SHOTS = 100 * TASKS            # half for the trained binding, half for the null
FEE, PRICE = 0.30, 0.08        # dollars per task and per shot
HERE = Path(__file__).resolve().parent
STEP0 = HERE / "results" / "e37_ionq_matched_null_step0.json"
VENDOR = HERE / "results" / "e37_ionq_matched_null_vendor_sim.json"
PARAGRAPHS = {"power": r"\paragraph{The plan: what 2\,400 shots can decide.}",
              "step 0": r"\paragraph{The plan: step 0.}",
              "cross-check": r"\paragraph{The plan: amendments and a cross-check.}"}


def cost(tasks: int) -> float:
    return tasks * FEE + 100 * tasks * PRICE


def p_value(trained: int, n_trained: int, null: int, n_null: int) -> float:
    return float(fisher_exact([[trained, n_trained - trained], [null, n_null - null]], alternative="greater")[1])


def power(rate_trained: float, rate_null: float, n_trained: int, n_null: int) -> float:
    """Chance that the test rejects when the two counts are binomial with these rates."""
    total = 0.0
    for a in range(n_trained + 1):
        pa = binom.pmf(a, n_trained, rate_trained)
        if pa < 1e-13:
            continue
        for b in range(n_null + 1):
            pb = binom.pmf(b, n_null, rate_null)
            if pb < 1e-13:
                if b > n_null * rate_null:
                    break
                continue
            if p_value(a, n_trained, b, n_null) <= ALPHA:
                total += pa * pb
    return total


def quoted() -> dict[str, str]:
    rate_trained, rate_null = TRAINED[0] / TRAINED[1], NULLS[0] / NULLS[1]
    half, twice = (rate_null + share * (rate_trained - rate_null) for share in (0.5, 2.0))
    each = SHOTS // 2
    return {
        "expected, trained binding, 1,200 shots": f"{each * rate_trained:.1f}",
        "expected, null, 1,200 shots": f"{each * rate_null:.1f}",
        "expected at twice the share, 1,200 shots": f"{each * twice:.0f}",
        "p, seven against none": f"{p_value(7, each, 0, each):.3f}",
        "p, six against none": f"{p_value(6, each, 0, each):.3f}",
        "p, ten against one": f"{p_value(10, each, 1, each):.3f}",
        "power, share of round 4": f"{power(rate_trained, rate_null, each, each):.2f}",
        "power, half the share": f"{power(half, rate_null, each, each):.2f}",
        "power, twice the share": f"{power(twice, rate_null, each, each):.2f}",
        "cost in dollars": f"{cost(TASKS):.2f}",
        "cost of half the design in dollars": f"{cost(TASKS // 2):.2f}",
        "power of half the design, share of round 4": f"{power(rate_trained, rate_null, each // 2, each // 2):.2f}",
    }


def quoted_step0() -> dict[str, str]:
    """The values of the step-0 simulation that the paper quotes, from the stored result of E37."""
    stored = json.loads(STEP0.read_text())
    excess = stored["ideal_rate"] - stored["uniform_rate"]
    out = {"two-qubit gates": str(stored["gates"]["zz"]), "pulses": str(stored["gates"]["gpi2"])}
    for row in stored["strata"]:
        if row["pulse_errors"] == row["idle_errors"] == 0 and 1 <= row["two_qubit_errors"] <= 3:
            out[f"kept share, {row['two_qubit_errors']} two-qubit errors"] = \
                f"{(row['mean'][0] - stored['uniform_rate']) / excess:.2f}"
    for device in stored["devices"].values():
        name = device["published"]["name"]
        for figure in ("1Q", "2Q", "spam"):
            out[f"{name}, published {figure}"] = f"{device['published']['fidelity'][figure]:.4f}"
        free, rule, idle = device["scenarios"]
        out[f"{name}, kept share, error-free shares"] = f"{free['kept_share']:.2f}"
        out[f"{name}, kept share, average gate fidelities"] = f"{rule['kept_share']:.2f}"
        out[f"{name}, chance, average gate fidelities"] = f"{rule['chance']:.2f}"
        out[f"{name}, kept share, with idle dephasing"] = f"{idle['kept_share']:.2f}"
        out[f"{name}, chance, with idle dephasing"] = f"{idle['chance']:.2f}"
        out[f"{name}, largest two-qubit error for the bound"] = f"{device['largest_two_qubit_error_for_bound']:.3f}"
    return out


def quoted_vendor() -> dict[str, str]:
    """The values of the cross-check on the vendor's hosted simulator that the paper quotes, from its stored result."""
    stored = json.loads(VENDOR.read_text())
    out = {"shots per run": f"{stored['shots_per_run']:,}".replace(",", r"\,")}
    for name, row in stored["exact"].items():
        out[f"exact mode, outcomes of the binding {name}"] = f"{row['outcomes_returned']:,}".replace(",", r"\,")
    for device in stored["devices"].values():
        model = device["noise_model"]
        for name in ("trained", "null"):
            out[f"{model}, {name}, constraint-satisfying"] = str(device["arms"][name]["feasible"]["count"])
        out[f"{model}, kept share"] = f"{device['kept_share_of_ideal_excess']['estimate']:.2f}"
        out[f"{model}, chance"] = f"{device['chance']:.2f}"
    return out


def budget_rows(tasks=(12, 24, 36, 48), shares=(0.5, 1.0, 2.0)) -> list[dict]:
    """Power of the same test at other numbers of tasks of 100 shots (half on each binding)."""
    rate_trained, rate_null = TRAINED[0] / TRAINED[1], NULLS[0] / NULLS[1]
    rows = []
    for count in tasks:
        each = 50 * count
        row = {"tasks": count, "shots": 100 * count, "dollars": round(cost(count), 2)}
        for share in shares:
            rate = rate_null + share * (rate_trained - rate_null)
            row[f"power at {share:g} x round 4"] = round(power(rate, rate_null, each, each), 2)
        rows.append(row)
    return rows


def main(argv: list[str]) -> int:
    if "--budget" in argv:
        rows = budget_rows()
        print(" | ".join(rows[0]))
        for row in rows:
            print(" | ".join(str(v) for v in row.values()))
        return 0
    values = {"power": quoted(), "step 0": quoted_step0(), "cross-check": quoted_vendor()}
    for group in values.values():
        for name, value in group.items():
            print(f"{name}: {value}")
    if "--check" in argv:
        text = (HERE.parent / "main.tex").read_text()
        total = 0
        for part, group in values.items():
            start = text.index(PARAGRAPHS[part])
            paragraph = text[start:text.index(r"\paragraph{", start + 20)]
            missing = [f"{name}: {value}" for name, value in group.items() if value not in paragraph]
            if missing:
                print(f"NOT QUOTED in the paragraph on {part} of main.tex: " + "; ".join(missing))
                return 1
            total += len(group)
        print(f"{total} of {total} values are quoted in main.tex")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
