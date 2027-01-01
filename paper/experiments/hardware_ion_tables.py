"""Table body and quoted figures of hardware round 12 (E37): the matched-null test on a trapped-ion device.

The rows are printed for pasting into main.tex, followed by the figures the text quotes. With
``--check`` the script verifies instead that every generated row is in main.tex character for
character and that the section on round 12 holds every quoted figure, so a number retyped wrongly,
or a result file that changed after the paper was written, is caught.

Sources: the device result results/e37_ionq_matched_null_ionq-forte-enterprise-1_*.json with its raw
archive, and for the comparison the stored results of rounds 2A (E14) and 4 (E26). Offline; runs nothing.
"""

from __future__ import annotations

import glob
import gzip
import json
import math
import sys
from datetime import datetime

from common import RESULTS

MAIN_TEX = RESULTS.parent.parent / "main.tex"
SECTION = r"\subsection{Round 12: round 2A on a trapped-ion device}"
ROWS = (("trained", r"Device, $(\gamma^\ast,\beta^\ast)$"), ("null", r"Device, null $\beta = 0$"))
WORDS = {4: "four", 6: "six", 12: "twelve", 20: "twenty"}


def one(pattern: str) -> dict:
    (path,) = glob.glob(str(RESULTS / pattern))
    return json.loads(open(path).read())


def shots_of(count: int) -> str:
    return "0" if count == 0 else f"{count} shot" + ("" if count == 1 else "s")


def share(rate: float, digits: int) -> str:
    return "0" if rate == 0 else f"{100 * rate:.{digits}f}" + r"\%"


def power_of_ten(p: float) -> str:
    mantissa, exponent = f"{p:.1e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}"


def rows(e37: dict) -> list:
    """The four rows of the table on round 12: the noiseless circuit, the two bindings on the device, uniform strings."""
    trained, null = e37["arms"]["trained"], e37["arms"]["null"]
    ideal = [f"{trained['ideal_approx_ratio']:.3f}", share(trained["feasible"]["ideal_rate"], 2),
             share(trained["top"]["ideal_rate"], 2), share(trained["ground"]["ideal_rate"], 3),
             share(trained["optimum"]["ideal_rate"], 3)]
    out = [r"Noiseless, $(\gamma^\ast,\beta^\ast)$ & " + " & ".join(ideal) + r" \\"]
    for name, label in ROWS:
        arm, valid = e37["arms"][name], e37["arms"][name]["feasible"]
        low, high = (100 * end for end in valid["ci95"])
        out.append(f"{label} & ${arm['approx_ratio']:.3f} \\pm {arm['approx_ratio_ci95']:.3f}$ & "
                   f"{share(valid['rate'], 3)} [{low:.2f}, {high:.2f}] & {share(arm['top']['rate'], 2)} & "
                   f"{shots_of(arm['ground']['count'])} & {shots_of(arm['optimum']['count'])} \\\\")
    uniform = ["0", share(null["feasible"]["ideal_rate"], 3), share(null["top"]["ideal_rate"], 3),
               share(null["ground"]["ideal_rate"], 4), share(null["optimum"]["ideal_rate"], 4)]
    out.append("Uniform (exact) & " + " & ".join(uniform) + r" \\")
    return out


def percent_span(cell: dict) -> str:
    low, high = (round(100 * end) for end in cell["ci95"])
    return rf"{round(100 * cell['estimate'])}\% ({low} to {high}\%)"


def day(stamp: datetime) -> str:
    return f"{stamp.day}~{stamp:%B %Y}"


def running(e37: dict) -> dict:
    """Phrases on when and in which order the device ran the tasks, from the times in the raw archive."""
    archive = json.loads(gzip.open(RESULTS / "raw" / e37["job"]["archive"], "rt").read())
    stamp = lambda task, key: datetime.fromisoformat(task["times"][key].replace("Z", "+00:00"))  # noqa: E731
    by_end = sorted(archive["tasks"], key=lambda task: stamp(task, "endedAt"))
    sent = {day(stamp(task, "createdAt")) for task in by_end}
    ran = {day(stamp(task, "endedAt")) for task in by_end}
    assert len(sent) == len(ran) == 1, (sent, ran)
    order = [task["index"] for task in by_end]
    as_sent = next(k for k in range(len(order) + 1) if order[k:] == list(range(k, len(order))))
    labels = [task["label"] for task in by_end]
    assert all(set(labels[i:i + 2]) == {"trained", "null"} for i in range(as_sent, len(labels), 2)), labels
    hits = {task["index"]: task["constraint_satisfying"] for task in e37["tasks"]}
    half = len(by_end) // 2
    halves = [sum(hits[task["index"]] for task in part if task["label"] == "trained") for part in (by_end[:half], by_end[half:])]
    trained_each = {sum(task["label"] == "trained" for task in part) for part in (by_end[:half], by_end[half:])}
    assert len(trained_each) == 1
    each = WORDS[trained_each.pop()]
    minutes = math.ceil((stamp(by_end[-1], "endedAt") - stamp(by_end[0], "endedAt")).total_seconds() / 60)
    return {
        "day of sending": f"sent on {sent.pop()}",
        "day of running": f"on {ran.pop()}",
        "span of the endings": f"within {minutes} minutes",
        "order of running": f"the first {WORDS[as_sent]} in another order than they were sent and the other "
                            f"{WORDS[len(order) - as_sent]} as sent",
        "halves of the running order": f"the first {each} tasks of the trained binding held {halves[0]} such samples "
                                       f"and the last {each} {halves[1]}",
    }


def quoted(e37: dict, round_2a: dict, round_4: dict) -> dict:
    """Phrases of the section on round 12, built from the stored results."""
    trained, null = e37["arms"]["trained"], e37["arms"]["null"]
    k1, n1, k0 = trained["feasible"]["count"], trained["shots"], null["feasible"]["count"]
    kept, job, rule, vendor = (e37["kept_share_of_ideal_excess"], e37["job"], e37["rule_row_at_submission"],
                               e37["vendor_model_row_at_submission"])
    per_task = {name: [t["constraint_satisfying"] for t in e37["tasks"] if t["label"] == name] for name in ("trained", "null")}
    counts = per_task["trained"]
    fidelity = job["published"]["fidelity"]
    assert null["shots"] == n1 and per_task["null"][0] == k0 and sum(per_task["null"][1:]) == 0
    return {
        "gates": f"{e37['gates']['zz']} two-qubit gates, one for each cost term, and {e37['gates']['gpi2']} single-qubit pulses",
        "tasks": f"{job['tasks']['completed']} tasks of {e37['tasks'][0]['shots']} shots",
        "cost": f"{job['cost_usd']:.2f}~dollars",
        "counts": f"{k1} constraint-satisfying samples in the {n1:,} shots".replace(",", r"\,"),
        "null count": f"against {k0} in those of the null",
        "test": f"$p = {power_of_ten(e37['test']['p'])}$",
        "null against uniform": f"$p = {e37['null_against_uniform']['p']:.2f}$",
        "kept share": rf"{round(100 * kept['estimate'])}\% of the ideal excess",
        "kept share, interval": rf"{round(100 * kept['ci95'][0])}\% to {round(100 * kept['ci95'][1])}\%",
        "per task, trained": ", ".join(str(c) for c in counts[:-1]) + f" and {counts[-1]}",
        "listed fidelities": f"{fidelity['1Q']:.4f}, {fidelity['2Q']:.4f} and {fidelity['spam']:.4f}",
        "step 0": f"a kept share of {rule['kept_share']:.2f}",
        "step 0, chance": f"a chance of {rule['chance']:.2f}",
        "vendor's model": f"the vendor's noise model {vendor['kept_share']:.2f}",
        "round 2A": percent_span(round_2a["qaoa"]["tests"]["retained_fraction_of_feasible_excess"]),
        "round 4": percent_span(round_4["tests"]["retained_fraction_of_feasible_excess"]),
        "code unchanged": "unchanged" if not job["analysis_code_changed_since_submission"] else "CHANGED",
        **running(e37),
    }


def main() -> None:
    e37 = one("e37_ionq_matched_null_ionq-forte-enterprise-1_*.json")
    round_2a = json.loads((RESULTS / "e14_ibm_hardware_controls_qaoa.json").read_text())
    round_4 = one("e26_hardware_qaoa_replication_ibm_kingston_*.json")
    table, phrases = rows(e37), quoted(e37, round_2a, round_4)
    if "--check" in sys.argv:
        text = MAIN_TEX.read_text()
        start = text.index(SECTION)
        end = min(at for at in (text.find(r"\subsection{", start + 1), text.index(r"\end{supplement}", start)) if at > 0)
        section = " ".join(text[start:end].split())
        missing = [f"row: {row}" for row in table if row not in text[start:end]]
        missing += [f"{name}: {phrase}" for name, phrase in phrases.items() if phrase not in section]
        for line in missing:
            print(f"NOT IN the section on round 12 of main.tex: {line}")
        total = len(table) + len(phrases)
        print(f"{total - len(missing)} of {total} rows and quoted figures of round 12 are in main.tex")
        raise SystemExit(1 if missing else 0)
    print("% --- round 12: bindings")
    print("\n".join(table))
    print("% --- quoted in the text on round 12")
    print("\n".join(f"% {name}: {phrase}" for name, phrase in phrases.items()))


if __name__ == "__main__":
    main()
