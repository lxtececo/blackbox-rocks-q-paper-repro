"""Tables, figure and quoted numbers of E41 (protocols against the limits of their models) from the stored results.

    python protocol_tables.py            print the table rows and the numbers for the text
    python protocol_tables.py --figure   draw figures/protocol_limits.pdf
    python protocol_tables.py --check    every row and every sentence of this list stands in main.tex
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from common import mpl

HERE = Path(__file__).resolve().parent
RESULTS, FIGURES, PAPER = HERE / "results", HERE.parent / "figures", HERE.parent / "main.tex"
#: Device key at the start of a tag: name, colour and marker.
DEVICES = {
    "ibm_kingston": (r"\texttt{ibm\_kingston}", "ibm_kingston", "tab:blue", "o"),
    "ibm_fez": (r"\texttt{ibm\_fez}", "ibm_fez", "tab:cyan", "s"),
    "ibm_marrakesh": (r"\texttt{ibm\_marrakesh}", "ibm_marrakesh", "navy", "P"),
    "iqm-garnet": ("IQM Garnet", "IQM Garnet", "tab:green", "^"),
    "iqm-emerald": ("IQM Emerald", "IQM Emerald", "tab:olive", "v"),
    "aqt-ibex": ("AQT Ibex-Q1", "AQT Ibex-Q1", "tab:purple", "D"),
    "rigetti-cepheus": ("Rigetti Cepheus", "Rigetti Cepheus", "tab:orange", "X"),
}
TESTS = ("bell", "teleport", "chain", "key", "factoring")
WORDS = dict(enumerate("no one two three four five six seven eight nine ten eleven twelve".split()))


def jobs() -> list:
    """Every stored result of a device, by device in the order of the list and then by time."""
    out = []
    for path in RESULTS.glob("e41_protocol_limits_*.json"):
        if path.stem.endswith("_dryrun"):
            continue
        result = json.loads(path.read_text())
        tag = path.stem.removeprefix("e41_protocol_limits_")
        key, stamp = tag.rsplit("_", 1)
        ran = (result.get("times") or {}).get("endedAt") or f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"     # day it ran, UTC
        out.append({"tag": tag, "key": key, "day": f"{int(ran[8:10])} {'Dec' if ran[5:7] == '12' else 'Jan'}", "stamp": stamp, "result": result})
    return sorted(out, key=lambda j: (list(DEVICES).index(j["key"]), j["stamp"]))


def bell_statistics(tag: str) -> dict:
    """What E42 computed for this job: the error of S from the shots, and what a pass of both pairs costs."""
    stored = json.loads((RESULTS / "e42_corrected_statistics.json").read_text())["bell"]["jobs"]
    if tag not in stored:
        raise SystemExit(f"{tag} is not in the result of E42; run e42_corrected_statistics.py first")
    return stored[tag]


def pooled(job: dict, arm: str = "quantum") -> tuple:
    """S as the mean of two pairs. Both are read in the same shot, so the error comes from the shots."""
    known = bell_statistics(job["tag"])
    return job["result"]["bell"][arm]["whole"]["s"], known["error_from_the_shots" if arm == "quantum" else "error_of_the_control_from_the_shots"]


def cost(job: dict) -> str:
    info = job["result"]["job"]
    return f"{info['cost_usd']:.2f}" if "cost_usd" in info else f"{info['usage_s']:.0f}\\,s"


def mark(result: dict, test: str) -> str:
    verdict = result["verdict"][test]
    return "" if verdict == "passed" else r"\rlap{$^{\circ}$}" if verdict == "not passed" else r"\rlap{$^{\times}$}"


def overview_rows() -> list:
    """One row a job: S, teleportation, reach, flipped key bits, disturbance, factoring, cost."""
    rows = []
    for job in jobs():
        r = job["result"]
        s, error = pooled(job)
        key, chain, tele, order = r["key"], r["chain"]["quantum"], r["teleport"]["quantum"], r["factoring"]["quantum"]
        free = max(v["rate"] for v in key["free_error"].values())
        rows.append(" & ".join([
            DEVICES[job["key"]][0], job["day"], f"${s:.2f} \\pm {error:.2f}$" + mark(r, "bell"),
            f"${tele['fidelity']:.3f} \\pm {tele['fidelity_error']:.3f}$" + mark(r, "teleport"),
            f"{chain['reach']}" + mark(r, "chain"), f"{100 * free:.1f}\\%", f"{100 * key['disturbance']['difference']:.0f}\\%" + mark(r, "key"),
            f"{100 * order['share']:.0f}\\%" + mark(r, "factoring"), cost(job)]) + r" \\")
    return rows


def control_rows() -> list:
    """The same figures in the control."""
    rows = []
    for job in jobs():
        r = job["result"]
        s, error = pooled(job, "control")
        tele, chain, order = r["teleport"]["control"], r["chain"]["control"]["rows"], r["factoring"]["control"]
        best = max(chain, key=lambda row: row["fidelity"])
        rows.append(" & ".join([
            DEVICES[job["key"]][0], job["day"], f"${s:.2f} \\pm {error:.2f}$", f"${tele['fidelity']:.3f} \\pm {tele['fidelity_error']:.3f}$",
            f"${best['fidelity']:.2f} \\pm {best['fidelity_error']:.2f}$ ({best['links']})", f"{100 * r['key']['control']['eavesdropper_knows']:.1f}\\%",
            f"${round(100 * r['key']['disturbance']['control'], 1) + 0.0:.1f}$\\%", f"{100 * order['share']:.0f}\\%"]) + r" \\")
    return rows


def small(p: float, digits: int, least: float) -> str:
    """A p-value with these digits, as a power of ten below the least one they can show."""
    if p >= least:
        return f"{p:.{digits}f}"
    head, exponent = f"{p:.1e}".split("e")
    return f"${head}\\times10^{{{int(exponent)}}}$"


def pair_rows() -> list:
    """Each pair of the Bell test with its exact test and the check for signalling."""
    rows = []
    for job in jobs():
        bell = job["result"]["bell"]["quantum"]["pairs"]
        for k, pair in enumerate(bell):
            rows.append(" & ".join([
                DEVICES[job["key"]][0] if k == 0 else "", job["day"] if k == 0 else "", str(k + 1), f"${pair['s']:.2f} \\pm {pair['s_error']:.2f}$",
                f"{pair['wins']}/{pair['rounds']}", small(pair["p"], 2, 0.005), small(min(pair["p_no_signalling"]), 4, 0.0005),
                f"{pair['s_less_changes']:.2f}"]) + r" \\")
    return rows


def chain_rows() -> list:
    rows = []
    for job in jobs():
        chain = job["result"]["chain"]["quantum"]
        cells = [f"{row['fidelity']:.2f}" + ("" if row["links"] <= chain["reach"] else r"\rlap{$^{\circ}$}") for row in chain["rows"]]
        decay = chain["decay"]
        rows.append(" & ".join([DEVICES[job["key"]][0], job["day"], *cells, f"{decay['factor_per_link']:.2f}" if decay else "-"]) + r" \\")
    return rows


def numbers() -> dict:
    """Numbers the text quotes, by what they are. Ranges are over all jobs unless the name tells otherwise."""
    all_jobs = jobs()
    passed = {t: sum(j["result"]["verdict"][t] == "passed" for j in all_jobs) for t in TESTS}
    voided = sum(v.startswith("not interpretable") for j in all_jobs for v in j["result"]["verdict"].values())

    def span(values, digits):
        return f"{min(values):.{digits}f} to {max(values):.{digits}f}"

    ok = [j for j in all_jobs if j["result"]["verdict"]["bell"] == "passed"]
    return {
        "jobs": len(all_jobs), "devices": len({j["key"] for j in all_jobs}), "tests": len(all_jobs) * len(TESTS),
        "tests passed": sum(passed.values()), "passed by test": passed, "controls that pass": voided,
        "S where the test passes": span([pooled(j)[0] for j in ok], 2) if ok else None,
        "S of the controls": span([pooled(j, "control")[0] for j in all_jobs], 2),
        "teleportation": span([j["result"]["teleport"]["quantum"]["fidelity"] for j in all_jobs], 3),
        "teleportation of the controls": span([j["result"]["teleport"]["control"]["fidelity"] for j in all_jobs], 3),
        "one link": span([j["result"]["chain"]["quantum"]["rows"][0]["fidelity"] for j in all_jobs], 2),
        "disturbance": span([100 * j["result"]["key"]["disturbance"]["difference"] for j in all_jobs], 0),
        "factoring": span([100 * j["result"]["factoring"]["quantum"]["share"] for j in all_jobs], 0),
        "dollars for a pass of both pairs with the control": {j["tag"]: bell_statistics(j["tag"])["usd_with_the_control"] for j in all_jobs},
        "rounds for a pass of both pairs": {j["tag"]: bell_statistics(j["tag"])["rounds_for_both_pairs"] for j in all_jobs},
        "pairs flagged": [j["tag"] for j in all_jobs if any(bell_statistics(j["tag"])["pair_flagged"])],
        "cost": round(sum(j["result"]["job"].get("cost_usd", 0.0) for j in all_jobs), 2),
        "QPU seconds": sum(j["result"]["job"].get("usage_s") or 0.0 for j in all_jobs),
    }


def phrases() -> list:
    """The parts of the text that quote these numbers, as they have to stand in main.tex."""
    results = [j["result"] for j in jobs()]
    count = numbers()

    def span(values, digits, unit=""):
        low, high = (f"{v:.{digits}f}{unit}" for v in (min(values), max(values)))
        return low if low == high else f"{low} to {high}"

    def price(key):
        cost = [bell_statistics(j["tag"]) for j in jobs() if j["key"] == key]
        return (f"{span([c['rounds_for_both_pairs'] for c in cost], 0)} rounds on {DEVICES[key][0]}, which cost "
                f"{span([c['usd_with_the_control'] for c in cost], 2)}~dollars")

    chance = json.loads((RESULTS / "e42_corrected_statistics.json").read_text())["bell"]
    controls = [r["key"]["control"]["eavesdropper_knows"] * 100 for r in results]
    return [
        f"Of the {count['tests']} tests of the {WORDS[count['jobs']]} jobs, {count['tests passed']} passed",
        f"$S$ was {count['S where the test passes']}, and {count['S of the controls']} in the controls",
        f"fidelity of {count['teleportation']}, against {count['teleportation of the controls']} in the controls",
        f"One link had a fidelity of {count['one link']}",
        f"over {span([r['chain']['quantum']['reach'] for r in results], 0)} links",
        f"reading added {count['disturbance']} points",
        f"knew {span(controls, 0, chr(92) + '%')} of what she read and added at most "
        f"{max(100 * r['key']['disturbance']['control'] for r in results):.1f} points",
        f"In order finding {span([100 * r['factoring']['quantum']['share'] for r in results], 0, chr(92) + '%')} of the outcomes",
        price("iqm-garnet"), price("iqm-emerald"),
        f"passes with a chance of {chance['boundary_case']['one_pair_passes']:.2f}, and two such pairs with {chance['boundary_case']['two_pairs_pass']:.2f}",
        f"passes with a chance of {chance['key_rule']['chance_to_pass_on_the_line']:.3f}",
    ]


def figure() -> None:
    plt = mpl()
    all_jobs = jobs()
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.7))
    (left, right), (low_left, low_right) = axes
    places = np.arange(len(all_jobs))
    names = [f"{DEVICES[j['key']][1]}, {j['day']}" for j in all_jobs]

    def points(ax, read, limit, ideal, title, xlabel):
        for y, job in zip(places, all_jobs):
            colour, marker = DEVICES[job["key"]][2:]
            for arm, face in (("quantum", colour), ("control", "white")):
                value, error = read(job, arm)
                ax.errorbar(value, y, xerr=1.96 * error, fmt=marker if arm == "quantum" else "s", ms=4.5 if arm == "quantum" else 3.5,
                            color=colour if arm == "quantum" else "0.45", mfc=face if arm == "quantum" else "white", lw=0.9, capsize=1.8)
        ax.axvline(limit, color="tab:red", lw=1.0)
        ax.axvline(ideal, color="0.35", lw=0.8, ls="--")
        ax.set(yticks=places, title=title, xlabel=xlabel, ylim=(len(all_jobs) - 0.5, -0.5))
        ax.set_yticklabels(names)

    points(left, pooled, 2.0, 2 * np.sqrt(2), "Bell test", "S, mean of two pairs")
    points(right, lambda j, arm: tuple(j["result"]["teleport"][arm][k] for k in ("fidelity", "fidelity_error")), 2 / 3, 1.0, "Teleportation",
           "mean fidelity of six states")
    right.set_yticklabels([])
    seen = set()
    for job in all_jobs:
        colour, marker = DEVICES[job["key"]][2:]
        rows = job["result"]["chain"]["quantum"]["rows"]
        second = job["key"] in seen
        low_left.errorbar([r["links"] + (0.08 if second else 0) for r in rows], [r["fidelity"] for r in rows], yerr=[1.96 * r["fidelity_error"] for r in rows],
                          color=colour, marker=marker, ms=3.5, lw=0.9, ls=":" if second else "-", capsize=1.5,
                          label=None if second else DEVICES[job["key"]][1])
        seen.add(job["key"])
    control = [[r["fidelity"] for r in job["result"]["chain"]["control"]["rows"]] for job in all_jobs]
    low_left.fill_between(range(1, len(control[0]) + 1), np.min(control, axis=0), np.max(control, axis=0), color="0.6", alpha=0.35, lw=0, label="controls")
    low_left.axhline(0.5, color="tab:red", lw=1.0)
    low_left.set(title="Chain of entangled pairs", xlabel="links", ylabel="fidelity between the ends", ylim=(0.0, 1.02))
    low_left.legend(ncol=2, fontsize=5.8, loc="lower left")
    for y, job in zip(places, all_jobs):
        colour, marker = DEVICES[job["key"]][2:]
        key = job["result"]["key"]
        low_right.plot(100 * key["disturbance"]["difference"], y, marker, color=colour, ms=4.5)
        low_right.plot([100 * key["disturbance"]["lower_99"], 100 * key["disturbance"]["difference"]], [y, y], color=colour, lw=0.9)
        low_right.plot(100 * max(v["rate"] for v in key["free_error"].values()), y, "|", color=colour, ms=8, mew=1.6)
    low_right.axvline(100 * 0.110028, color="tab:red", lw=1.0)
    low_right.axvline(25, color="0.35", lw=0.8, ls="--")
    low_right.plot([], [], "|", color="0.3", ms=8, mew=1.6, label="bits nobody read")
    low_right.plot([], [], "o-", color="0.3", ms=4, lw=0.9, label="added where she read")
    low_right.legend(fontsize=5.8, loc="lower left")
    # A quarter more height keeps the legend clear of the lowest row.
    low_right.set(title="Key exchange", xlabel="flipped bits (%)", yticks=places, xlim=(0, 30),
                  ylim=(1.25 * len(all_jobs) - 0.5, -0.5))
    low_right.set_yticklabels([])
    fig.tight_layout()
    fig.savefig(FIGURES / "protocol_limits.pdf")
    print(f"wrote {FIGURES / 'protocol_limits.pdf'}")


def main() -> None:
    tables = {"overview": overview_rows(), "pairs": pair_rows(), "chain": chain_rows(), "control": control_rows(), "text": phrases()}
    if "--figure" in sys.argv:
        figure()
        return
    if "--check" in sys.argv:
        text = " ".join(PAPER.read_text(encoding="utf-8").split())
        missing = [f"{name}: {row}" for name, rows in tables.items() for row in rows if " ".join(row.split()) not in text]
        print(f"{sum(len(r) for r in tables.values()) - len(missing)} of {sum(len(r) for r in tables.values())} rows and sentences of E41 stand in main.tex")
        if missing:
            raise SystemExit("missing:\n  " + "\n  ".join(missing))
        return
    for name, rows in tables.items():
        print(f"% {name}")
        print("\n".join(rows))
    for name, value in numbers().items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
