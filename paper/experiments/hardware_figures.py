"""Diagram of hardware rounds 9 to 11, drawn from the stored results.

Left panel: rounds 9 and 10, the share of the exact approximation ratio that
the device samples keep, by number of assets, for one layer and for two.
Right panel: round 11, the error of every input in each of the ten groups
against the share of the space that its subspace covers.

Reads results only and sends no job. The numbers that are drawn are written
next to the figure, so that a changed result is noticed::

    python hardware_figures.py           # draw figures/hardware_rounds.pdf and write its numbers
    python hardware_figures.py --check   # fail if the stored results no longer give those numbers
"""

from __future__ import annotations

import json
import sys

from chemistry_tables import ROUND_11_ARMS, round_11
from common import FIGURES, RESULTS, mpl

FIGURE = FIGURES / "hardware_rounds.pdf"
NUMBERS = FIGURES / "hardware_rounds.json"
ROUNDS = ((9, "e33_summary.json"), (10, "e34_summary.json"))
#: marker, colour, filled: samples are filled, their single-qubit statistics open.
STYLE = {
    "LUCJ: device samples": ("o", "tab:blue", True), "LUCJ: device marginals": ("o", "tab:blue", False),
    "LUCJ: exact samples": ("s", "tab:gray", True), "LUCJ: exact marginals": ("s", "tab:gray", False),
    "SqDRIFT: device samples": ("^", "tab:orange", True), "SqDRIFT: device marginals": ("^", "tab:orange", False),
    "SqDRIFT: noiseless samples": ("D", "tab:green", True), "SqDRIFT: noiseless marginals": ("D", "tab:green", False),
    "Uniform bits": ("x", "black", True),
}


def kept_share() -> dict:
    """Per round and number of layers: [assets, share kept, lower and upper end of its 95% interval]."""
    series: dict = {}
    for number, name in ROUNDS:
        for row in json.loads((RESULTS / name).read_text())["table"]:
            kept = row["ratio"]["retained"]
            key = f"round {number}, {'one layer' if row['depth'] == 1 else 'two layers'}"
            series.setdefault(key, []).append([row["n"], round(kept["estimate"], 4),
                                               round(kept["ci95"][0], 4), round(kept["ci95"][1], 4)])
    return series


def inputs() -> dict:
    """Per input of round 11: [share of the space in percent, error in mHa] of each group."""
    names = dict(ROUND_11_ARMS)
    points: dict = {name: [] for name in names.values()}
    for row in round_11()["rows"]:
        points[names[row["arm"]]].append([round(100 * row["dimension_share"], 3), round(row["error_mha"], 3)])
    return points


def numbers() -> dict:
    return {"kept_share": kept_share(), "round_11_inputs": inputs()}


def draw(data: dict) -> None:
    plt = mpl()
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.7))
    for key, colour, line, shift in (("round 9, one layer", "tab:blue", "-", -0.3), ("round 9, two layers", "tab:blue", "--", -0.1),
                                     ("round 10, one layer", "tab:red", "-", 0.1), ("round 10, two layers", "tab:red", "--", 0.3)):
        rows = data["kept_share"][key]
        left.errorbar([r[0] + shift for r in rows], [r[1] for r in rows],
                      yerr=[[r[1] - r[2] for r in rows], [r[3] - r[1] for r in rows]],
                      color=colour, ls=line, marker="o", ms=3, lw=0.9, capsize=1.5, label=key)
    left.set_xticks([8, 12, 16, 20, 24])
    left.set_ylim(0, 1)
    left.set_xlabel("assets (qubits)")
    left.set_ylabel("share of the exact approximation ratio kept")
    left.set_title("Rounds 9 and 10: portfolio QAOA")
    left.legend(fontsize=6)
    for name, points in data["round_11_inputs"].items():
        marker, colour, filled = STYLE[name]
        right.semilogy([p[0] for p in points], [p[1] for p in points], marker, ms=3.2, color=colour,
                       mfc=colour if filled else "none", mew=0.7, label=name)
    right.set_xlabel("share of the space in the subspace (%)")
    right.set_ylabel("error above the exact energy (mHa)")
    right.set_title("Round 11: N$_2$ on 24 qubits, ten groups per input")
    right.legend(fontsize=5, ncol=2, loc="upper right", handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(FIGURE)


def main(argv: list[str]) -> int:
    data = numbers()
    if "--check" in argv:
        stored = json.loads(NUMBERS.read_text()) if NUMBERS.exists() else None
        if stored != data or not FIGURE.exists():
            print(f"{FIGURE.name} was not drawn from the stored results as they are now: run hardware_figures.py")
            return 1
        points = sum(len(v) for v in data["kept_share"].values()) + sum(len(v) for v in data["round_11_inputs"].values())
        print(f"{FIGURE.name}: {points} of {points} drawn points agree with the stored results")
        return 0
    draw(data)
    NUMBERS.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    print(f"wrote {FIGURE.name} and {NUMBERS.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
