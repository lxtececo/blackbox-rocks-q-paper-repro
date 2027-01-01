"""Tables, figure and quoted numbers of E40 (site selection on QuEra Aquila) from the stored result.

    python site_tables.py            print the table rows and the sentences for the text
    python site_tables.py --figure   draw figures/site_selection_device.pdf
    python site_tables.py --check    every row and every sentence of this list stands in main.tex
    --dry-run                        read the stored dry run, which holds no device data, to test this script
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from common import mpl

HERE = Path(__file__).resolve().parent
RESULTS, FIGURES, PAPER = HERE / "results", HERE.parent / "figures", HERE.parent / "main.tex"
STEM = "e40_aquila_site_selection"
ARMS = {"static": "static radius", "tuned": r"dynamic radius, $\rho = 2$", "e11ratio": r"dynamic radius, $\rho = 1.5$"}
SHARES = {"raw_optimal": "optimal", "raw_independent": "valid"}
TESTS = {
    "T1a": "device against simulator, static, optimal",
    "T1b": "device against simulator, dynamic, optimal",
    "T2": "static against dynamic, device, optimal",
    "T3": "static against dynamic, device, valid",
}
SITES = {
    "loaded_site_seen": "Loaded site shows an atom before the drive",
    "empty_site_seen": "Empty site shows an atom before the drive",
    "atom_kept_without_drive": r"Atom still seen after 4\,$\mu$s without a drive",
    "read_excited_after_pi_pulse": r"Atom read as excited after a $\pi$ pulse",
}


def load() -> dict:
    """The one job of the experiment that reached its tests."""
    if "--dry-run" in sys.argv:
        return json.loads((RESULTS / f"{STEM}_dryrun.json").read_text())
    found = [json.loads(p.read_text()) for p in sorted(RESULTS.glob(f"{STEM}_quera-aquila_*.json"))]
    tested = [r for r in found if "test" in r]
    if len(tested) != 1:
        raise SystemExit(f"{len(found)} device results of E40, {len(tested)} with tests: this script needs exactly one")
    return tested[0]


def pm(value: dict, digits: int = 3) -> str:
    return f"${value['mean']:.{digits}f} \\pm {value['ci95']:.{digits}f}$"


def chance(p: float) -> str:
    if p >= 0.001:
        return f"{p:.2f}" if p >= 0.01 else f"{p:.4f}"
    factor, power = f"{p:.1e}".split("e")
    return f"${factor}\\times10^{{{int(power)}}}$"


def share_rows(result: dict) -> list:
    """Each share and mapping: device, simulator, simulator with the measured readout, random subsets."""
    parts = result["descriptive"]
    rows = []
    for share, word in SHARES.items():
        for arm, name in ARMS.items():
            ideal = parts["device_against_simulator"][arm][share]
            misread = parts["device_against_simulator_with_the_measured_readout"][arm][share]
            random = parts["device_against_uniform_random_subsets"][arm][share]
            rows.append(" & ".join([word, name, pm(ideal["first"]), pm(ideal["second"]), pm(misread["second"]), pm(random["second"])]) + r" \\")
    return rows


def test_rows(result: dict) -> list:
    rows = []
    for key, what in TESTS.items():
        t = result["test"][key]
        rows.append(" & ".join([
            key, what, f"{t['first']['mean']:.3f}", f"{t['second']['mean']:.3f}", pm(t["difference"]),
            f"{t['first_higher']} / {t['ties']} / {t['second_higher']}", chance(t["wilcoxon_p"]), "yes" if t["rejects"] else "no"]) + r" \\")
    return rows


def calibration_rows(result: dict) -> list:
    return [f"{what} & {result['calibration']['mean'][key]:.3f} & {min(result['calibration'][key]):.2f} to {max(result['calibration'][key]):.2f} \\\\"
            for key, what in SITES.items()]


def sentences(result: dict) -> list:
    shots, repeats, readout = (result["descriptive"][k] for k in ("shots", "repeats", "measured_readout"))
    t, instances = result["test"], len(result["instances"])
    left_out = max(v["left_out"] for v in t.values())
    out = [
        f"{shots['counted']:,} of the {shots['shots']:,} shots count".replace(",", "{,}"),
        f"{100 * readout['ground_read_as_excited']:.1f}\\% of the atoms in the ground state are read as excited",
        f"{100 * readout['excited_read_as_ground']:.1f}\\% of the excited atoms are read as ground",
        f"optimal share of a repeated program moved by {repeats['mean_move_of_the_raw_optimal_share']:.3f} in the mean "
        f"and by {repeats['largest_move_of_the_raw_optimal_share']:.3f} at most",
        f"greedy heuristic finds an optimum on {result['descriptive']['greedy_finds_an_optimum']} of the {instances} instances",
    ]
    if left_out:
        out.append(f"up to {left_out} of the {instances} instances are left out of a test")
    if "cost_usd" in result.get("job", {}):
        out.append(f"USD {result['job']['cost_usd']:.2f}")
    return out


def figure(result: dict) -> None:
    plt = mpl()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
    looks = {"static": ("tab:blue", "o"), "tuned": ("tab:orange", "^"), "e11ratio": ("0.55", "s")}
    names = {"static": "static radius", "tuned": "dynamic radius, ratio 2", "e11ratio": "dynamic radius, ratio 1.5"}
    for ax, (share, word) in zip(axes, SHARES.items()):
        for arm, (colour, marker) in looks.items():
            pairs = [(i[arm]["simulator"][share], i[arm]["device"][share]) for i in result["instances"] if i[arm]["device"]["counted"]]
            ax.plot(*zip(*pairs), marker, color=colour, ms=4, mfc="white" if arm == "e11ratio" else colour, label=names[arm], lw=0)
        ax.plot([0, 1], [0, 1], color="0.35", lw=0.8, ls="--")
        ax.set(title=f"Raw shots that are {word}", xlabel="share on the simulator", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    axes[0].set_ylabel("share on the device")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    target = Path("/tmp") / "site_selection_dry_run.pdf" if "--dry-run" in sys.argv else FIGURES / "site_selection_device.pdf"
    fig.savefig(target)
    print(f"wrote {target}")


def main() -> None:
    result = load()
    if "--figure" in sys.argv:
        figure(result)
        return
    tables = {"shares": share_rows(result), "tests": test_rows(result), "calibration": calibration_rows(result), "text": sentences(result)}
    if "--check" in sys.argv:
        text = " ".join(PAPER.read_text(encoding="utf-8").split())
        missing = [f"{name}: {row}" for name, rows in tables.items() for row in rows if " ".join(row.split()) not in text]
        total = sum(len(rows) for rows in tables.values())
        print(f"{total - len(missing)} of {total} rows and sentences of E40 stand in main.tex")
        if missing:
            raise SystemExit("missing:\n  " + "\n  ".join(missing))
        return
    for name, rows in tables.items():
        print(f"% {name}")
        print("\n".join(rows))


if __name__ == "__main__":
    main()
