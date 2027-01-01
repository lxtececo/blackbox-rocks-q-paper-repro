"""Tables, figures and quoted numbers of E44 to E47 (stronger benchmarks, and the control of routing) from the stored results.

    python benchmark_tables.py            print the table rows and the sentences for the text
    python benchmark_tables.py --figure   draw figures/routing_costs.pdf and figures/pricing_targets.pdf
    python benchmark_tables.py --check    every row and every sentence of this list stands in main.tex
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from common import mpl

HERE = Path(__file__).resolve().parent
RESULTS, FIGURES, PAPER = HERE / "results", HERE.parent / "figures", HERE.parent / "main.tex"
SIZES = {"regional_food_redistributor_demo": "90 stops", "metro_grocery_last_mile": "120 stops"}
#: Key in the plans, key in the small instances, name in the paper.
PLANNERS = {
    "pyvrp_5000": ("pyvrp", r"PyVRP, 5\,000 iterations"),
    "pyvrp_50000": (None, r"PyVRP, 50\,000 iterations"),
    "construction": ("construction", "Platform's construction"),
    "qubo-annealing": ("qubo-annealing", r"Annealing, \texttt{neal}"),
    "simulated-annealing": ("simulated-annealing", "Annealing, NumPy"),
}
PRICERS = {
    "amplitude_estimation": "Amplitude estimation (oracle queries)",
    "grid_samples": "Plain sampling of the grid",
    "antithetic_paths": "Antithetic paths",
    "quasi_monte_carlo": "Quasi-Monte Carlo (points)",
}
SELECTIONS = {"method": "QAOA", "null": "Null: uniform bits", "optimum": "Exact optimum of the QUBO", "all": "Every asset"}


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def number(value: float) -> str:
    """A whole number with thin spaces between thousands."""
    return f"{value:,.0f}".replace(",", r"\,")


def pm(value: dict, digits: int) -> str:
    return f"${value['mean']:.{digits}f} \\pm {value['ci95']:.{digits}f}$"


def routing_rows(e44: dict) -> list:
    """Cost above the best plan known at both sizes, and how often the proven optimum of the small instances is reached."""
    plans, exact = e44["plans"]["summary"], e44["exact"]["summary"]
    rows = []
    for key, (small, name) in PLANNERS.items():
        digits = 2 if key.startswith("pyvrp") else 1
        cells = [name]
        for size in SIZES:
            cell = plans[size][key]
            cells += [pm(cell["gap_pct"], digits), f"{min(cell['instances']):.{digits}f} to {max(cell['instances']):.{digits}f}"]
        cells += ["", ""] if small is None else [f"{exact[small]['optimal_runs']}/{exact[small]['runs']}", pm(exact[small]["gap_pct"], 1)]
        rows.append(" & ".join(cells) + r" \\")
    return rows


def control_rows(e47: dict) -> list:
    """The annealer against random words in its place: cost above the best plan known, and the difference within each run."""
    rows = []
    for size, stops in SIZES.items():
        for method, name in (("qubo-annealing", r"\texttt{neal}"), ("simulated-annealing", "NumPy")):
            cell = e47["summary"][f"{size}|{method}"]
            cells = [f"{stops}, {name}"] + [pm(cell[arm]["above_best_known_pct"], 1) for arm in ("annealed", "same_number", "same_time")]
            for arm in ("same_number", "same_time"):
                value = cell[arm]["annealed_above_it_pct"]
                cells += [f"${value['mean']:+.1f} \\pm {value['ci95']:.1f}$", f"{cell[arm]['annealed_cheaper']}/{cell[arm]['runs']}"]
            rows.append(" & ".join(cells) + r" \\")
    return rows


def control_sentences(e47: dict) -> list:
    near, far = ([e47["summary"][f"{size}|{method}"] for method in ("qubo-annealing", "simulated-annealing")] for size in SIZES)
    arms, cells = ("same_number", "same_time"), near + far
    above, below = ({arm: [cell[arm]["annealed_above_it_pct"] for cell in of] for arm in arms} for of in (near, far))
    (excludes_zero,) = [(arm, k) for arm in arms for k, value in enumerate(above[arm]) if abs(value["mean"]) > value["ci95"]]
    assert excludes_zero == ("same_time", 1) and above["same_time"][1]["mean"] > 0
    assert all(value["mean"] + value["ci95"] < 0 for values in below.values() for value in values)
    assert sorted(cell[arm]["instances_annealed_cheaper"] for cell in far for arm in arms) == [9, 10, 10, 10] and far[0]["same_time"]["instances_annealed_cheaper"] == 9
    assert all(cell["annealed"]["groups_on_one_truck"]["mean"] == 1.0 for cell in cells)
    assert all(cell["qubos_of_the_run"] == cell["qubos"] == 3 * cell["runs"] for cell in near) and all(cell["qubos"] == 2 * cell["runs"] for cell in far)
    more = [value["mean"] for values in above.values() for value in values]
    share = [[100 * cell["same_number"]["groups_on_one_truck"]["mean"] for cell in of] for of in (near, far)]
    finished = {int(plans): 0 for cell in cells for plans in cell["plans_in_time"]}
    for cell in cells:
        for plans, runs in cell["plans_in_time"].items():
            finished[int(plans)] += runs
    assert max(finished) == 4
    less = {arm: [-value["mean"] for value in below[arm]] for arm in arms}
    return [
        f"on average they cost {min(more):.0f} to {max(more):.0f}\\% more than the random ones",
        f"cost {less['same_number'][0]:.0f} and {less['same_number'][1]:.0f}\\% less at an equal number of words and "
        f"{less['same_time'][0]:.0f} and {less['same_time'][1]:.0f}\\% less at equal time",
        f"{above['same_number'][0]['mean']:.1f} and {above['same_number'][1]['mean']:.1f}\\% more at an equal number of words and "
        f"{above['same_time'][0]['mean']:.1f} and {above['same_time'][1]['mean']:.1f}\\% more at equal time",
        f"cost {less['same_number'][0]:.1f} and {less['same_number'][1]:.1f}\\% less at an equal number of words and "
        f"{less['same_time'][0]:.1f} and {less['same_time'][1]:.1f}\\% less at equal time",
        f"the annealers save {less['same_time'][0]:.0f} and {less['same_time'][1]:.0f}\\% of the cost at equal time",
        f"with 120 annealing cost {min(min(v) for v in less.values()):.0f} to {max(max(v) for v in less.values()):.0f}\\% less",
        f"for {share[0][0]:.0f} and {share[0][1]:.0f}\\% of the groups with 90 stops and for {share[1][0]:.0f} and {share[1][1]:.0f}\\% with 120",
        f"{near[0]['words'][0]} words for \\texttt{{neal}}", f"{number(near[1]['words'][0])} for the NumPy annealer",
        f"the second of two was the same in {sum(cell['runs_with_the_same_qubos'] for cell in far)} of {sum(cell['runs'] for cell in far)} runs",
        f"in {finished[0]} of the {sum(finished.values())} runs none was", f"In {finished[0]} runs no random plan was finished in time",
    ]


def pricing_rows(e46: dict) -> list:
    """Evaluations until the error is reached, against the price on the grid and against the exact price."""
    rows = []
    for key, name in PRICERS.items():
        cells = [name]
        for target in ("grid", "exact"):
            for error in ("0.1", "0.03", "0.01"):
                cost = e46["cost_for_error"][target][error][key]
                cells.append("not reached" if cost is None else number(cost))
        rows.append(" & ".join(cells) + r" \\")
    return rows


def portfolio_rows(e45: dict) -> list:
    rows = []
    for key, name in SELECTIONS.items():
        cell = e45["summary"]["all"][key]
        runs = cell["runs"]
        rows.append(" & ".join([
            name, f"{cell['runs_at_lowest_J']}/{runs}", f"{cell['runs_with_the_return_possible']}/{runs}", f"{cell['largest_points_below_possible']:.2f}",
            pm(cell["return_points_below_possible_without_limits"], 2)]) + r" \\")
    return rows


def sentences(e44: dict, e45: dict, e46: dict) -> list:
    equal, plans = e44["equal_time"]["summary"], e44["plans"]["summary"]
    runs, cheaper = sum(c["runs"] for c in equal.values()), sum(c["pyvrp_cheaper"] for c in equal.values())
    above = [equal[f"{size}|{method}"]["annealed_above_pyvrp_pct"]["mean"] for size in SIZES for method in ("qubo-annealing", "simulated-annealing")]
    left = [plans["regional_food_redistributor_demo"][m]["left_out"] for m in ("qubo-annealing", "simulated-annealing")]
    exact = e44["exact"]
    by_instance: dict = {}
    for r in e44["plans"]["pyvrp"]:
        by_instance.setdefault((r["preset"], r["instance_seed"]), []).append(r)
    (short,) = [runs_of for runs_of in by_instance.values() if min(runs_of, key=lambda r: r["objective"])["left_out"]]
    cheapest, full = min(short, key=lambda r: r["objective"]), min(r["objective"] for r in short if not r["left_out"])
    assert not any(r["left_out"] for r in e44["plans"]["pyvrp"] if r["limit"] == e44["plans"]["product_iterations"])
    slope = e46["quasi_monte_carlo_slope"]
    best, stored = e46["lowest_error_exact"]["amplitude_estimation"], e44["equal_time"]["runs_as_stored"]
    assert all(cell["annealed_above_pyvrp_pct"]["n"] == 10 for cell in equal.values()) and stored == runs
    shown = [p for instance in e45["instances"] for p in instance["portfolios"]]
    assert all(p["meets_the_limits"] for p in shown) and min(p["J_above_lowest"] for p in shown) > -1e-6
    return [
        f"PyVRP found a cheaper plan in {cheaper} of {runs} comparisons",
        f"the annealed plans cost {above[0]:.0f}, {above[1]:.0f}, {above[2]:.0f} and {above[3]:.0f}\\% more",
        f"{left[0]:.1f} and {left[1]:.1f} stops",
        f"On one instance of {cheapest['served'] + cheapest['left_out']} stops it leaves {'one' if cheapest['left_out'] == 1 else cheapest['left_out']} stop out",
        f"the cheapest plan that serves every stop costs {100 * (full / cheapest['objective'] - 1):.1f}\\% more there",
        f"PyVRP serves every stop on all {len(by_instance)} instances",
        f"{exact['instances']} instances of {exact['size']['stops']} stops",
        f"a grid of {e46['sum_over_the_grid']['evaluations']} prices",
        f"is off by {abs(e46['bias']):.3f}",
        f"slope of ${slope['value']:.2f}$ [${slope['ci95'][0]:.2f}$, ${slope['ci95'][1]:.2f}$]",
        f"no error below {best:.3f}",
        f"differ by at most ${e45['largest_difference_of_the_two_solvers'] * 1e9:.1f}\\times10^{{-9}}$",
        f"at most {100 * e45['limits']['largest_weight']:.2f}\\% in one asset and a Herfindahl index, the sum of the squared weights, of at most {e45['limits']['herfindahl']:.4f}",
        f"All {len(shown)} displayed portfolios meet these limits; 0.33 would exclude {sum(p['herfindahl'] > 0.33 for p in shown if p['arm'] == 'method')} of the "
        f"{e45['summary']['all']['method']['runs']} of QAOA",
    ]


def routing_figure(e44: dict) -> None:
    plt = mpl()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    short = {"pyvrp_5000": "PyVRP", "construction": "construction", "qubo-annealing": "neal", "simulated-annealing": "NumPy"}
    looks = {"pyvrp_5000": "tab:green", "construction": "tab:blue", "qubo-annealing": "tab:orange", "simulated-annealing": "tab:red"}
    for ax, (size, title) in zip(axes, SIZES.items()):
        for place, key in enumerate(short):
            cell = e44["plans"]["summary"][size][key]
            n = len(cell["instances"])
            ax.plot([place + 0.28 * (k / (n - 1) - 0.5) for k in range(n)], sorted(cell["instances"]), "o", color=looks[key], ms=3.5, alpha=0.75)
            ax.errorbar(place + 0.3, cell["gap_pct"]["mean"], yerr=cell["gap_pct"]["ci95"], fmt="s", color="0.15", ms=4, capsize=2, lw=1)
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set(title=title, xticks=range(len(short)), xticklabels=list(short.values()), xlim=(-0.5, len(short) - 0.3), ylim=(-0.1, 200))
        ax.set_yticks([0, 1, 10, 100], ["0", "1", "10", "100"])
    axes[0].set_ylabel("cost above the best plan known (%)")
    fig.tight_layout()
    fig.savefig(FIGURES / "routing_costs.pdf")
    print("wrote", FIGURES / "routing_costs.pdf")


def pricing_figure(e46: dict) -> None:
    plt = mpl()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    looks = {"amplitude_estimation": ("tab:purple", "o"), "grid_samples": ("0.5", "s"), "antithetic_paths": ("tab:orange", "^"), "quasi_monte_carlo": ("tab:green", "v")}
    names = {"amplitude_estimation": "amplitude estimation", "grid_samples": "sampling of the grid", "antithetic_paths": "antithetic paths", "quasi_monte_carlo": "quasi-Monte Carlo"}
    for ax, field, title in ((axes[0], "rmse_grid", "Against the price on the grid"), (axes[1], "rmse_exact", "Against the exact price")):
        for key, (colour, marker) in looks.items():
            rows = [r for r in e46["methods"][key] if r[field] >= 1e-4]
            ax.plot([r["cost"] for r in rows], [r[field] for r in rows], marker, color=colour, ms=3.5, lw=1.1, ls="-", label=names[key])
        ax.axhline(abs(e46["bias"]), color="0.35", lw=0.8, ls="--")
        ax.set(xscale="log", yscale="log", title=title, xlabel="payoff evaluations", ylim=(1e-4, 5))
    axes[1].plot(e46["sum_over_the_grid"]["evaluations"], e46["sum_over_the_grid"]["error_exact"], "D", color="tab:red", ms=5, label="sum over the grid")
    axes[0].set_ylabel("root mean square error")
    handles, labels = axes[1].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc="lower left", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "pricing_targets.pdf")
    print("wrote", FIGURES / "pricing_targets.pdf")


def main() -> None:
    e44, e45, e46, e47 = (load(name) for name in ("e44_fleet_specialist", "e45_portfolio_continuous", "e46_pricing_targets", "e47_fleet_null"))
    if "--figure" in sys.argv:
        routing_figure(e44)
        pricing_figure(e46)
        return
    tables = {"routing": routing_rows(e44), "control of routing": control_rows(e47), "portfolio": portfolio_rows(e45), "pricing": pricing_rows(e46),
              "text": sentences(e44, e45, e46) + control_sentences(e47)}
    if "--check" in sys.argv:
        text = " ".join(PAPER.read_text(encoding="utf-8").split())
        missing = [f"{name}: {row}" for name, rows in tables.items() for row in rows if " ".join(row.split()) not in text]
        total = sum(len(rows) for rows in tables.values())
        print(f"{total - len(missing)} of {total} rows and sentences of E44 to E47 stand in main.tex")
        if missing:
            raise SystemExit("missing:\n  " + "\n  ".join(missing))
        return
    for name, rows in tables.items():
        print(f"% {name}")
        print("\n".join(rows))


if __name__ == "__main__":
    main()
