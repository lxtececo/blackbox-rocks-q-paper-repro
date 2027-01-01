"""Further diagrams of single experiments, drawn from the stored results.

``mlae_depth.pdf``: option pricing (E1). The error of each schedule of the
amplitude estimation against the two-qubit gates of its deepest circuit,
with the Cramer-Rao bound, and the probability that no two-qubit gate of
that circuit fails at an error rate of one in a thousand.

``facility_gaps.pdf``: facility location (E2), cost against the proven
optimum of the capacitated problem. Left, before the classical repair: the
optimum of the QUBO itself and the raw samples of the two annealers. Right,
after the shared repair and local search, next to the platform's heuristic;
only the plans that keep every rule (E43).

``routing_gaps.pdf``: vehicle routing (E5, the run with version 0.11.0). Left,
the stops the annealed plans leave out; right, their length per served stop
against the classical construction: the ten instances of each size and
sampler, with their mean.

``hardware_portfolio.pdf``: hardware rounds 3 and 6 (E22, E28). Left, round
3: the probability of the optimum in one shot at 8, 12 and 16 assets, for
the noiseless circuit, the device, its nulls and uniform strings. Right,
round 6 at 8 assets: the approximation ratio of the start angles, of angles
trained on the device after six and after twelve values, of transferred
angles and of the nulls, on the device and for the exact state.

``hardware_estimation.pdf``: hardware round 5 (E27). Left, the 600
amplitude estimates of the three qubit sets around the amplitude, with the
tolerance of the planned test. Right, the mean squared error of each set
relative to ideal unamplified sampling at equal queries.

Reads results only and sends no job. The numbers that are drawn are written
next to the figures, so that a changed result is noticed::

    python further_figures.py           # draw the figures and write their numbers
    python further_figures.py --check   # fail if the stored results no longer give those numbers
"""

from __future__ import annotations

import glob
import json
import sys

from common import FIGURES, RESULTS, mpl

NUMBERS = FIGURES / "further_figures.json"
FIGURE_FILES = ("mlae_depth.pdf", "facility_gaps.pdf", "routing_gaps.pdf", "hardware_portfolio.pdf",
                "hardware_estimation.pdf")
ERROR_RATE = 1e-3                                                        # of a two-qubit gate, as in the paper's table
ANNEALERS = (("dwave", "neal"), ("numpy", "NumPy"))                      # stored key, name in the paper
ROUTES = (("regional_food_redistributor_demo", "90 stops"), ("metro_grocery_last_mile", "120 stops"))
ROUTE_SAMPLERS = (("qubo-annealing", "neal"), ("simulated-annealing", "NumPy SA"))
ARMS = (("S", "start\n(S)"), ("D5", "six values\n(D5)"), ("D12", "twelve values\n(D12)"),
        ("T", "transferred\n(T)"), ("null", "nulls"))
BIN, BINS = 0.002, 15                                                    # histogram of round 5: width, bins each side


def cell(c: dict) -> list:
    return [round(c["mean"], 6), round(c["ci95"], 6)]


def depth() -> dict:
    """E1 per schedule: largest Grover power, RMSE [value, low, high], bound, CX gates of the deepest circuit, P_ok."""
    stored = json.loads((RESULTS / "e1_montecarlo.json").read_text())
    counted = {row["grover_power"]: row["cx"] for row in stored["resources"]}
    base, step = counted[0], counted[1] - counted[0]
    assert all(cx == base + step * k for k, cx in counted.items()), "the gate count is not linear in the power"
    schedules = []
    for row in stored["mlae"]:
        gates = base + step * row["max_power"]
        schedules.append({"power": row["max_power"], "gates": gates, "bound": round(row["crlb"], 6),
                          "rmse": [round(row["rmse_target"], 6)] + [round(v, 6) for v in row["rmse_ci"]],
                          "p_ok": float(f"{(1 - ERROR_RATE) ** gates:.4g}")})
    return {"error_rate": ERROR_RATE, "gates_at_power": [base, step], "schedules": schedules}


def facility() -> dict:
    """Per instance (QUBO variables): cost against the proven optimum in percent, [mean, half-width] over 10 seeds."""
    stored = json.loads((RESULTS / "e2_facility.json").read_text())
    valid = json.loads((RESULTS / "e43_checks_with_a_run.json").read_text())["plans"]["cells"]
    return {str(row["qubo_vars"]): {
        "qubo_optimum": round(row["qubo_target"]["gap_to_exact_pct"], 4),
        "heuristic": round(row["benchmark_gap_to_exact_pct"], 4),
        "raw": {name: cell(row["samplers"][key]["raw_gap_pct"]) for key, name in ANNEALERS if key in row["samplers"]},
        "refined": {name: cell(valid[f"{row['scenario']} {key} default"]["valid"]["gap_pct"])
                    for key, name in ANNEALERS if key in row["samplers"]},
    } for row in stored["rows"]}


def routing() -> dict:
    """Per size and sampler: stops left out and distance per served stop against the construction in percent."""
    stored = json.loads((RESULTS / "e5_fleet_v0.11.0.json").read_text())
    assert not any(row["benchmark_unassigned"] for row in stored["rows"]), "the construction left a stop out"

    def block(preset: str, method: str, field: str) -> dict:
        rows = [r for r in stored["rows"] if (r["preset"], r["method"]) == (preset, method)]
        means = [sum(r[field] for r in rows if r["instance_seed"] == seed) / len(stored["solver_seeds"])
                 for seed in stored["instance_seeds"]]
        return {"mean": cell(stored["summary"][f"{preset}|{method}"][field]), "instances": [round(v, 4) for v in means]}

    return {f"{stops}, {name}": {"left_out": block(preset, method, "unassigned"),
                                 "per_stop": block(preset, method, "distance_per_stop_delta_pct")}
            for preset, stops in ROUTES for method, name in ROUTE_SAMPLERS}


def portfolio() -> dict:
    """Round 3 per size: gates, probability of the optimum per shot; round 6 per arm: ratio on the device and exact."""
    round_3 = json.loads((RESULTS / "e22_hardware_portfolio_qaoa.json").read_text())
    (path,) = glob.glob(str(RESULTS / "e28_hardware_qaoa_device_training_ibm_fez_*.json"))
    round_6 = json.loads(open(path).read())
    sizes = {}
    for n, block in round_3["summary"].items():
        p, kept = block["p_optimum"], block["p_optimum"]["retained_fraction"]
        sizes[n] = {"gates": round(block["circuits"]["two_qubit_gates"]["mean"]),
                    "noiseless": cell(p["ideal"]), "device": cell(p["qaoa"]), "nulls": cell(p["null"]),
                    "uniform": p["uniform"],
                    "kept_share": [round(kept["estimate"], 4), round(kept["ci95"][0], 4), round(kept["ci95"][1], 4)]}
    seen = round_6["descriptive"]
    return {"round 3": {"device": round_3["execution"], "sizes": sizes},
            "round 6": {"device": round_6["execution"], "p": round(round_6["primary"]["p"], 4),
                        "on the device": {arm: cell(seen["ratio"][arm]) for arm, _ in ARMS},
                        "exact state": {arm: cell(seen["exact_ratio"][arm]) for arm, _ in ARMS if arm != "null"}}}


def estimation() -> dict:
    """Round 5: estimates per bin of their error for each qubit set, the tolerance, hits, and rho with its interval."""
    (path,) = glob.glob(str(RESULTS / "e27_hardware_amplitude_estimation_ibm_marrakesh_20261120T215106Z.json"))
    stored = json.loads(open(path).read())
    truth, rule = stored["true_amplitude"], stored["criterion"]
    # the schedule of the planned test: the one with the primary number of repetitions
    (schedule,) = [s for s in stored["schedules"] if s["repetitions_per_set"] == stored["plan"]["primary_repetitions"]]
    sets = {}
    for block, hits, rho in zip(stored["sets"], rule["hits_per_set"], stored["rho"]["per_set"]):
        errors = [row[0] - truth for row in block["estimates"]["ae_amplitude_c_f"][str(schedule["largest_power"])]]
        assert sum(abs(e) <= rule["tolerance"] for e in errors) == hits, "the hits of a set are not those of the estimates"
        counts = [0] * (2 * BINS)
        for e in errors:
            index = int((e + BIN * BINS) // BIN)
            assert 0 <= index < 2 * BINS, "an estimate lies outside the bins that are drawn"
            counts[index] += 1
        sets[", ".join(str(q) for q in block["layout"])] = {
            "per_bin": counts, "hits": hits, "estimates": len(errors),
            "rho": [round(rho["value"], 4), round(rho["ci95"][0], 4), round(rho["ci95"][1], 4)]}
    pooled = stored["rho"]
    return {"device": stored["execution"], "tolerance": round(rule["tolerance"], 6), "bin": BIN,
            "ideal_hit_rate": round(rule["q0"], 4), "hit_rate": round(rule["hit_rate"], 4), "p": round(rule["p"], 4),
            "sets": sets, "all": [round(pooled["value"], 4), round(pooled["ci95"][0], 4), round(pooled["ci95"][1], 4)]}


def numbers() -> dict:
    return {"mlae_depth": depth(), "facility_gaps": facility(), "routing_gaps": routing(),
            "hardware_portfolio": portfolio(), "hardware_estimation": estimation()}


def draw_depth(data: dict) -> None:
    plt = mpl()
    fig, axis = plt.subplots(figsize=(3.6, 2.6))
    rows = data["schedules"]
    gates = [row["gates"] for row in rows]
    axis.errorbar(gates, [row["rmse"][0] for row in rows],
                  yerr=[[row["rmse"][0] - row["rmse"][1] for row in rows], [row["rmse"][2] - row["rmse"][0] for row in rows]],
                  fmt="o", color="tab:blue", ms=3.5, lw=0.9, capsize=2, label="error of the estimate (RMSE)")
    axis.plot(gates, [row["bound"] for row in rows], color="black", lw=0.9, ls="--", label="Cramer-Rao bound")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("two-qubit gates of the deepest circuit")
    axis.set_ylabel("error of the price")
    right = axis.twinx()
    right.plot(gates, [row["p_ok"] for row in rows], color="0.45", lw=0.9, marker="s", ms=2.5,
               label="no two-qubit gate fails")
    right.set_yscale("log")
    right.set_ylim(1e-6, 3)
    right.set_ylabel("probability that no gate fails", color="0.35")
    right.tick_params(axis="y", colors="0.35")
    handles = axis.get_legend_handles_labels()[0] + right.get_legend_handles_labels()[0]
    labels = axis.get_legend_handles_labels()[1] + right.get_legend_handles_labels()[1]
    axis.legend(handles, labels, fontsize=5.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES / "mlae_depth.pdf")


def draw_facility(data: dict) -> None:
    plt = mpl()
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.6))
    x, style = range(len(data)), {"neal": ("o", "tab:blue", -0.12), "NumPy": ("s", "tab:orange", 0.12)}
    left.plot(x, [row["qubo_optimum"] for row in data.values()], marker="D", color="black", ls="", ms=4,
              label="optimum of the QUBO (exact)")
    right.plot(x, [row["heuristic"] for row in data.values()], marker="x", color="0.25", ls="", ms=5,
               label="the platform's heuristic")
    for name, (marker, colour, shift) in style.items():
        for axis, stage in ((left, "raw"), (right, "refined")):
            at = [(i + shift, row[stage][name]) for i, row in enumerate(data.values()) if name in row[stage]]
            axis.errorbar([i for i, _ in at], [c[0] for _, c in at], yerr=[c[1] for _, c in at], fmt=marker,
                          color=colour, ms=3.5, lw=0.9, capsize=2, label=f"annealing, {name}")
    for axis in (left, right):
        axis.axhline(0, color="black", lw=0.7, ls="--")
        axis.set_xticks(list(x))
        axis.set_xticklabels([f"{int(v):,}" for v in data])
        axis.set_xlabel("QUBO variables of the instance")
        axis.legend(fontsize=6, loc="upper left")
    left.set_ylim(-62, 105)                                   # room for the legend above the samples
    left.set_ylabel("cost against the proven optimum (%)")
    left.set_title("Before repair: samples of the QUBO")
    right.set_ylabel("cost against the proven optimum (%)")
    right.set_title("After repair and local search")
    fig.tight_layout()
    fig.savefig(FIGURES / "facility_gaps.pdf")


def draw_routing(data: dict) -> None:
    plt = mpl()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
    for axis, field in zip(axes, ("left_out", "per_stop")):
        for i, block in enumerate(row[field] for row in data.values()):
            spread = [i - 0.18 + 0.04 * k for k in range(len(block["instances"]))]
            axis.plot(spread, block["instances"], marker="o", color="tab:blue", alpha=0.55, ls="", ms=3,
                      label="one instance, mean of 5 seeds" if i == 0 else None)
            axis.errorbar(i + 0.3, block["mean"][0], yerr=block["mean"][1], fmt="s", color="black", ms=3.5, lw=0.9,
                          capsize=2.5, label="mean of the instances" if i == 0 else None)
        axis.axhline(0, color="black", lw=0.7, ls="--")
        axis.set_xticks(range(len(data)))
        axis.set_xticklabels([name.replace(", ", ",\n") for name in data], fontsize=6.5)
    axes[0].set_ylabel("stops left out (the classical\nconstruction: none)")
    axes[1].set_ylabel("distance per served stop against\nthe classical construction (%)")
    axes[0].legend(fontsize=6, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "routing_gaps.pdf")


def draw_portfolio(data: dict) -> None:
    plt = mpl()
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.6))
    sizes = data["round 3"]["sizes"]
    x = range(len(sizes))
    for key, marker, colour, line in (("noiseless", "D", "black", "--"), ("device", "o", "tab:blue", "-"),
                                      ("nulls", "x", "0.45", ":")):
        cells = [block[key] for block in sizes.values()]
        left.errorbar(x, [c[0] for c in cells], yerr=[c[1] for c in cells], marker=marker, color=colour, ls=line,
                      ms=3.5, lw=0.9, capsize=2, label={"noiseless": "noiseless circuit", "device": "device",
                                                         "nulls": "nulls on the device"}[key])
    left.plot(x, [block["uniform"] for block in sizes.values()], marker="_", color="0.2", ls="", ms=9,
              label="uniform strings")
    for i, block in enumerate(sizes.values()):
        left.annotate(f"kept {100 * block['kept_share'][0]:.{0 if block['kept_share'][0] > 0.05 else 1}f}%",
                      (i, block["device"][0]), textcoords="offset points", xytext=(6, 5), fontsize=6, color="tab:blue")
    left.set_yscale("log")
    left.set_xticks(list(x))
    left.set_xticklabels([f"{n} assets\n{block['gates']} gates" for n, block in sizes.items()], fontsize=6.5)
    left.set_xlim(-0.35, len(sizes) - 0.45)
    left.set_ylabel("probability of the optimum in one shot")
    left.set_title(f"Round 3: transferred angles ({data['round 3']['device']})")
    left.legend(fontsize=5.5, loc="lower left")
    block = data["round 6"]
    names = [key for key, _ in ARMS]
    right.bar(range(len(names)), [block["on the device"][key][0] for key in names], 0.6,
              yerr=[block["on the device"][key][1] for key in names], color="tab:blue", alpha=0.85,
              error_kw={"lw": 0.7, "capsize": 2}, label="on the device")
    for i, key in enumerate(names):
        if key in block["exact state"]:
            right.hlines(block["exact state"][key][0], i - 0.36, i + 0.36, color="black", lw=1.0, ls="--",
                         label="exact state of the same angles" if i == 0 else None)
    right.axhline(0, color="0.4", lw=0.5)
    right.set_xticks(range(len(names)))
    right.set_xticklabels([label for _, label in ARMS], fontsize=6)
    right.set_ylabel("approximation ratio")
    right.set_title(f"Round 6: training on the device ({block['device']})")
    right.legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "hardware_portfolio.pdf")


def draw_estimation(data: dict) -> None:
    plt = mpl()
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.5), gridspec_kw={"width_ratios": [1.5, 1]})
    edges = [data["bin"] * (k - BINS) for k in range(2 * BINS)]
    below = [0] * (2 * BINS)
    for (name, block), colour in zip(data["sets"].items(), ("tab:blue", "tab:orange", "tab:green")):
        left.bar(edges, block["per_bin"], data["bin"], bottom=below, align="edge", color=colour, alpha=0.85,
                 label=f"qubits {name}: {block['hits']} of {block['estimates']}")
        below = [a + b for a, b in zip(below, block["per_bin"])]
    for sign in (-1, 1):
        left.axvline(sign * data["tolerance"], color="black", lw=0.9, ls="--",
                     label="tolerance of the test" if sign < 0 else None)
    left.set_xlabel("estimate minus amplitude")
    left.set_ylabel("estimates")
    left.set_title("600 estimates of 2,450 queries each")
    left.legend(fontsize=5.5, loc="upper left", title="within the tolerance", title_fontsize=5.5)
    cells = [block["rho"] for block in data["sets"].values()] + [data["all"]]
    for i, (value, low, high) in enumerate(cells):
        right.errorbar(i, value, yerr=[[value - low], [high - value]], fmt="o", ms=4, lw=0.9, capsize=2.5,
                       color=("tab:blue", "tab:orange", "tab:green", "black")[i])
    right.axhline(1, color="black", lw=0.7, ls="--")
    right.set_xticks(range(len(cells)))
    right.set_xticklabels([f"({name})" for name in data["sets"]] + ["all three"], fontsize=5.5, rotation=20)
    right.set_xlim(-0.5, len(cells) - 0.5)
    right.set_ylabel("mean squared error against\nideal unamplified sampling")
    right.set_title("Below 1: a gain at equal queries")
    fig.tight_layout()
    fig.savefig(FIGURES / "hardware_estimation.pdf")


def drawn_values(node) -> int:
    """Every number of the drawn data."""
    if isinstance(node, dict):
        return sum(drawn_values(value) for value in node.values())
    if isinstance(node, list):
        return sum(drawn_values(value) for value in node)
    return int(isinstance(node, (int, float)) and not isinstance(node, bool))


def main(argv: list[str]) -> int:
    data = numbers()
    if "--check" in argv:
        stored = json.loads(NUMBERS.read_text()) if NUMBERS.exists() else None
        missing = [name for name in FIGURE_FILES if not (FIGURES / name).exists()]
        if stored != data or missing:
            print("the figures were not drawn from the stored results as they are now: run further_figures.py")
            return 1
        count = drawn_values(data)
        print(f"{len(FIGURE_FILES)} further figures: {count} of {count} drawn values agree with the stored results")
        return 0
    draw_depth(data["mlae_depth"])
    draw_facility(data["facility_gaps"])
    draw_routing(data["routing_gaps"])
    draw_portfolio(data["hardware_portfolio"])
    draw_estimation(data["hardware_estimation"])
    NUMBERS.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    print(f"wrote {', '.join(FIGURE_FILES)} and {NUMBERS.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
