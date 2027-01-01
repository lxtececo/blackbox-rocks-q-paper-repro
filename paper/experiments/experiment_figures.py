"""Diagrams of single experiments, drawn from the stored results.

``hardware_bindings.pdf``: hardware rounds 2A and 4, one transpiled circuit
bound three ways. Left, the approximation ratio of each binding; right, its
share of constraint-satisfying samples; both with their ideal values.

``mission_sizes.pdf``: mission resource allocation. Left, the gap of the best
plan by instance size at equal numbers of reads (E31, part A); right, the
same at equal time, up to the larger sizes (E32).

``portfolio_methods.pdf``: portfolio selection (E20). The share of all
selections that are cheaper than the returned one, for each method and its
null, at 8, 12 and 16 assets.

``planned_step0.pdf``: the plan of hardware round 12 (E37, step 0, a
simulation). The share of the ideal excess that the circuit keeps, and the
chance that the planned test rejects, against the error of one two-qubit
gate, with the figures the provider publishes for the two devices.

``hardware_staleness.pdf``: hardware round 8 (E30). Left, the share of
constraint-satisfying samples of the three placements and the null; right,
the score of each placement under the error data that chose it and under
the data of the job.

``orbital_orientation.pdf``: the pipeline on N$_2$ at four orientations of
its degenerate orbitals (E35 and E12). Per setting, the error of random
strings over that of the pipeline (the strings of E43, with exactly the
size of the sampled space), and the error of the pipeline over that of
selected CI.

``sqd_selected_ci.pdf``: the pipeline, random strings and the oracle
against the curve of selected CI (E12, controls of E43).

``rydberg_mis.pdf``: site selection (E3, checks of E43). Left, the optimal
readouts of both mappings; middle, the sweep duration; right, the share of
layouts the mapping accepts and the share that fits the machine once its
atoms are moved to rows.

``equal_dimension.pdf``: hardware rounds 7 and 11 at equal subspace
dimension (E38). Per sample set, the error of the device's samples, of
strings with their marginals, of uniform bits and of the simulator's
samples against the number of strings of each spin they are held to, with
the selected CI of the same dimension.

``hardware_ion.pdf``: hardware round 12 (E37). Left, the
constraint-satisfying samples of each task; right, the share of the ideal
excess that the devices of rounds 2A, 4 and 12 kept, with what the two
simulations had given for round 12 before its tasks were sent.

``hardware_devices.pdf``: the circuit of round 2A on the devices of rounds
2A, 4, 12 and 13 (E14, E26, E37, E39). Left, the approximation ratio of
each binding on each device; right, the share of the ideal excess that each
device kept against the two-qubit gates of its circuit.

Reads results only and sends no job. The numbers that are drawn are written
next to the figures, so that a changed result is noticed::

    python experiment_figures.py           # draw the figures and write their numbers
    python experiment_figures.py --check   # fail if the stored results no longer give those numbers
"""

from __future__ import annotations

import glob
import json
import sys

from common import FIGURES, RESULTS, mpl
from mission_tables import LARGER, SIZES

NUMBERS = FIGURES / "experiment_figures.json"
FIGURE_FILES = ("hardware_bindings.pdf", "mission_sizes.pdf", "portfolio_methods.pdf", "planned_step0.pdf",
                "hardware_staleness.pdf", "orbital_orientation.pdf", "equal_dimension.pdf", "hardware_ion.pdf",
                "hardware_devices.pdf", "sqd_selected_ci.pdf", "rydberg_mis.pdf")
PORTFOLIO_ARMS = (("qaoa", "QAOA"), ("cvar_free", "CVaR-VQE,\nno cap"), ("cvar_k", "CVaR-VQE,\ncap $K$"),
                  ("bfdcqo", "BF-DCQO"), ("bfdcqo_lowshot", "BF-DCQO,\n32 shots"),
                  ("pce_free", "PCE,\nno cap"), ("pce_k", "PCE,\ncap $K$"))
#: stored arm and its label: null_beta is (gamma*, beta = 0), null_gamma is (gamma = 0, beta*).
BINDINGS = (("qaoa", "trained"), ("null_beta", r"null, $\beta = 0$"), ("null_gamma", r"null, $\gamma = 0$"))
ANGSTROM = r"$\AA$"
#: E38: (round, family, title of the panel) and (input, label, colour, line, marker).
EQUAL_SETS = (("round 11", "lucj", "Round 11, LUCJ circuit"), ("round 11", "sqdrift", "Round 11, SqDRIFT circuits"),
              ("round 7", "sqdrift", "Round 7, SqDRIFT circuits"))
EQUAL_ARMS = (("H", "device samples", "tab:blue", "-", "o"), ("HS", "their marginals", "tab:red", "--", "s"),
              ("U", "uniform bits", "0.45", ":", "x"), ("N", "simulator samples", "tab:green", "-.", "^"))


def _round_4() -> dict:
    (path,) = glob.glob(str(RESULTS / "e26_hardware_qaoa_replication_ibm_kingston_*.json"))
    return json.loads(open(path).read())


def bindings() -> dict:
    """Per round and binding: ratio, its 95% half-width, ideal ratio, share of valid samples and its interval (%)."""
    round_2a = json.loads((RESULTS / "e14_ibm_hardware_controls_qaoa.json").read_text())
    round_4 = _round_4()
    sources = (("round 2A", round_2a["backend"], round_2a["qaoa"]), ("round 4", round_4["execution"], round_4))
    out: dict = {}
    for name, device, block in sources:
        rows = {}
        for key, _label in BINDINGS:
            arm, valid = block["arms"][key], block["arms"][key]["feasible"]
            rows[key] = {
                "ratio": round(arm["approx_ratio"], 4), "ratio_ci95": round(arm["approx_ratio_ci95"], 4),
                "ideal_ratio": round(arm["ideal_approx_ratio"], 4),
                "valid_pct": round(100 * valid["rate"], 4),
                "valid_pct_ci95": [round(100 * valid["ci95"][0], 4), round(100 * valid["ci95"][1], 4)],
                "ideal_valid_pct": round(100 * valid["ideal_rate"], 4),
                "valid_count": valid["count"], "shots": arm["shots"],
            }
        out[name] = {"device": device, "bindings": rows,
                     "uniform_valid_pct": round(100 * block["tests"]["uniform_feasible_rate"], 4)}
    return out


def mission() -> dict:
    """Gap of the best plan in percent: [mean, half-width of the 95% interval] per size and arm."""
    part_a = json.loads((RESULTS / "e31_mission_allocation.json").read_text())["part_a"]["by_size"]
    equal = json.loads((RESULTS / "e32_mission_equal_time.json").read_text())["by_size"]
    cell = lambda c: [round(c["mean"], 4), round(c["ci95"], 4)]  # noqa: E731
    reads = {size: {"annealed, 64 reads": cell(part_a[size]["S"]["best_filled"]),
                    "null, 64 bitstrings": cell(part_a[size]["U"]["best_filled"]),
                    "null, 1,024 bitstrings": cell(part_a[size]["U16_best_filled"]),
                    "greedy": cell(part_a[size]["greedy"])} for size in SIZES}
    time = {size: {"annealed": cell(equal[size]["S"]), "null, equal time": cell(equal[size]["U_eq"]),
                   "null, half the time": cell(equal[size]["U_half"]),
                   "null, twice the time": cell(equal[size]["U_double"])} for size in SIZES + LARGER}
    return {"equal_reads": reads, "equal_time": time}


def portfolio() -> dict:
    """Per size and arm: [mean, half-width of the 95% interval] of the share of cheaper selections (%)."""
    stored = json.loads((RESULTS / "e20_portfolio_corrected.json").read_text())
    assert stored["primary_arms"] == [key for key, _ in PORTFOLIO_ARMS], "the arms of E20 changed"
    cell = lambda c: [round(c["mean"], 4), round(c["ci95"], 4)]  # noqa: E731
    return {str(n): {arm: {who: cell(stored["summary"][f"{arm}|{n}"][who]["rank_pct"]) for who in ("method", "null")}
                     for arm, _ in PORTFOLIO_ARMS} for n in stored["sizes"]}


def step0() -> dict:
    """E37, step 0: kept share and chance to reject by the error of a two-qubit gate, and the devices' own figures.

    marks: per device the three scenarios as [two-qubit error (%), kept share, chance].
    """
    stored = json.loads((RESULTS / "e37_ionq_matched_null_step0.json").read_text())
    names = {key: device["published"]["name"] for key, device in stored["devices"].items()}
    curves = {}
    for label, curve in stored["curves"].items():
        if label != "two_qubit_error":
            key, scenario = label.split(": ")
            curves[f"{names[key]}: {scenario}"] = {part: [round(v, 4) for v in values] for part, values in curve.items()}
    marks = {names[key]: [[round(100 * row["q2"], 3), round(row["kept_share"], 4), round(row["chance"], 4)]
                          for row in device["scenarios"]] for key, device in stored["devices"].items()}
    return {"two_qubit_error_pct": [round(100 * q, 1) for q in stored["curves"]["two_qubit_error"]],
            "bound": stored["bound"], "curves": curves, "marks": marks}


def staleness() -> dict:
    """Round 8 (E30): per arm the share of valid samples (%) with its interval, and the two scores of its placement."""
    (path,) = glob.glob(str(RESULTS / "e30_hardware_calibration_staleness_ibm_*.json"))
    stored = json.loads(open(path).read())

    def row(arm: str, of_its_choice: float | None, of_the_job: float, shared: int) -> dict:
        valid = stored["arms"][arm]["feasible"]
        return {"valid_pct": round(100 * valid["rate"], 4),
                "valid_pct_ci95": [round(100 * valid["ci95"][0], 4), round(100 * valid["ci95"][1], 4)],
                "valid_count": valid["count"], "shots": stored["arms"][arm]["shots"],
                "score_of_its_choice": of_its_choice, "score_of_the_job": of_the_job, "qubits_shared": shared}

    fresh = round(stored["fresh"]["score"], 4)
    arms = {"read at submission": row("fresh", fresh, fresh, stored["qubits"])}
    for age in stored["ages"]:
        if age["status"] == "tested":
            arms[f"{age['snapshot_age_h']:.1f} h old"] = row(
                age["arm"], round(age["score_under_snapshot"], 4), round(age["score_under_fresh_data"], 4),
                age["shared_physical_qubits"])
    arms["null"] = row("null", None, fresh, stored["qubits"])
    return {"device": stored["execution"], "arms": arms,
            "ideal_valid_pct": round(100 * stored["arms"]["fresh"]["feasible"]["ideal_rate"], 4),
            "uniform_valid_pct": round(100 * stored["signal_check"]["uniform_rate"], 4)}


def orientation() -> dict:
    """E35 and E12: per orientation and setting [random strings / pipeline, pipeline / selected CI], ratios of errors."""
    stored = json.loads((RESULTS / "e35_orbital_orientation.json").read_text())
    controls = _controls()["summary"]

    def rows(readouts: dict, group: str) -> list:
        assert [[r["bond"], r["cpt"]] for r in readouts["per_setting"]] == stored["settings"], "the settings of E35 changed"
        ratio = controls[group]["by_setting"]
        return [[round(ratio[f"{'equilibrium' if not r['bond'] else str(r['bond']) + ' A'}, effort {r['cpt']}"]["random_over_sampled"], 4),
                 round(r["pipeline_over_sci_mean"], 4)] for r in readouts["per_setting"]]

    solver = [round(stored["solver_orbitals"][key]["delta"], 1) for key in ("eq", "1.8")]
    found = [(block["delta_degrees"], f"{block['delta_degrees']:g}", rows(block["readouts"], f"E35, {block['delta_degrees']:g} degrees"))
             for block in stored["orientations"]]
    found.append((solver[0], f"{solver[0]}, {solver[1]} (solver)", rows(stored["stored_e12"]["readouts"], "E12, orbitals of the solver")))
    return {"settings": stored["settings"], "orientations": {label: values for _, label, values in sorted(found)}}


def _controls() -> dict:
    """The random and oracle strings of E43, with exactly the size of the sampled space."""
    return json.loads((RESULTS / "e43_checks_with_a_run.json").read_text())["dimensions"]


def selected_ci() -> dict:
    """E12 per bond length: the curve of selected CI, the S+D strings, and per run [size, pipeline, random, oracle] in mHa."""
    stored = json.loads((RESULTS / "e12_sqd_selected_ci.json").read_text())
    runs = _controls()["rows"]["E12, orbitals of the solver"]
    out = {}
    for bond, title in ((None, "equilibrium"), (1.8, "1.8 A")):
        point = stored["sd_strings"]["eq" if bond is None else str(bond)]
        out[title] = {"curve": [[d, round(e, 6)] for d, e in sorted((h["dim"], h["err"]) for h in stored["sci_curve"] if h["bond"] == bond)],
                      "S+D strings": [point["dim"], round(point["err"], 6)],
                      "runs": [[r["dimension"], round(r["sampled_err"], 6), round(r["random_err"], 6), round(r["oracle_err"], 6)]
                               for r in runs if r["bond"] == bond]}
    return out


def rydberg() -> dict:
    """E3 and E43: optimal readouts per instance, the sweep, and the share of layouts per ratio of spacing to closest pair."""
    stored = json.loads((RESULTS / "e3_rydberg.json").read_text())
    layouts = json.loads((RESULTS / "e43_checks_with_a_run.json").read_text())["layouts"]["by_ratio"]
    assert [round(b["accepted"], 9) for b in layouts] == [round(b["fraction"], 9) for b in stored["embeddability"]], "not the layouts of E3"
    return {"readouts": sorted([round(a["cutoff"]["raw_optimal_fraction"], 4), round(a["omega"]["raw_optimal_fraction"], 4)] for a in stored["ablation"]),
            "sweep": [[r["spacing_km"], round(r["duration_us"], 3), round(r["raw_optimal_fraction"], 4)] for r in stored["duration_sweep"]],
            "layouts": [[round(b["ratio_mid"], 3), round(b["accepted"], 4), round(b["in_rows"], 4)] for b in layouts]}


def equal_dimension() -> dict:
    """E38: per sample set and input, by strings of each spin: [mean error (mHa), smallest, largest, groups at the dimension]."""
    stored = json.loads((RESULTS / "e38_equal_dimension.json").read_text())
    out = {"dimensions": stored["dimensions"], "groups": len(stored["groups"]), "sets": {}}
    for name, family, title in EQUAL_SETS:
        block = {"selected CI": [round(stored["selected_ci_error_mha"][name][str(d)], 4) for d in stored["dimensions"]]}
        for arm, label, *_ in EQUAL_ARMS:
            by = stored["inputs"][f"{name}, {arm if arm == 'U' else family + ':' + arm}"]["by_dimension"]
            block[label] = [[round(by[str(d)]["error_mha"]["mean"], 4), round(by[str(d)]["error_mha"]["min"], 4),
                             round(by[str(d)]["error_mha"]["max"], 4), by[str(d)]["groups_at_the_dimension"]]
                            for d in stored["dimensions"]]
        out["sets"][title] = block
    return out


def ion() -> dict:
    """Round 12 (E37): valid samples per task, and per round [kept share of the ideal excess, its 95% interval]."""
    (path,) = glob.glob(str(RESULTS / "e37_ionq_matched_null_ionq-forte-enterprise-1_*.json"))
    stored = json.loads(open(path).read())
    round_2a = json.loads((RESULTS / "e14_ibm_hardware_controls_qaoa.json").read_text())
    round_4 = _round_4()
    cell = lambda c: [round(c["estimate"], 4), round(c["ci95"][0], 4), round(c["ci95"][1], 4)]  # noqa: E731
    (shots,) = {task["shots"] for task in stored["tasks"]}
    device = stored["job"]["device_name"]
    return {"device": device, "shots_per_task": shots,
            "per_task": {name: [task["constraint_satisfying"] for task in stored["tasks"] if task["label"] == name]
                         for name in ("trained", "null")},
            "ideal_per_task": round(shots * stored["arms"]["trained"]["feasible"]["ideal_rate"], 4),
            "uniform_per_task": round(shots * stored["null_against_uniform"]["uniform_rate"], 4),
            "kept_share": {f"round 2A\n{round_2a['backend']}": cell(round_2a["qaoa"]["tests"]["retained_fraction_of_feasible_excess"]),
                           f"round 4\n{round_4['execution']}": cell(round_4["tests"]["retained_fraction_of_feasible_excess"]),
                           f"round 12\n{device}": cell(stored["kept_share_of_ideal_excess"])},
            "predicted": {"step 0": round(stored["rule_row_at_submission"]["kept_share"], 4),
                          "the vendor's model": round(stored["vendor_model_row_at_submission"]["kept_share"], 4)}}


def devices() -> dict:
    """The circuit of round 2A on five devices: two-qubit gates, [ratio, half-width] per binding, kept share with interval."""
    (path,) = glob.glob(str(RESULTS / "e37_ionq_matched_null_ionq-forte-enterprise-1_*.json"))
    ion_round = json.loads(open(path).read())
    (path,) = glob.glob(str(RESULTS / "e39_braket_matched_null_iqm-garnet_*.json"))
    garnet = json.loads(open(path).read())
    # Cepheus-1-108Q: the further job of round 13; its first job has no main task and the screen is no test
    cepheus = json.loads((RESULTS / "e39_braket_matched_null_rigetti-cepheus_20261229T223634Z.json").read_text())
    round_2a = json.loads((RESULTS / "e14_ibm_hardware_controls_qaoa.json").read_text())
    round_4 = _round_4()
    cell = lambda c: [round(c["estimate"], 4), round(c["ci95"][0], 4), round(c["ci95"][1], 4)]  # noqa: E731
    arm = lambda a: [round(a["approx_ratio"], 4), round(a["approx_ratio_ci95"], 4)]  # noqa: E731
    three = lambda arms: {key: arm(arms[key]) for key, _ in BINDINGS}  # noqa: E731
    kept = "retained_fraction_of_feasible_excess"
    return {"ideal_ratio": round(round_2a["qaoa"]["arms"]["qaoa"]["ideal_approx_ratio"], 4), "devices": {
        f"round 2A\n{round_2a['backend']}": {"gates": round_2a["qaoa"]["two_qubit_gates"],
                                            "ratios": three(round_2a["qaoa"]["arms"]),
                                            "kept_share": cell(round_2a["qaoa"]["tests"][kept])},
        f"round 4\n{round_4['execution']}": {"gates": round_4["circuit"]["two_qubit_gates"], "ratios": three(round_4["arms"]),
                                            "kept_share": cell(round_4["tests"][kept])},
        f"round 12\n{ion_round['job']['device_name']}": {
            "gates": ion_round["gates"]["zz"],
            "ratios": {"qaoa": arm(ion_round["arms"]["trained"]), "null_beta": arm(ion_round["arms"]["null"])},
            "kept_share": cell(ion_round["kept_share_of_ideal_excess"])},
        f"round 13\n{garnet['job']['device_name']}": {"gates": garnet["circuit"]["two_qubit_gates"],
                                                     "ratios": three(garnet["arms"]),
                                                     "kept_share": cell(garnet["tests"][kept])},
        f"round 13\n{cepheus['job']['device_name']}": {"gates": cepheus["circuit"]["two_qubit_gates"],
                                                      "ratios": three(cepheus["arms"]),
                                                      "kept_share": cell(cepheus["tests"][kept])}}}


def numbers() -> dict:
    return {"hardware_bindings": bindings(), "mission_sizes": mission(), "portfolio_methods": portfolio(),
            "planned_step0": step0(), "hardware_staleness": staleness(), "orbital_orientation": orientation(),
            "equal_dimension": equal_dimension(), "hardware_ion": ion(), "hardware_devices": devices(),
            "sqd_selected_ci": selected_ci(), "rydberg_mis": rydberg()}


def draw_bindings(data: dict) -> None:
    plt = mpl()
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.5))
    width, colours = 0.36, {"round 2A": "tab:blue", "round 4": "tab:red"}
    for shift, (name, block) in zip((-width / 2, width / 2), data.items()):
        rows = [block["bindings"][key] for key, _ in BINDINGS]
        x = [i + shift for i in range(len(rows))]
        label = f"{name} ({block['device']})"
        left.bar(x, [r["ratio"] for r in rows], width, yerr=[r["ratio_ci95"] for r in rows],
                 color=colours[name], alpha=0.85, error_kw={"lw": 0.7, "capsize": 1.5}, label=label)
        right.bar(x, [r["valid_pct"] for r in rows], width,
                  yerr=[[r["valid_pct"] - r["valid_pct_ci95"][0] for r in rows],
                        [r["valid_pct_ci95"][1] - r["valid_pct"] for r in rows]],
                  color=colours[name], alpha=0.85, error_kw={"lw": 0.7, "capsize": 1.5}, label=label)
    first = next(iter(data.values()))
    ideal = [first["bindings"][key] for key, _ in BINDINGS]
    for i, row in enumerate(ideal):
        left.hlines(row["ideal_ratio"], i - width, i + width, color="black", lw=0.9, ls="--",
                    label="ideal" if i == 0 else None)
        right.hlines(row["ideal_valid_pct"], i - width, i + width, color="black", lw=0.9, ls="--",
                     label="ideal" if i == 0 else None)
    for axis in (left, right):
        axis.set_xticks(range(len(BINDINGS)))
        axis.set_xticklabels([label for _, label in BINDINGS])
        axis.legend(fontsize=6)
    left.axhline(0, color="0.4", lw=0.5)
    left.set_ylabel("approximation ratio")
    left.set_title("All 40,000 samples of a binding")
    right.set_yscale("log")
    right.set_ylabel("constraint-satisfying samples (%)")
    right.set_title("Samples that satisfy the constraint")
    fig.tight_layout()
    fig.savefig(FIGURES / "hardware_bindings.pdf")


def draw_mission(data: dict) -> None:
    plt = mpl()
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.6))
    styles = {"annealed, 64 reads": ("o", "tab:blue", "-"), "null, 64 bitstrings": ("x", "0.35", "--"),
              "null, 1,024 bitstrings": ("x", "black", ":"), "greedy": ("s", "tab:orange", "-.")}
    sizes = list(data["equal_reads"])
    for name, (marker, colour, line) in styles.items():
        cells = [data["equal_reads"][size][name] for size in sizes]
        left.errorbar(range(len(sizes)), [c[0] for c in cells], yerr=[c[1] for c in cells], marker=marker,
                      color=colour, ls=line, ms=3.2, lw=0.9, capsize=1.5, label=name)
    left.set_xticks(range(len(sizes)))
    left.set_xticklabels([s.replace("x", r"$\times$") for s in sizes], fontsize=6)
    left.set_xlabel(r"assets $\times$ tasks")
    left.set_ylabel("gap of the best plan to the optimum (%)")
    left.set_title("Equal numbers of reads (E31)")
    left.set_ylim(top=11.5)
    left.legend(fontsize=5.5, ncol=2, loc="upper center")
    sizes = list(data["equal_time"])
    x = range(len(sizes))
    half = [data["equal_time"][size]["null, half the time"][0] for size in sizes]
    twice = [data["equal_time"][size]["null, twice the time"][0] for size in sizes]
    right.fill_between(x, twice, half, color="0.8", lw=0, label="null, half to twice the time")
    for name, marker, colour, line in (("annealed", "o", "tab:blue", "-"), ("null, equal time", "x", "black", "--")):
        cells = [data["equal_time"][size][name] for size in sizes]
        right.errorbar(x, [c[0] for c in cells], yerr=[c[1] for c in cells], marker=marker, color=colour, ls=line,
                       ms=3.2, lw=0.9, capsize=1.5, label=name)
    # right of the line: sizes past the workspace's limits
    right.axvline(len(SIZES) - 0.5, color="0.5", lw=0.6, ls=":")
    right.set_xticks(list(x))
    right.set_xticklabels([s.replace("x", r"$\times$") for s in sizes], fontsize=5, rotation=30)
    right.set_xlabel(r"assets $\times$ tasks")
    right.set_ylabel("gap of the best plan to the optimum (%)")
    right.set_title("Equal time (E32)")
    right.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIGURES / "mission_sizes.pdf")


def draw_portfolio(data: dict) -> None:
    plt = mpl()
    fig, axes = plt.subplots(1, len(data), figsize=(6.8, 2.5), sharey=True)
    for axis, (size, arms) in zip(axes, data.items()):
        for shift, who, colour, marker, name in ((-0.14, "method", "tab:blue", "o", "method"),
                                                 (0.14, "null", "0.35", "x", "uniform null")):
            cells = [arms[key][who] for key, _ in PORTFOLIO_ARMS]
            axis.errorbar([i + shift for i in range(len(cells))], [c[0] for c in cells], yerr=[c[1] for c in cells],
                          fmt=marker, color=colour, ms=3.5, lw=0.8, capsize=1.5, label=name)
        axis.axhline(0, color="0.4", lw=0.5)
        axis.set_xticks(range(len(PORTFOLIO_ARMS)))
        axis.set_xticklabels([label for _, label in PORTFOLIO_ARMS], fontsize=5, rotation=40, ha="right")
        axis.set_title(f"{size} assets")
    axes[0].set_ylabel("selections that are cheaper (%)\n(0 = an exact optimum)")
    axes[-1].legend(fontsize=6, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "portfolio_methods.pdf")


def draw_step0(data: dict) -> None:
    plt = mpl()
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.6))
    x, colours = data["two_qubit_error_pct"], ("tab:blue", "tab:red")
    for colour, (device, marks) in zip(colours, data["marks"].items()):
        for scenario, line in (("gate and readout errors", "-"), ("with idle dephasing", "--")):
            curve = data["curves"][f"{device}: {scenario}"]
            left.plot(x, curve["kept_share"], color=colour, ls=line, lw=0.9, label=f"{device}, {scenario}")
            right.plot(x, curve["chance"], color=colour, ls=line, lw=0.9)
        # the provider's figures: as error-free shares (open), as average gate fidelities (full), with idle errors (square)
        for (error, kept, chance), marker, face in zip(marks, "oos", ("white", colour, colour)):
            left.plot(error, kept, marker=marker, color=colour, mfc=face, ms=4, ls="")
            right.plot(error, chance, marker=marker, color=colour, mfc=face, ms=4, ls="")
    right.axhline(data["bound"], color="0.3", lw=0.7, ls=":")
    right.text(0.15, data["bound"] - 0.07, f"rule: {data['bound']}", fontsize=6, color="0.3")
    for axis in (left, right):
        axis.set_xlabel("error probability of one two-qubit gate (%)")
        axis.set_ylim(0, 1.03)
    left.set_ylabel("kept share of the ideal excess")
    left.set_title("What the circuit keeps (simulation)")
    left.legend(fontsize=5.5, loc="upper right")
    right.set_ylabel("chance that the test rejects")
    right.set_title("What 2,400 shots decide")
    fig.tight_layout()
    fig.savefig(FIGURES / "planned_step0.pdf")


def draw_staleness(data: dict) -> None:
    plt = mpl()
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.5))
    names, rows = list(data["arms"]), list(data["arms"].values())
    left.bar(range(len(rows)), [r["valid_pct"] for r in rows], 0.6,
             yerr=[[r["valid_pct"] - r["valid_pct_ci95"][0] for r in rows],
                   [r["valid_pct_ci95"][1] - r["valid_pct"] for r in rows]],
             color=["tab:blue", "tab:orange", "tab:red", "0.6"][:len(rows)], alpha=0.85,
             error_kw={"lw": 0.7, "capsize": 2})
    left.axhline(data["ideal_valid_pct"], color="black", lw=0.9, ls="--", label="noiseless circuit")
    left.axhline(data["uniform_valid_pct"], color="0.3", lw=0.9, ls=":", label="uniform strings")
    left.set_xticks(range(len(names)))
    left.set_xticklabels([name.replace(" at ", " at\n") for name in names], fontsize=7)
    left.set_ylabel("constraint-satisfying samples (%)")
    left.set_title("Samples that satisfy the constraint")
    left.legend(fontsize=6, loc="center right")
    placed = [(name, r) for name, r in data["arms"].items() if r["score_of_its_choice"] is not None]
    width = 0.36
    right.bar([i - width / 2 for i in range(len(placed))], [r["score_of_its_choice"] for _, r in placed], width,
              color="0.75", label="under the data that chose it")
    right.bar([i + width / 2 for i in range(len(placed))], [r["score_of_the_job"] for _, r in placed], width,
              color="tab:blue", alpha=0.85, label="under the data of the job")
    right.set_xticks(range(len(placed)))
    right.set_xticklabels([name.replace(" at ", " at\n") for name, _ in placed], fontsize=7)
    right.set_ylabel("score of the placement")
    right.set_ylim(0, 0.54)
    right.set_title("Score of the placement under two sets of error data")
    right.legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "hardware_staleness.pdf")


def draw_orientation(data: dict) -> None:
    plt = mpl()
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.6))
    labels = list(data["orientations"])
    width, groups = 0.8 / len(labels), range(len(data["settings"]))
    for k, (label, colour) in enumerate(zip(labels, ("tab:blue", "tab:green", "0.35", "tab:red"))):
        rows = data["orientations"][label]
        x = [g - 0.4 + width * (k + 0.5) for g in groups]
        left.bar(x, [row[0] for row in rows], width, color=colour, alpha=0.85)
        right.bar(x, [row[1] for row in rows], width, color=colour, alpha=0.85, label=label)
    ticks = [("eq." if bond is None else f"{bond} {ANGSTROM}") + f",\n{circuits}" for bond, circuits in data["settings"]]
    for axis in (left, right):
        axis.set_yscale("log")
        axis.set_ylim(1, 400)
        axis.set_xticks(list(groups))
        axis.set_xticklabels(ticks, fontsize=6.5)
    left.set_ylabel("error of random strings /\nerror of the pipeline")
    left.set_title("Random strings are less accurate")
    right.set_ylabel("error of the pipeline /\nerror of selected CI")
    right.set_title("Selected CI is more accurate")
    right.legend(fontsize=6, title=r"angle $\delta$ (degrees)", title_fontsize=6, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "orbital_orientation.pdf")


def draw_selected_ci(data: dict) -> None:
    plt = mpl()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for axis, (title, block) in zip(axes, data.items()):
        axis.loglog([c[0] for c in block["curve"]], [max(c[1], 1e-4) for c in block["curve"]], "k-", lw=0.9, label="selected CI (PySCF)")
        for column, marker, label in ((1, "o", "SqDRIFT + SQD (platform)"), (2, "x", "random strings"), (3, "^", "FCI-weight oracle")):
            axis.loglog([r[0] for r in block["runs"]], [max(r[column], 1e-4) for r in block["runs"]], marker, ms=3, label=label)
        axis.loglog([block["S+D strings"][0]], [block["S+D strings"][1]], "s", ms=4, label="S+D strings")
        axis.axhline(1.6, color="grey", ls=":", lw=0.8)
        axis.set_title("N$_2$ " + title.replace(" A", f" {ANGSTROM}"))
        axis.set_xlabel("subspace dimension")
    axes[0].set_ylabel("error above FCI (mHa)")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIGURES / "sqd_selected_ci.pdf")


def draw_rydberg(data: dict) -> None:
    plt = mpl()
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(6.8, 2.2))
    x = range(len(data["readouts"]))
    left.plot(x, [r[0] for r in data["readouts"]], "o", ms=3, label="static radius")
    left.plot(x, [r[1] for r in data["readouts"]], "x", ms=3, label="dynamic radius, $\\Delta/\\Omega = 6$")
    left.set_xlabel("random instance (sorted)")
    left.set_ylabel("raw optimal fraction")
    left.legend(fontsize=5.5, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, columnspacing=0.8, handletextpad=0.2)
    for spacing, style in ((15.0, "o-"), (20.0, "s-")):
        rows = [r for r in data["sweep"] if r[0] == spacing]
        middle.plot([r[1] for r in rows], [r[2] for r in rows], style, ms=3, label=f"{spacing:.0f} km")
    middle.set_xlabel("sweep duration (\u00b5s)")
    middle.set_ylabel("raw optimal fraction")
    middle.legend()
    right.plot([r[0] for r in data["layouts"]], [r[1] for r in data["layouts"]], "o-", ms=3, label="accepted by the mapping")
    right.plot([r[0] for r in data["layouts"]], [r[2] for r in data["layouts"]], "x--", ms=4, label="fits after the move to rows")
    right.set_xlabel("spacing / closest pair")
    right.set_ylabel("share of layouts")
    right.legend(fontsize=5.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES / "rydberg_mis.pdf")


def equal_cells(data: dict, values: list) -> list:
    """(d, cell) of the dimensions that every run of every group reached: only these are drawn."""
    return [(d, cell) for d, cell in zip(data["dimensions"], values) if cell[3] == data["groups"]]


def draw_equal_dimension(data: dict) -> None:
    plt = mpl()
    fig, axes = plt.subplots(1, len(data["sets"]), figsize=(6.8, 2.7), sharey=True)
    dims = data["dimensions"]
    for axis, (title, block) in zip(axes, data["sets"].items()):
        for _, label, colour, line, marker in EQUAL_ARMS:
            cells = equal_cells(data, block[label])
            if not cells:
                continue
            mean = [cell[0] for _, cell in cells]
            axis.errorbar([d for d, _ in cells], mean,
                          yerr=[[cell[0] - cell[1] for _, cell in cells], [cell[2] - cell[0] for _, cell in cells]],
                          color=colour, ls=line, marker=marker, ms=3, lw=0.9, capsize=1.5, elinewidth=0.5, label=label)
        axis.plot(dims, block["selected CI"], color="black", ls=(0, (5, 1)), lw=0.9, label="selected CI")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xticks(dims)
        axis.set_xticklabels([str(d) for d in dims], fontsize=5.5, rotation=45)
        axis.minorticks_off()
        axis.set_xlabel("strings of each spin, $d$")
        axis.set_title(title, fontsize=7.5)
    axes[0].set_ylabel("error against FCI (mHa)")
    axes[-1].legend(fontsize=5.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES / "equal_dimension.pdf")


def draw_ion(data: dict) -> None:
    plt = mpl()
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.5))
    pairs, width = range(1, len(data["per_task"]["trained"]) + 1), 0.38
    left.bar([i - width / 2 for i in pairs], data["per_task"]["trained"], width, color="tab:blue", alpha=0.85,
             label="trained")
    left.bar([i + width / 2 for i in pairs], data["per_task"]["null"], width, color="0.55", label=r"null, $\beta = 0$")
    left.axhline(data["ideal_per_task"], color="black", lw=0.9, ls="--", label="noiseless circuit, mean")
    left.axhline(data["uniform_per_task"], color="0.3", lw=0.9, ls=":", label="uniform strings, mean")
    left.set_xticks(list(pairs))
    left.set_ylim(0, max(data["per_task"]["trained"]) + 2.2)  # room for the legend above the bars
    left.set_xlabel("pair of tasks, in the order of sending")
    left.set_ylabel(f"constraint-satisfying samples\nin {data['shots_per_task']} shots")
    left.set_title(f"Round 12: the tasks on {data['device']}")
    left.legend(fontsize=5.5, loc="upper right")
    names, cells = list(data["kept_share"]), list(data["kept_share"].values())
    for i, (cell, colour) in enumerate(zip(cells, ("tab:blue", "tab:red", "tab:green"))):
        right.errorbar(i, cell[0], yerr=[[cell[0] - cell[1]], [cell[2] - cell[0]]], fmt="o", color=colour, ms=4,
                       lw=0.9, capsize=2.5)
    last = len(names) - 1
    # open marks: what the two simulations gave for round 12 before its tasks were sent
    for shift, marker, (label, value) in zip((0.2, 0.32), "s^", data["predicted"].items()):
        right.plot(last + shift, value, marker=marker, color="tab:green", mfc="white", ms=4, ls="",
                   label=f"{label}, before the run")
    right.axhline(1, color="0.4", lw=0.5, ls="--")
    right.set_xticks(range(len(names)))
    right.set_xticklabels(names, fontsize=6)
    right.set_xlim(-0.5, last + 0.6)
    right.set_ylim(0, 1.12)
    right.set_ylabel("kept share of the ideal excess")
    right.set_title("What each device kept (95% intervals)")
    right.legend(fontsize=5.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "hardware_ion.pdf")


def draw_devices(data: dict) -> None:
    plt = mpl()
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.6), gridspec_kw={"width_ratios": [1.3, 1]})
    names, blocks = list(data["devices"]), list(data["devices"].values())
    width, shades = 0.26, {"qaoa": "tab:blue", "null_beta": "0.45", "null_gamma": "0.75"}
    for i, block in enumerate(blocks):
        keys = [key for key, _ in BINDINGS if key in block["ratios"]]
        for j, key in enumerate(keys):
            value, half = block["ratios"][key]
            left.bar(i + (j - (len(keys) - 1) / 2) * width, value, width, yerr=half, color=shades[key],
                     error_kw={"lw": 0.7, "capsize": 1.5}, label=dict(BINDINGS)[key] if i == 0 else None)
    left.axhline(data["ideal_ratio"], color="black", lw=0.9, ls="--", label="noiseless circuit, trained")
    left.axhline(0, color="0.4", lw=0.5)
    left.set_xticks(range(len(names)))
    left.set_xticklabels(names, fontsize=5)
    left.set_ylim(-0.1, 0.9)
    left.set_ylabel("approximation ratio")
    left.set_title("Each binding on each device")
    left.legend(fontsize=5.5, loc="upper right", ncol=2)
    for name, block, colour in zip(names, blocks, ("tab:blue", "tab:red", "tab:green", "tab:purple", "tab:orange")):
        value, low, high = block["kept_share"]
        right.errorbar(block["gates"], value, yerr=[[value - low], [high - value]], fmt="o", color=colour, ms=4, lw=0.9,
                       capsize=2.5, label=name.replace("\n", ", "))
    right.axhline(1, color="0.4", lw=0.5, ls="--")
    right.set_xlim(0, 240)
    right.set_ylim(0, 1.12)
    right.set_xlabel("two-qubit gates of the circuit on the device")
    right.set_ylabel("kept share of the ideal excess")
    right.set_title("What each device kept (95% intervals)")
    right.legend(fontsize=5.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "hardware_devices.pdf")


def drawn_values(data: dict) -> int:
    per_binding = 4  # ratio, its ideal, share of valid samples, its ideal
    bindings_count = sum(per_binding * len(block["bindings"]) for block in data["hardware_bindings"].values())
    mission_count = sum(len(arms) for part in data["mission_sizes"].values() for arms in part.values())
    portfolio_count = sum(len(pair) for arms in data["portfolio_methods"].values() for pair in arms.values())
    step0_count = (sum(len(values) for curve in data["planned_step0"]["curves"].values() for values in curve.values())
                   + sum(2 * len(marks) for marks in data["planned_step0"]["marks"].values()))
    stale = data["hardware_staleness"]["arms"].values()  # a share per arm, two lines, two scores per placement
    staleness_count = len(stale) + 2 + 2 * sum(arm["score_of_its_choice"] is not None for arm in stale)
    orientation_count = sum(2 * len(rows) for rows in data["orbital_orientation"]["orientations"].values())
    equal = data["equal_dimension"]  # per set: the selected-CI curve, and mean, smallest and largest of every drawn cell
    equal_count = sum(len(block["selected CI"]) + sum(3 * len(equal_cells(equal, block[label])) for _, label, *_ in EQUAL_ARMS)
                      for block in equal["sets"].values())
    ion_data = data["hardware_ion"]  # a count per task, two lines, a share with its interval per round, two predictions
    ion_count = (sum(len(counts) for counts in ion_data["per_task"].values()) + 2 + 3 * len(ion_data["kept_share"])
                 + len(ion_data["predicted"]))
    side = data["hardware_devices"]  # the ideal ratio; per device a ratio and half-width per binding, a share with interval, gates
    devices_count = 1 + sum(2 * len(block["ratios"]) + 3 + 1 for block in side["devices"].values())
    chosen = data["sqd_selected_ci"].values()  # the curve, one point for the S+D strings, three errors per run
    chosen_count = sum(len(block["curve"]) + 1 + 3 * len(block["runs"]) for block in chosen)
    sites = data["rydberg_mis"]
    sites_count = 2 * len(sites["readouts"]) + len(sites["sweep"]) + 2 * len(sites["layouts"])
    return (bindings_count + mission_count + portfolio_count + step0_count + staleness_count + orientation_count
            + equal_count + ion_count + devices_count + chosen_count + sites_count)


def main(argv: list[str]) -> int:
    data = numbers()
    if "--check" in argv:
        stored = json.loads(NUMBERS.read_text()) if NUMBERS.exists() else None
        missing = [name for name in FIGURE_FILES if not (FIGURES / name).exists()]
        if stored != data or missing:
            print("the figures were not drawn from the stored results as they are now: run experiment_figures.py")
            return 1
        count = drawn_values(data)
        print(f"{len(FIGURE_FILES)} figures: {count} of {count} drawn values agree with the stored results")
        return 0
    draw_bindings(data["hardware_bindings"])
    draw_mission(data["mission_sizes"])
    draw_portfolio(data["portfolio_methods"])
    draw_step0(data["planned_step0"])
    draw_staleness(data["hardware_staleness"])
    draw_orientation(data["orbital_orientation"])
    draw_equal_dimension(data["equal_dimension"])
    draw_ion(data["hardware_ion"])
    draw_devices(data["hardware_devices"])
    draw_selected_ci(data["sqd_selected_ci"])
    draw_rydberg(data["rydberg_mis"])
    NUMBERS.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    print(f"wrote {', '.join(FIGURE_FILES)} and {NUMBERS.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
