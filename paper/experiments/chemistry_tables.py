"""Table bodies of the paper's chemistry sections that come from stored results: the orientation of the nitrogen
orbitals (E35), hardware round 11 (E36) and rounds 7 and 11 at equal subspace dimension (E38).

The rows are printed for pasting into main.tex, followed by the figures the text quotes. With
``--check`` the script verifies instead that every generated row is in main.tex character for
character, so a number retyped wrongly, or a result file that changed after the paper was
written, is caught.

Sources: results/e35_orbital_orientation.json (which holds the summary of E12 as its fourth
orientation), results/e43_checks_with_a_run.json (random and oracle strings with exactly the size of the
sampled space), the one device result results/e36_hardware_lucj_active_space_ibm_*.json,
results/e38_equal_dimension.json and the two results of e38_stored_runs.py.
Offline; runs nothing.
"""

from __future__ import annotations

import gzip
import json
import sys

import numpy as np
from common import RESULTS, mean_ci

MAIN_TEX = RESULTS.parent.parent / "main.tex"
ROUND_11_ARMS = [("lucj:H", "LUCJ: device samples"), ("lucj:HS", "LUCJ: device marginals"),
                 ("lucj:N", "LUCJ: exact samples"), ("lucj:NS", "LUCJ: exact marginals"),
                 ("sqdrift:H", "SqDRIFT: device samples"), ("sqdrift:HS", "SqDRIFT: device marginals"),
                 ("sqdrift:N", "SqDRIFT: noiseless samples"), ("sqdrift:NS", "SqDRIFT: noiseless marginals"),
                 ("U", "Uniform bits")]
ROUND_11_TESTS = [("primary", "Primary", "LUCJ: device samples below their marginals"),
                  ("sqdrift_h_below_hs", "(1)", "SqDRIFT: device samples below their marginals"),
                  ("lucj_h_below_n", "(2)", "LUCJ: device samples below exact samples"),
                  ("lucj_h_against_u", "(3)", "LUCJ: device samples against uniform bits"),
                  ("lucj_h_below_hs_at_equal_dimension", "(4)", "As the primary test, at equal dimension"),
                  ("lucj_h_against_u_at_equal_dimension", "(5)", "As (3), at equal dimension")]
#: E38: (round, inputs of the round with their names in the table); the names of round 11 are those of its own table.
EQUAL_DIMENSION_ARMS = [("round 11", ROUND_11_ARMS),
                        ("round 7", [("sqdrift:H", "SqDRIFT: device samples"), ("sqdrift:HS", "SqDRIFT: device marginals"),
                                     ("sqdrift:N", "SqDRIFT: noiseless samples"),
                                     ("sqdrift:NS", "SqDRIFT: noiseless marginals"), ("U", "Uniform bits")])]
EQUAL_DIMENSION_NAMES = {"H": "device", "HS": "marginals", "U": "uniform bits", "N": "simulator", "NS": "marginals"}
EQUAL_DIMENSION_ROLES = {"primary": "Primary", "secondary": "Secondary", "control": "Control"}


def pm(c: dict) -> str:
    """Mean and half-width of the 95% interval, with the decimals the size of the mean calls for."""
    digits = 0 if c["mean"] >= 100 else 1 if c["mean"] >= 10 else 2
    return f"${c['mean']:.{digits}f} \\pm {c['ci95']:.{digits}f}$"


def span(low: float, high: float) -> str:
    """A range of ratios, rounded as the paper rounds those of E12 (14-80, 6-41)."""
    return f"{low:.0f}-{high:.0f}"


def setting_label(bond, cpt) -> str:
    return f"N$_2$ {'eq.' if bond is None else '1.8' + chr(92) + ',' + chr(92) + 'AA'}, {cpt}"


def blocks(e35: dict) -> list:
    """(label, summary, read-outs) per orientation, the stored E12 result in its place by angle."""
    solver = e35["solver_orbitals"]
    stored = (f"${solver['eq']['delta']:.1f}^\\circ$, ${solver['1.8']['delta']:.1f}^\\circ$ (solver)",
              e35["stored_e12"]["summary"], e35["stored_e12"]["readouts"], solver["eq"]["delta"])
    own = [(f"${o['delta_degrees']:g}^\\circ$", o["summary"], o["readouts"], o["delta_degrees"]) for o in e35["orientations"]]
    return [b[:3] for b in sorted(own + [stored], key=lambda b: b[3])]


def error_rows(e35: dict) -> list:
    """Per setting: the error of the pipeline at each orientation."""
    parts = blocks(e35)
    rows = []
    for index, (bond, cpt) in enumerate(e35["settings"]):
        cells = " & ".join(pm(summary[index]["platform_err"]) for _, summary, _ in parts)
        rows.append(f"{setting_label(bond, cpt)} & {cells} \\\\")
    return rows


def coverage_rows(e35: dict) -> list:
    """Per setting: the coverage of the pipeline at each orientation, in percent."""
    parts = blocks(e35)
    rows = []
    for index, (bond, cpt) in enumerate(e35["settings"]):
        cells = " & ".join(f"{100 * summary[index]['coverage']['mean']:.1f}" for _, summary, _ in parts)
        rows.append(f"{setting_label(bond, cpt)} & {cells} \\\\")
    return rows


def equal_size() -> dict:
    """Per orientation, by the label of the tables: the controls of E43 with exactly the size of the sampled space."""
    stored = json.loads((RESULTS / "e43_checks_with_a_run.json").read_text())["dimensions"]
    return {("(solver)" if name.startswith("E12") else f"${name.split(', ')[1].split()[0]}^\\circ$"): (block, stored["rows"][name])
            for name, block in stored["summary"].items()}


def random_range(label: str) -> tuple:
    block = next(value[0] for key, value in equal_size().items() if label.endswith(key))
    ratios = [r["random_over_sampled"] for r in block["by_setting"].values()]
    return min(ratios), max(ratios)


def control_rows(e12: dict) -> list:
    """Per setting of E12: coverage, the pipeline, random strings, selected CI, the oracle, all strings, pipeline over selected CI."""
    rows, controls = [], equal_size()["(solver)"][1]

    def small(value: float) -> str:
        return f"{value:.2f}" if value >= 0.05 else f"{value:.3f}"

    for s in e12["summary"]:
        own = [r for r in controls if (r["bond"], r["cpt"]) == (s["bond"], s["cpt"])]
        random_, oracle = mean_ci([r["random_err"] for r in own]), float(np.mean([r["oracle_err"] for r in own]))
        sci, ratio = s["sci_err"], s["platform_over_sci"]
        digits = 3 if sci["mean"] < 0.085 else 2
        rows.append(
            f"{setting_label(s['bond'], s['cpt'])} & {100 * s['coverage']['mean']:.1f}\\% & {pm(s['platform_err'])} & "
            f"${random_['mean']:.0f} \\pm {random_['ci95']:.0f}$ & ${sci['mean']:.{digits}f} \\pm {sci['ci95']:.{digits}f}$ & {small(oracle)} & "
            f"{pm(s['sq_full_err']) if s['sq_full_err']['mean'] < 5 else '$' + format(s['sq_full_err']['mean'], '.1f') + ' ' + chr(92) + 'pm ' + format(s['sq_full_err']['ci95'], '.1f') + '$'} "
            f"({100 * s['sq_full_coverage']['mean']:.0f}\\%) & ${ratio['mean']:.{1 if ratio['mean'] < 10 else 0}f} \\pm {ratio['ci95']:.{1 if ratio['mean'] < 10 else 0}f}$ \\\\")
    return rows


def readout_rows(e35: dict) -> list:
    """Per orientation: the four read-outs fixed in the plan of E35, the random strings with exactly the size of the sampled space."""
    rows = []
    for label, _, read in blocks(e35):
        within = ", ".join(str(n) for n in read["within_chemical_accuracy_runs"])
        rows.append(
            f"{label} & {within} & {span(*random_range(label))} & "
            f"{read['pipeline_worse_than_sci_runs']} of {read['sci_resolved_runs']} & "
            f"{span(*read['pipeline_over_sci_mean_range'])} & {read['all_strings_better_runs']} of {read['runs']} \\\\")
    return rows


def quoted(e35: dict) -> list:
    """The figures the running text quotes, for transcription; not part of the check."""
    lines = [f"solver orbitals: {json.dumps(e35['solver_orbitals'])}",
             f"reproducibility: {e35['reproducibility']}", f"wall seconds: {e35['wall_s']}; commit {e35['provenance']}"]
    for label, summary, read in blocks(e35):
        lines.append(f"{label}: random/pipeline {read['random_over_pipeline_range']}, pipeline/SCI "
                     f"{read['pipeline_over_sci_mean_range']}, worse than SCI {read['pipeline_worse_than_sci_runs']} of "
                     f"{read['sci_resolved_runs']}, all strings better {read['all_strings_better_runs']} of {read['runs']}")
        for s, r in zip(summary, read["per_setting"]):
            sci = s["sci_err"]["mean"] if s["sci_err"] else None
            lines.append(
                f"   {s['bond']} {s['cpt']}: coverage {100 * s['coverage']['mean']:.1f}%, pipeline {s['platform_err']['mean']:.3f} "
                f"+- {s['platform_err']['ci95']:.3f}, random {s['random_err']['mean']:.1f}, SCI {sci}, oracle "
                f"{s['oracle_err']['mean']:.4f}, all strings {s['sq_full_err']['mean']:.3f} at "
                f"{100 * s['sq_full_coverage']['mean']:.0f}%, within {r['within_chemical_accuracy_runs']}, "
                f"random/pipeline {r['random_over_pipeline']:.1f}, pipeline/SCI {r['pipeline_over_sci_mean']}")
    own = {o["delta_degrees"]: o for o in e35["orientations"]}
    for key, point in own[0.0]["sd_strings"].items():
        lines.append(f"S+D strings at 0 degrees, {key}: {point['err']:.3f} mHa at coverage {100 * point['coverage']:.0f}%")
    return lines


def percent(share: float) -> str:
    """A share in percent, with the digits the tables of the hardware rounds give shares of this size."""
    value = 100.0 * share
    if value == 0.0:
        return "0"
    if value > 99.95:
        return "100\\%"
    return f"{value:.{1 if value >= 10 else 2 if value >= 0.1 else 3}f}\\%"


def round_11_rows(e36: dict) -> list:
    """Per input: error with its range, subspace, selected CI at that dimension, error over selected CI, valid, Hartree-Fock."""
    rows = []
    for label, name in ROUND_11_ARMS:
        arm = e36["descriptive"]["arms"][label]
        error, reference, over = arm["error_mha"], arm["selected_ci_error_mha_at_mean_dimension"], arm["error_over_selected_ci"]
        at_dimension = "-" if reference is None else f"{reference:.{2 if reference < 10 else 1}f}"
        ratio = "-" if not over["cells_inside_the_curve"] else f"{over['mean']:.{1 if over['mean'] < 10 else 0}f}"
        rows.append(f"{name} & ${error['mean']:.1f}$ (${error['min']:.1f}$-${error['max']:.1f}$) & "
                    f"{percent(arm['dimension_share_mean'])} & {at_dimension} & {ratio} & {percent(arm['valid_fraction_mean'])} & "
                    f"{percent(arm['hf_fraction_mean'])} \\\\")
    return rows


def round_11_test_rows(e36: dict) -> list:
    """Per test of the plan: groups in which the first input is smaller and larger, median difference, p, decision."""
    rows = []
    for key, name, what in ROUND_11_TESTS:
        test = e36["primary"] if key == "primary" else e36["secondary"][key]
        if test["p"] is None:
            rows.append(f"{name} & {what} & - & - & - & no test \\\\")
            continue
        decision = (("confirmed" if test["rejects"] else "not confirmed") if key == "primary" else
                    ("rejects" if test["rejects"] else "does not reject"))
        rows.append(f"{name} & {what} & {test['first_smaller']} / {test['first_larger']} & ${test['median_difference']:+.2f}$ & "
                    f"${test['p']:.2g}$ & {decision} \\\\")
    return rows


def quoted_round_11(e36: dict) -> list:
    """The figures the text on round 11 quotes, for transcription; not part of the check."""
    d = e36["descriptive"]
    lines = [f"device {e36['execution']}; QPU seconds {e36.get('qpu_seconds')}; problem {json.dumps(e36['problem'])[:400]}",
             f"LUCJ circuit {json.dumps({k: v for k, v in e36['lucj_circuit'].items() if k != 'marginals'})}",
             f"LUCJ: Hartree-Fock share kept {d['lucj_hf_share_kept']:.4f} of the exact weight {d['lucj_hf_weight_exact']:.6f}"]
    for family, m in d["marginals"].items():
        lines.append(f"marginals {family}: mean |H - N| {m['mean_abs_h_minus_n']:.4f}, mean |H - 1/2| {m['mean_abs_h_minus_half']:.4f}")
    for family, test in e36["simulator_controls"].items():
        lines.append(f"control {family}: N below NS in {test['first_smaller']} of {test['groups']}, p {test['p']}")
    for key in ["primary"] + list(e36["secondary"]):
        test = e36["primary"] if key == "primary" else e36["secondary"][key]
        lines.append(f"{key}: p {test['p']}, smaller {test.get('first_smaller')}, larger {test.get('first_larger')}, median "
                     f"{test.get('median_difference')}, range {test.get('range')}, {test.get('method')}")
    for label, arm in d["arms"].items():
        lines.append(f"{label}: error {arm['error_mha']}, dimension {arm['dimension']}, distinct valid {arm['distinct_valid_mean']:.1f}, "
                     f"valid {arm['valid_fraction_mean']:.5f}, HF {arm['hf_fraction_mean']:.5f}, over SCI {arm['error_over_selected_ci']}")
    for job in e36.get("jobs", []):
        lines.append(f"job {job['job_id']} {job['kind']}: usage {job['usage_s']}, two-qubit gates {job['two_qubit_gates_min_median_max']}, "
                     f"depth {job['depth_min_median_max']}, readout {job['readout']['mean_assignment_error']:.4f} on "
                     f"{len(job['readout']['physical_qubits'])} qubits, times {job.get('timestamps')}")
        if job["kind"] == "lucj":
            lines.append(f"   circuit {json.dumps({k: v for k, v in job['circuit'].items() if k != 'physical_qubits'})[:400]}; "
                         f"device choice {job.get('device_choice')}")
    manifest = RESULTS / "e36_submission.json"
    if manifest.exists():
        circuits = [c for entry in json.loads(manifest.read_text())["jobs"] if entry["kind"] != "lucj" for c in entry["circuits"]]
        for key in ("two_qubit_gates", "depth", "p_no_two_qubit_error"):
            values = sorted(c[key] for c in circuits)
            lines.append(f"SqDRIFT circuits on the device ({len(values)}), {key}: min {values[0]}, median "
                         f"{(values[len(values) // 2 - 1] + values[len(values) // 2]) / 2}, max {values[-1]}")
    return lines


def round_11() -> dict | None:
    """The device result of E36, or None while the round has none."""
    found = sorted(RESULTS.glob("e36_hardware_lucj_active_space_ibm_*.json"))
    if len(found) > 1:
        raise SystemExit(f"more than one device result of E36: {[p.name for p in found]}")
    return json.loads(found[0].read_text()) if found else None


def mha(value: float) -> str:
    """An error in mHa with the digits its size calls for."""
    return f"{value:.{0 if value >= 100 else 1 if value >= 10 else 2}f}"


def equal_dimension_rows(e38: dict) -> list:
    """Per round and input: the mean error at each dimension that every run reached, and without a limit."""
    groups, rows = len(e38["groups"]), []
    for name, arms in EQUAL_DIMENSION_ARMS:
        for label, text in arms:
            entry = e38["inputs"][f"{name}, {label}"]
            cells = [mha(entry["by_dimension"][str(d)]["error_mha"]["mean"])
                     if entry["by_dimension"][str(d)]["groups_at_the_dimension"] == groups else "-" for d in e38["dimensions"]]
            free = entry["no_limit"]
            rows.append(f"{text} & {' & '.join(cells)} & {mha(free['error_mha']['mean'])} & "
                        f"{free['dimension']['mean'] ** 0.5:.0f} \\\\")
        cells = [mha(e38["selected_ci_error_mha"][name][str(d)]) for d in e38["dimensions"]]
        rows.append(f"Selected CI & {' & '.join(cells)} & & \\\\")
    return rows


def equal_dimension_test_rows(e38: dict) -> list:
    """Per comparison of the plan: sample set, pair, dimension tested, the two errors, groups smaller and larger, p, ratio, decision."""
    rows = []
    for role, comparisons in e38["comparisons"].items():
        for c in comparisons:
            what = (f"{c['sample_set'].replace('round ', '')} & {EQUAL_DIMENSION_NAMES[c['first']]} / "
                    f"{EQUAL_DIMENSION_NAMES[c['second']]}")
            if c["tested_d"] is None:
                rows.append(f"{EQUAL_DIMENSION_ROLES[role]} & {what} & - & - & - & - & - & no test \\\\")
                continue
            decision = "descriptive" if "rejects" not in c else ("rejects" if c["rejects"] else "does not reject")
            low, high = c["ratio_ci95"]
            rows.append(f"{EQUAL_DIMENSION_ROLES[role]} & {what} & {c['tested_d']} & "
                        f"{mha(c['first_error_mha']['mean'])} / {mha(c['second_error_mha']['mean'])} & "
                        f"{c['first_smaller']} / {c['first_larger']} & ${c['p']:.2g}$ & "
                        f"{c['ratio_of_geometric_means']:.2f} ({low:.2f}-{high:.2f}) & {decision} \\\\")
    return rows


def one_iteration_lines(e38: dict) -> list:
    """Read-out (b) of E38 from its archive: per comparison, the largest dimension both inputs reach with one iteration."""
    with gzip.open(RESULTS / "raw" / e38["runs_archive"], "rt") as fh:
        cell = {(r["round"], r["input"], r["d"], r["group"]): r for r in json.load(fh)["rows"] if r["iterations"] == 1}
    groups, lines = e38["groups"], []
    for role, comparisons in e38["comparisons"].items():
        for c in comparisons:
            name, family = c["sample_set"].split(", ")
            keys = [arm if arm == "U" else f"{family.lower()}:{arm}" for arm in (c["first"], c["second"])]
            reached = [d for d in e38["dimensions"]
                       if all(cell[(name, key, d, k)]["dimension"] == d * d for key in keys for k in groups)]
            head = f"one iteration, {role}: {c['sample_set']}, {c['first']} against {c['second']}"
            if not reached:
                lines.append(f"{head}: no dimension is reached by both")
                continue
            first, second = ([cell[(name, key, max(reached), k)]["error_mha"] for k in groups] for key in keys)
            lines.append(f"{head}: reached by both {reached}; at d {max(reached)}: {sum(first) / len(first):.1f} against "
                         f"{sum(second) / len(second):.1f} mHa, smaller {sum(x < y for x, y in zip(first, second))}, larger "
                         f"{sum(x > y for x, y in zip(first, second))}")
    return lines


def quoted_equal_dimension(e38: dict) -> list:
    """The figures the text on E38 quotes, for transcription; not part of the check."""
    lines = [f"runs {e38['runs']}; seeds {e38['seeds']}; commit {e38['provenance']}; software {json.dumps(e38['software'])}",
             f"product {json.dumps(e38['product'])}", f"problem of round 7: {json.dumps(e38['problems']['round 7'])}",
             f"checks {json.dumps(e38['checks'])}"] + one_iteration_lines(e38)
    for role, comparisons in e38["comparisons"].items():
        for c in comparisons:
            head = f"{role}: {c['sample_set']}, {c['first']} against {c['second']}: reached by both {c['dimensions_reached_by_both']}"
            if c["tested_d"] is None:
                lines.append(head + "; no test")
                continue
            one = c["one_iteration"]
            lines.append(f"{head}; tested d {c['tested_d']}: {c['first_error_mha']} against {c['second_error_mha']}, smaller "
                         f"{c['first_smaller']}, larger {c['first_larger']}, zero {c['zero']}, median difference "
                         f"{c['median_difference_mha']:.3f}, p {c['p']}, level {c.get('level')}, ratio "
                         f"{c['ratio_of_geometric_means']:.4f} {c['ratio_ci95']}, selected CI {c['selected_ci_error_mha']:.3f}; "
                         f"one iteration: {None if one is None else (one['first_smaller'], one['first_larger'], one['p'])}")
            lines.append("   by dimension (d: smaller/larger, ratio): " + "; ".join(
                f"{x['d']}: {x['first_smaller']}/{x['first_larger']}, {x.get('ratio_of_geometric_means', float('nan')):.2f}"
                for x in c["descriptive_by_dimension"]))
    for key, entry in e38["inputs"].items():
        curve = e38["selected_ci_error_mha"][key.split(",")[0]]
        over = {d: cell["error_mha"]["mean"] / curve[d] for d, cell in entry["by_dimension"].items()
                if cell["groups_at_the_dimension"] == len(e38["groups"])}
        lines.append(f"{key}: no limit {entry['no_limit']['error_mha']['mean']:.2f} mHa at dimension "
                     f"{entry['no_limit']['dimension']['mean']:.0f}; groups at the dimension "
                     + ", ".join(f"{d}: {cell['groups_at_the_dimension']}" for d, cell in entry["by_dimension"].items())
                     + "; one iteration "
                     + ", ".join(f"{d}: {cell['one_iteration']['groups_at_the_dimension']}" for d, cell in entry["by_dimension"].items())
                     + "; error over selected CI at the dimension " + ", ".join(f"{d}: {v:.1f}" for d, v in over.items()))
    return lines


def equal_dimension() -> dict | None:
    """The result of E38, or None while it does not exist."""
    path = RESULTS / "e38_equal_dimension.json"
    return json.loads(path.read_text()) if path.exists() else None


def stored_runs() -> tuple:
    """(with the refreshed libraries, with those from before the refresh): the results of e38_stored_runs.py, or None."""
    refreshed = sorted(RESULTS.glob("e38_stored_runs_pyscf-*.json"))
    before = RESULTS / "e38_stored_runs_libraries_before_the_refresh.json"
    if len(refreshed) > 1:
        raise SystemExit(f"more than one result of e38_stored_runs.py with other libraries: {[p.name for p in refreshed]}")
    return (json.loads(refreshed[0].read_text()) if refreshed else None,
            json.loads(before.read_text()) if before.exists() else None)


def thousands(value: int) -> str:
    return f"{value:,}".replace(",", "\\,")


def stored_run_rows(refreshed: dict) -> list:
    """Per run that does not return its stored energy: round, input, group, stored and new error and dimension, difference."""
    names = {name: dict(arms) for name, arms in EQUAL_DIMENSION_ARMS}
    rows = []
    for name, block in refreshed["rounds"].items():
        for run in block["runs_that_differ"]:
            rows.append(f"{name.split()[-1]} & {names[name][run['input']]} & {run['group']} & {mha(run['stored_error_mha'])} & "
                        f"{thousands(run['stored_dimension'])} & {mha(run['error_mha'])} & {thousands(run['dimension'])} & "
                        f"{mha(run['difference_mha'])} \\\\")
    return rows


def quoted_stored_runs(refreshed: dict | None, before: dict | None) -> list:
    """The figures the text quotes from the two runs of e38_stored_runs.py, for transcription; not part of the check."""
    lines = []
    for label, result in (("refreshed libraries", refreshed), ("libraries from before the refresh", before)):
        if result is None:
            lines.append(f"{label}: no result")
            continue
        lines.append(f"{label}: {json.dumps(result['software'])}; commit {result['provenance']}")
        for name, block in result["rounds"].items():
            lines.append(f"   {name}: {block['runs_that_agree']} of {block['runs']} agree to {block['tolerance_ha']:g} Ha, largest "
                         f"difference of those {block['largest_difference_of_those_ha']:.3g} Ha; differ: "
                         + "; ".join(f"{r['input']} group {r['group']} {r['difference_mha']:.3f} mHa" for r in block["runs_that_differ"]))
            for title, test in block.get("tests", {}).items():
                for where, t in test.items():
                    lines.append(f"   {title}, {where}: means {t['mean_errors_mha'][0]:.2f} / {t['mean_errors_mha'][1]:.2f} mHa, "
                                 f"smaller {t['first_smaller']} of {t['groups']}, median {t['median_difference']:+.2f}, p {t['p']:.4g}")
    return lines


def main() -> None:
    e35 = json.loads((RESULTS / "e35_orbital_orientation.json").read_text())
    e36 = round_11()
    e12 = json.loads((RESULTS / "e12_sqd_selected_ci.json").read_text())
    tables = {"subspaces chosen five ways": control_rows(e12), "error by orientation": error_rows(e35),
              "coverage by orientation": coverage_rows(e35), "read-outs by orientation": readout_rows(e35)}
    if e36:
        tables.update({"round 11: inputs": round_11_rows(e36), "round 11: tests": round_11_test_rows(e36)})
    e38 = equal_dimension()
    if e38:
        tables.update({"equal dimension: errors": equal_dimension_rows(e38), "equal dimension: tests": equal_dimension_test_rows(e38)})
    refreshed, before = stored_runs()
    if refreshed:
        tables["stored runs that differ with the refreshed libraries"] = stored_run_rows(refreshed)
    if "--check" in sys.argv:
        text = MAIN_TEX.read_text()
        missing = [(name, row) for name, rows in tables.items() for row in rows if row not in text]
        for name, row in missing:
            print(f"NOT IN main.tex [{name}]: {row}")
        total = sum(len(rows) for rows in tables.values())
        print(f"{total - len(missing)} of {total} generated rows are in main.tex")
        raise SystemExit(1 if missing else 0)
    for name, rows in tables.items():
        print(f"% --- {name}")
        print("\n".join(rows))
    print("% --- quoted in the text")
    print("\n".join("% " + line for line in quoted(e35)))
    if e36:
        print("% --- quoted in the text on round 11")
        print("\n".join("% " + line for line in quoted_round_11(e36)))
    if e38:
        print("% --- quoted in the text on E38")
        print("\n".join("% " + line for line in quoted_equal_dimension(e38)))
    if refreshed or before:
        print("% --- quoted in the text on the stored runs of rounds 7 and 11")
        print("\n".join("% " + line for line in quoted_stored_runs(refreshed, before)))


if __name__ == "__main__":
    main()
