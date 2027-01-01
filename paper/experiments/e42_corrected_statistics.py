"""E42 - Statistics corrected after the review of 31 December 2026. Stored results only, no run.

A review of the whole study asked for figures the stored results had not given in this form. Each part
below reads result files and changes none of them. Every part was written after the data had been seen:
where a part looks at a planned test again, the planned test stays the result and the part is marked
as a sensitivity.

  budgets      E2: more annealing, compared with the same seed at the default budget. The paper had
               compared each budget with the heuristic, which answers another question.
  blocks       E31 A and E32: the six sizes of one scenario seed share their first assets and tasks.
               The planned test takes all pairs as independent. Here each seed gives one value: the mean
               over its sizes, and the two larger sizes against the four smaller ones.
  stages       How good is the best valid answer before any repair? E2, E3, E11, E31 A.
  display      E24: weights equal within the planned tolerance, as printed, and exactly.
  differences  The interval of each difference where a test did not reject: E10, E11, E14 C, E27, E28,
               E33. A p-value above the threshold is no proof that two methods are equal.
  bell         E41: chance that both pairs pass, with the settings balanced and the control in the
               price; the error of S averaged over two pairs that share their shots; whether a pair was
               flagged. And how often a boundary case with a dependence between the sides passes.
  counts       E13: the valid shots of the third nitrogen job as an integer.
  producers    Results whose recorded commit does not hold the script that wrote them.

Usage: e42_corrected_statistics.py [--check]
  --check   computes everything again and compares it with the stored file; writes nothing
"""

from __future__ import annotations

import glob
import gzip
import json
import math
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np
from common import RESULTS, ROOT, mean_ci, save
from scipy.optimize import brentq
from scipy.stats import binom, binomtest, mannwhitneyu, rankdata, ttest_ind

NAME = "e42_corrected_statistics"
ZERO = 1e-9
LARGE = 12                                      # assets: the two larger of the six sizes of E31 and E32, as in the plan of E32


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def newest(pattern: str) -> dict:
    (path,) = glob.glob(str(RESULTS / pattern))
    return json.loads(Path(path).read_text())


def signed_rank_p(differences, alternative: str = "two-sided") -> float:
    """Exact signed-rank test over all sign patterns; zeros are dropped, ties share their rank."""
    kept = np.asarray([d for d in differences if abs(d) > ZERO])
    if not len(kept):
        return 1.0
    ranks = rankdata(np.abs(kept))
    patterns = np.array(list(product((0, 1), repeat=len(kept)))) @ ranks
    seen = ranks[kept > 0].sum()
    low, high = float(np.mean(patterns <= seen + ZERO)), float(np.mean(patterns >= seen - ZERO))
    return {"less": low, "greater": high, "two-sided": min(1.0, 2.0 * min(low, high))}[alternative]


def interval(differences) -> dict:
    ci = mean_ci(differences)
    return {**ci, "low": ci["mean"] - ci["ci95"], "high": ci["mean"] + ci["ci95"]}


# --------------------------------------------------------------------------- parts


def budgets() -> dict:
    e2 = load("e2_facility")
    row = next(r for r in e2["rows"] if r["scenario"] == e2["budget_scenario"])
    out = {}
    for name, arm in e2["budget"].items():
        base = row["samplers"][name.split("|")[0]]["refined_gap_pct_runs"]
        change = np.asarray(arm["refined_gap_pct_runs"]) - np.asarray(base)
        out[name] = {"budget_minus_default_pct": interval(change), "signed_rank_p": signed_rank_p(change),
                     "lower": int((change < -ZERO).sum()), "higher": int((change > ZERO).sum())}
    return {"unit": "one sampler seed; ten per budget, the same as at the default", "scenario": e2["budget_scenario"], "arms": out}


def _by_seed(rows, value) -> dict:
    sizes, seeds = sorted({(r["assets"], r["tasks"]) for r in rows}), sorted({r["seed"] for r in rows})
    cell = {((r["assets"], r["tasks"]), r["seed"]): value(r) for r in rows}
    table = np.array([[cell[size, seed] for seed in seeds] for size in sizes])
    means = table.mean(axis=0)
    large = np.array([a >= LARGE for a, _ in sizes])
    contrast = table[large].mean(axis=0) - table[~large].mean(axis=0)
    return {"mean_by_size": {f"{a}x{t}": float(v) for (a, t), v in zip(sizes, table.mean(axis=1))},
            "seeds": len(seeds), "seeds_where_the_annealer_is_closer": int((means < -ZERO).sum()),
            "annealer_minus_null": interval(means), "one_sided_signed_rank_p": signed_rank_p(means, "less"),
            "larger_minus_smaller_sizes": {**interval(contrast), "seeds_below_zero": int((contrast < -ZERO).sum()), "two_sided_signed_rank_p": signed_rank_p(contrast)}}


def blocks() -> dict:
    e31, e32 = load("e31_mission_allocation"), load("e32_mission_equal_time")
    equal_reads = [r for r in e31["part_a"]["rows"] if r["kind"] == "custom"]
    equal_time = [r for r in e32["rows"] if r["kind"] == "workspace"]
    return {"status": "sensitivity, chosen after the data were seen; the planned tests stay the result",
            "unit": "one scenario seed: the mean over its six sizes",
            "equal_reads_E31A": {**_by_seed(equal_reads, lambda r: float(np.mean([x["S"]["best_filled"] - x["U"]["best_filled"] for x in r["runs"]]))),
                                 "planned_p": e31["part_a"]["tests"]["PRIMARY"]["p"]},
            "equal_time_E32": {**_by_seed(equal_time, lambda r: float(np.mean([x["S"] - x["U_eq"] for x in r["runs"]]))),
                               "planned_p": e32["tests"]["PRIMARY"]["p"]}}


def stages() -> dict:
    """Share of batches with a valid answer before repair, and whether repair and fill improve on it."""
    out = {}
    for scenario in load("e2_facility")["rows"]:
        for sampler, s in scenario["samplers"].items():
            out[f"site opening (E2) {scenario['scenario']} {sampler}"] = {"batches": len(s["raw_gap_pct_runs"]), "with_a_valid_raw_answer": s["raw_feasible_runs"]}
    e3 = load("e3_rydberg")["ablation"]
    for arm, name in (("cutoff", "static radius"), ("omega", "dynamic radius")):
        out[f"site selection (E3) {name}"] = {"batches": len(e3), "with_an_optimal_raw_answer": sum(r[arm]["raw_optimal_fraction"] > 0 for r in e3)}
    e11 = load("e11_rydberg_tuned_control")
    for arm, ratio, name in (("cutoff", None, "static radius"), ("omega", e11["best_ratio_on_tune"], "tuned control")):
        cells = [c for c in e11["cells"] if c[0].startswith("test") and c[1] == arm and c[2] == ratio]
        out[f"site selection (E11) {name}"] = {"batches": len(cells), "with_an_optimal_raw_answer": sum(c[3] > 0 for c in cells)}
    runs = [x for r in load("e31_mission_allocation")["part_a"]["rows"] if r["kind"] == "custom" for x in r["runs"]]
    for arm, name in (("S", "annealer"), ("U", "random bitstrings")):
        rows = [x[arm] for x in runs]
        valid = [r for r in rows if r["best_raw_feasible"] is not None]
        out[f"mission (E31 A) {name}"] = {
            "batches": len(rows), "with_a_valid_raw_answer": len(valid),
            "raw_as_good_as_the_final_answer": sum(abs(r["best_raw_feasible"] - r["best_filled"]) < 1e-6 for r in valid),
            "mean_gap_pct": {"best valid raw": float(np.mean([r["best_raw_feasible"] for r in valid])),
                             "same batches, final": float(np.mean([r["best_filled"] for r in valid])),
                             "repaired": float(np.mean([r["best_repaired"] for r in rows])), "repaired and filled": float(np.mean([r["best_filled"] for r in rows]))}}
    return out


def display() -> dict:
    e24 = load("e24_displayed_allocation")
    tolerance, tie = e24["same_weight_tolerance"], e24["tie_tolerance"]
    count = {"runs": 0, "within_the_tolerance": 0, "identical_as_printed": 0, "identical": 0, "objective_better": 0, "objective_worse": 0}
    for instance in e24["instances"]:
        alone = instance["all"]
        for run in (r for r in instance["runs"] if r["arm"] == "method"):
            pairs = list(zip(run["weights"], alone["weights"]))
            count["runs"] += 1
            count["within_the_tolerance"] += max(abs(a - b) for a, b in pairs) <= tolerance
            count["identical_as_printed"] += all(f"{100 * a:.2f}" == f"{100 * b:.2f}" for a, b in pairs)
            count["identical"] += all(a == b for a, b in pairs)
            count["objective_better"] += run["J"] < alone["J"] - tie
            count["objective_worse"] += run["J"] > alone["J"] + tie
    return {"tolerance_in_percentage_points": 100 * tolerance, "printed": "two decimals of a per cent", **{k: int(v) for k, v in count.items()}}


def differences() -> dict:
    out = {}
    e10 = load("e10_qaoa_exact")

    def ratios(rows, arm, depth):
        return np.array([r["approx_ratio"] for r in rows if r["arm"] == arm and r["p"] == depth])

    for depth in (1, 2, 3):
        a, b = ratios(e10["runs"], "norm", depth), ratios(e10["platform_runs"], "platform", depth)
        ci = ttest_ind(a, b, equal_var=False).confidence_interval()
        out[f"E10 depth {depth}: emulation minus product, energy ratio"] = {
            "unit": f"one training run, {len(a)} and {len(b)}", "means": [float(a.mean()), float(b.mean())], "mean": float(a.mean() - b.mean()),
            "low": float(ci.low), "high": float(ci.high), "p": float(mannwhitneyu(a, b, alternative="two-sided").pvalue)}
    e11 = load("e11_rydberg_tuned_control")["test"]
    d = e11["paired_difference"]
    out["E11: static radius minus tuned control, optimal readouts"] = {
        "unit": "one instance, 24", "mean": d["mean"], "low": d["mean"] - d["ci95"], "high": d["mean"] + d["ci95"], "p": e11["wilcoxon_p"]}
    e27 = newest("e27_hardware_amplitude_estimation_ibm_marrakesh_20261120T215106Z.json")
    rule = e27["criterion"]
    out["E27: share of estimates within the tolerance, against ideal sampling"] = {
        "unit": "one block of shots, 600", "mean": rule["hit_rate"], "low": rule["hit_rate_ci95"][0], "high": rule["hit_rate_ci95"][1],
        "ideal_sampling": rule["q0"], "p": rule["p"]}
    out["E27: mean squared error over that of ideal sampling"] = {
        "unit": "one block of shots, 600", "mean": e27["rho"]["value"], "low": e27["rho"]["ci95"][0], "high": e27["rho"]["ci95"][1]}
    e28 = newest("e28_hardware_qaoa_device_training_ibm_fez_*.json")["primary"]
    out["E28: trained on the device minus transferred angles, energy ratio"] = {
        "unit": "one instance, 10", **interval(e28["differences"]), "median": e28["median"], "p": e28["p"]}
    e33 = load("e33_summary")
    full = {}
    for path in sorted(glob.glob(str(RESULTS / "e33_hardware_portfolio_depth_ibm_kingston_*.json"))):
        for r in json.loads(Path(path).read_text())["rows"]:
            if r["arm"] == "qaoa":
                full.setdefault((r["n"], r["instance"], r["rep"]), {})[r["depth"]] = r["full_gap"]
    for row in e33["h3_one_layer_minus_two"]:
        pairs = [v for (n, _, _), v in full.items() if n == row["n"]]
        out[f"E33 {row['n']} assets: one layer minus two, gap of a batch of 200"] = {
            "unit": "one instance, 10", "mean": row["difference"]["mean"], "low": row["difference"]["mean"] - row["difference"]["ci95"],
            "high": row["difference"]["mean"] + row["difference"]["ci95"], "p": row["wilcoxon_p"],
            "pairs_of_runs_with_the_same_best_gap": [sum(abs(v[1] - v[2]) <= ZERO for v in pairs), len(pairs)]}
    return out


def _bell_counts(record: dict, order=None) -> list:
    """Counts of the Bell circuits of one E41 archive, repeats of a circuit added up."""
    if order is None:
        rows = [(r["circuit"], r["counts"]) for r in record["circuits"] if r["part"] == "bell"]
    else:
        rows = [(circuit, counts) for places, pub in zip(order, record["counts"])
                for (part, circuit), counts in zip(places, pub) if part == "bell"]
    merged: dict = {}
    for circuit, counts in rows:
        for word, times in counts.items():
            merged.setdefault(circuit, {})[word] = merged.setdefault(circuit, {}).get(word, 0) + times
    return [merged[k] for k in sorted(merged)]


def _boundary_case(draws: int = 100_000, shots: int = 400) -> dict:
    """S = 2.6 with changes of 0.6 between the settings: S less the changes is exactly 2, the limit of the rule."""
    signs = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    rng, wins, value = np.random.default_rng(6147), np.zeros(draws), {}
    for x, y in product((0, 1), repeat=2):
        cells = np.array([(1 + 0.075 * a * (-1) ** y + 0.075 * b * (-1) ** x + 0.65 * a * b * (-1) ** (x * y)) / 4 for a, b in signs])
        counts = rng.multinomial(shots, cells, draws)
        same = counts[:, 0] + counts[:, 3]
        wins += same if x * y == 0 else shots - same
        value[x, y] = [(counts @ np.array([f(a, b) for a, b in signs])) / shots for f in (lambda a, b: a * b, lambda a, b: a, lambda a, b: b)]
    s = value[0, 0][0] + value[0, 1][0] + value[1, 0][0] - value[1, 1][0]
    changes = (abs(value[0, 0][1] - value[0, 1][1]) + abs(value[1, 0][1] - value[1, 1][1])
               + abs(value[0, 0][2] - value[1, 0][2]) + abs(value[0, 1][2] - value[1, 1][2]))
    need = int(binom.isf(0.01, 4 * shots, 0.75)) + 1
    passes = float(np.mean((wins >= need) & (s - changes > 2.0)))
    return {"shots_per_setting": shots, "one_pair_passes": passes, "two_pairs_pass": passes ** 2,
            "reading": "a pair that is flagged is inconclusive; an estimate of the changes without its error does not hold the level of 0.01"}


def _key_rule(shots: int = 200, positions: int = 800) -> dict:
    """What the 11% line of the key exchange is, and how often a link on the line passes its bootstrap bound.

    The case: the two bits of one circuit flip together and all others never, so k shots with a flip are 2k of
    ``2 * positions`` bits. The bound is the 99th percentile over resampled shots."""
    def entropy(q: float) -> float:
        return -q * math.log2(q) - (1.0 - q) * math.log2(1.0 - q)

    line = brentq(lambda q: 1.0 - 2.0 * entropy(q), 0.05, 0.2)
    most = max(k for k in range(1, shots) if binom.ppf(0.99, shots, k / shots) / positions < line)
    return {"equal_shares_without_a_key": line, "key_left_with_2_and_15_per_cent": 1.0 - entropy(0.02) - entropy(0.15),
            "shots": shots, "most_flips_that_pass": int(most), "chance_to_pass_on_the_line": float(binom.cdf(most, shots, positions / shots * line)),
            "reading": "the bootstrap bounds of the key exchange are approximate; the line is the case of equal shares in both bases"}


def bell() -> dict:
    import e41_protocol_limits as e41
    from core.quantum_security import protocols as p

    price = {"iqm-garnet": 0.00145, "iqm-emerald": 0.0016, "rigetti-cepheus": 0.000425, "aqt-ibex": 0.0235}
    jobs = {}
    for path in sorted(glob.glob(str(RESULTS / "e41_protocol_limits_*Z.json"))):
        stored, tag = json.loads(Path(path).read_text()), Path(path).stem.removeprefix("e41_protocol_limits_")
        if "bell" not in stored:
            continue
        with gzip.open(RESULTS / "raw" / stored["job"]["archive"]) as handle:
            record = json.load(handle)
        order = None
        if tag.startswith("ibm_"):
            order = next(j for j in load("e41ibm_submission")["jobs"] if j["job_id"] == stored["job"]["job_id"])["order"]
        plan, _ = e41.design()["bell"]
        pairs, joint = plan.meta["pairs"], {}
        for arm in (p.QUANTUM, p.CONTROL):
            variance = 0.0
            for setting, measured in plan.arms(_bell_counts(record, order), arm):
                if setting["setting"] in ("ZZ", "XX"):  # the two settings of the key, not part of S
                    continue
                rows = [(sum(word[2 * k] == word[2 * k + 1] for k in range(pairs)), times) for word, times in p._shots(measured)]
                n = sum(times for _, times in rows)
                mean = sum(agree * times for agree, times in rows) / n
                variance += sum((agree - mean) ** 2 * times for agree, times in rows) / n / n
            joint[arm] = 2.0 / pairs * math.sqrt(variance)  # S sums 2 * agree - 1 over four settings, averaged over the pairs
        shares = [pair["wins"] / pair["rounds"] for pair in stored["bell"]["quantum"]["pairs"]]

        def chance(rounds: int) -> list:
            need = int(binom.isf(e41.ALPHA, rounds, 0.75)) + 1
            return [float(binom.sf(need - 1, rounds, share)) for share in shares]

        rounds = next((n for n in range(20, 4000, 4) if math.prod(chance(n)) >= 0.9), None)
        device = tag.rsplit("_", 1)[0]
        jobs[tag] = {
            "share_of_wins": shares, "pair_flagged": stored["bell"]["depends_on_the_other_side"],
            "mean_s": stored["bell"]["quantum"]["whole"]["s"], "error_as_reported": stored["bell"]["quantum"]["whole"]["s_error"],
            "error_from_the_shots": joint[p.QUANTUM], "error_of_the_control_from_the_shots": joint[p.CONTROL],
            "control_error_as_reported": stored["bell"]["control"]["whole"]["s_error"], "rounds_stated_for_one_pair": stored["bell"]["rounds_for_a_pass"],
            "chance_of_each_pair_at_the_stated_rounds": chance(stored["bell"]["rounds_for_a_pass"]) if stored["bell"]["rounds_for_a_pass"] else None,
            "rounds_for_both_pairs": rounds,
            "usd_with_the_control": None if rounds is None or device not in price else round(0.30 + 2 * rounds * price[device], 2)}
    rescued = [tag for tag, j in jobs.items() if any(j["pair_flagged"]) and json.loads(
        (RESULTS / f"e41_protocol_limits_{tag}.json").read_text())["verdict"]["bell"] == "passed"]
    return {"jobs": jobs, "jobs_with_a_flagged_pair": [tag for tag, j in jobs.items() if any(j["pair_flagged"])], "passed_with_a_flagged_pair": rescued,
            "largest_change_of_an_error": max(abs(j["error_from_the_shots"] - j["error_as_reported"]) for j in jobs.values()),
            "model": "independent pairs with the measured shares of wins; the errors of these shares are not in the chance", "boundary_case": _boundary_case(),
            "key_rule": _key_rule()}


def counts() -> dict:
    direct = load("e14_ibm_hardware_controls_sqd")["sqdrift_raw_counts"]["rows"]
    earlier = load("e13_hardware_statistics")["sqdrift_valid_fraction"]
    rate = load("e13_hardware_statistics")["uniform_valid_rate"]
    return {"jobs": [{"shots": d["shots"], "valid": d["valid"]["count"], "valid_in_E13": e["valid_shots"],
                      "p_against_uniform": float(binomtest(d["valid"]["count"], d["shots"], rate).pvalue)} for d, e in zip(direct, earlier)],
            "reading": "E13 had turned a rounded rate back into a count; the direct tally of E14 counts"}


def producers() -> dict | None:
    """Needs the history of the repository; None in the reproduction package."""
    def git(*args) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)

    top = git("rev-parse", "--show-toplevel").stdout.strip()
    if not top or git("cat-file", "-e", "05211244^{commit}").returncode:
        return None
    here = ROOT.relative_to(top).as_posix()
    scripts = sorted((p.stem for p in ROOT.glob("*.py")), key=len, reverse=True)
    missing, held = {}, 0
    for path in sorted(p for p in RESULTS.glob("*.json") if p.stem != NAME):
        commit = (json.loads(path.read_text()).get("provenance") or {}).get("commit")
        number = path.stem.split("_")[0] + "_"
        script = next((s for s in scripts if path.stem.startswith(s)), None) or next((s for s in scripts if s.startswith(number)), None)
        if not commit or not script:
            continue
        script += ".py"
        if git("cat-file", "-e", f"{commit}:{here}/{script}").returncode == 0:
            held += 1
            continue
        first = git("log", "--diff-filter=A", "--format=%h", "--", f":(top){here}/{script}").stdout.split()
        missing[path.name] = {"recorded_commit": commit, "script": script, "first_commit_with_the_script": first[-1] if first else None}
    return {"results_whose_commit_holds_the_script": held, "results_whose_commit_lacks_it": missing}


PARTS = {"budgets": budgets, "blocks": blocks, "stages": stages, "display": display, "differences": differences,
         "bell": bell, "counts": counts, "producers": producers}


def same(a, b, where: str = "") -> list:
    """The places where two results differ by more than rounding."""
    if isinstance(a, dict) and isinstance(b, dict):
        keys = set(a) | set(b)
        return [x for k in sorted(keys, key=str) for x in (same(a[k], b[k], f"{where}/{k}") if k in a and k in b else [f"{where}/{k}"])]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return [f"{where}: length"] if len(a) != len(b) else [x for i, (p, q) in enumerate(zip(a, b)) for x in same(p, q, f"{where}[{i}]")]
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return [] if a == b else [where]
    return [] if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) else [where]


def main() -> None:
    found = {name: part() for name, part in PARTS.items()}
    found = json.loads(json.dumps(found, default=float))
    if "--check" in sys.argv:
        stored = load(NAME)
        wrong = [w for name in PARTS for w in same(found[name], stored[name], name) if found[name] is not None]
        print("\n".join(wrong) or f"all {len(PARTS)} parts agree with the stored file")
        sys.exit(1 if wrong else 0)
    for name in (n for n, part in found.items() if part is None and (RESULTS / f"{NAME}.json").exists()):
        found[name] = load(NAME)[name]
        print(f"{name}: kept as stored, because it reads the history of the repository, which is not here")
    save(NAME, {"design": __doc__.split("Usage:")[0].strip(), **found})


if __name__ == "__main__":
    main()
