"""E38, the check that stopped its first run: the runs of rounds 7 and 11 again, with the libraries that are installed.

Rounds 7 (E29) and 11 (E36) each ran the product's diagonalization once per input and group with its default
settings: 50 runs in round 7 and 90 in round 11. E38 repeats these 140 runs as its check 7 and compares
nothing unless they return the stored energies to 1e-8 Ha. Its first run stopped there (amendment 1 of
e38_equal_dimension.py).

This script makes the 140 runs and nothing else, with whatever versions of the numerical libraries are
installed, and stores for each run how far it is from the stored run of its round. It was first made as a
scratch diagnosis on 29 December 2026, after the first run of E38 had stopped and before its amendment; it is
kept as a script so that the numbers the paper quotes from that diagnosis have a stored source. What it showed
then is in amendment 1: with the libraries as refreshed on 28 December nine runs differ, and with the libraries
from before the refresh none does.

It makes no run with a limit on the dimension and compares no inputs at equal dimension. Next to the
differences it reports the tests of the two rounds that compare the device's samples with strings drawn from
their marginals (one-sided exact Wilcoxon signed-rank test over the ten groups, as the rounds made it), once
on the stored runs and once on the runs made here. These are descriptive: they say whether a decision of a
round depends on the versions of the libraries.

The inputs, the problems and a run are those of e38_equal_dimension.py, which builds them with the functions
of the rounds. No job is sent.

Usage (from this directory, with the platform's solver package on PYTHONPATH):
    python e38_stored_runs.py            # the 140 runs; writes results/e38_stored_runs_<libraries>.json
    python e38_stored_runs.py --trial    # group 0 only, 14 runs; prints and writes nothing
"""

from __future__ import annotations

import argparse
import json
import time

import e38_equal_dimension as e38

e29, e20, hj = e38.e29, e38.e20, e38.hj

STEM = "e38_stored_runs"
#: The tests of the rounds on device samples against their marginals: (round, first input, second input, name).
TESTS = (("round 11", "lucj:H", "lucj:HS", "round 11, LUCJ: device samples below their marginals (its primary test)"),
         ("round 11", "sqdrift:H", "sqdrift:HS", "round 11, SqDRIFT: device samples below their marginals (its test 1)"),
         ("round 7", "sqdrift:H", "sqdrift:HS", "round 7, SqDRIFT: device samples below their marginals (its primary test)"))
DESIGN = __doc__.split("\nUsage (")[0].strip()


def tag(software: dict) -> str:
    """The name of the libraries in the file name of a result."""
    if software == e38.ROUNDS_SOFTWARE:
        return "libraries_before_the_refresh"
    return "_".join(f"{name}-{software[name]}" for name in ("pyscf", "numpy", "scipy"))


def stored_rows(name: str) -> tuple:
    """(file name, {(input, group): stored run}) of a round."""
    module = e38.SOURCE[name]
    path = hj.OUT / f"{module.STEM}_{hj.load_manifest(module.EXPERIMENT)['jobs'][-1]['tag']}.json"
    rows = json.loads(path.read_text())["rows"]
    return path.name, {(r["arm"] if ":" in r["arm"] or r["arm"] == "U" else f"sqdrift:{r['arm']}", r["group"]): r for r in rows}


def runs(groups: list) -> list:
    """Every input of every group of both rounds, once, without a limit and with the seed of the round."""
    data = e38.offline()
    inputs = e38.inputs_of(data, e38.device_samples(data), list(range(e38.K)))
    default = e29.DEFAULTS["max_iterations"]
    tasks = [(data[name]["problem"], name, which, k, by_group[k], None, k, default)
             for name in e38.ROUNDS for which, by_group in inputs[name].items() for k in groups]
    with e29.spawn_pool(min(e38.pool_workers(), len(tasks))) as pool:
        return [{key: value for key, value in row.items() if key != "seconds"} for row in pool.map(e38.cell, tasks)]


def compare(rows: list, groups: list) -> dict:
    """Per round: how many runs return the stored energy, the runs that do not, and the tests of the round."""
    out = {}
    for name in e38.ROUNDS:
        file, old = stored_rows(name)
        mine = {(r["input"], r["group"]): r for r in rows if r["round"] == name}
        gaps = {key: abs(run["energy"] - old[key]["energy"]) for key, run in mine.items()}
        apart = sorted(key for key, gap in gaps.items() if gap > e38.ENERGY_TOL)
        together = [gap for key, gap in gaps.items() if key not in apart]
        out[name] = {
            "stored_result": file, "runs": len(mine), "tolerance_ha": e38.ENERGY_TOL, "runs_that_agree": len(together),
            "largest_difference_of_those_ha": max(together) if together else None,
            "runs_that_differ": [{
                "input": which, "group": k, "difference_mha": 1000.0 * gaps[(which, k)],
                "error_mha": mine[(which, k)]["error_mha"], "stored_error_mha": old[(which, k)]["error_mha"],
                "dimension": mine[(which, k)]["dimension"], "stored_dimension": old[(which, k)]["dimension"],
                "iterations": mine[(which, k)]["ran"], "stored_iterations": old[(which, k)]["iterations"]}
                for which, k in apart]}
        if len(groups) == e38.K:
            out[name]["tests"] = {}
            for of_round, first, second, title in TESTS:
                if of_round != name:
                    continue
                here = [[mine[(which, k)]["error_mha"] for k in groups] for which in (first, second)]
                then = [[old[(which, k)]["error_mha"] for k in groups] for which in (first, second)]
                out[name]["tests"][title] = {
                    "on_the_runs_made_here": {**e29.signed_rank(here[0], here[1], "less"),
                                              "mean_errors_mha": [sum(v) / len(v) for v in here]},
                    "on_the_stored_runs": {**e29.signed_rank(then[0], then[1], "less"),
                                           "mean_errors_mha": [sum(v) / len(v) for v in then]}}
    return out


def report(result: dict) -> None:
    for name, block in result.items():
        print(f"\n{name}: {block['runs_that_agree']} of {block['runs']} runs return the stored energy of "
              f"{block['stored_result']} to {block['tolerance_ha']:g} Ha (largest difference of those: "
              f"{block['largest_difference_of_those_ha']:.2e} Ha)")
        for run in block["runs_that_differ"]:
            print(f"  differs: {run['input']}, group {run['group']}: {run['error_mha']:.3f} mHa at {run['dimension']} "
                  f"determinants after {run['iterations']} iterations; stored {run['stored_error_mha']:.3f} mHa at "
                  f"{run['stored_dimension']} after {run['stored_iterations']}; difference {run['difference_mha']:.3f} mHa")
        for title, test in block.get("tests", {}).items():
            for where, t in test.items():
                print(f"  {title}, {where.replace('_', ' ')}: {t['mean_errors_mha'][0]:.2f} against "
                      f"{t['mean_errors_mha'][1]:.2f} mHa, smaller in {t['first_smaller']} of {t['groups']}, median "
                      f"difference {t['median_difference']:+.2f} mHa, p = {t['p']:.4g}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trial", action="store_true", help="group 0 only; prints and writes nothing")
    args = p.parse_args(argv)
    software = e38.software()
    name = f"{STEM}_{tag(software)}"
    if not args.trial:
        if (hj.OUT / f"{name}.json").exists():
            print(f"the result {name}.json exists and is not replaced")
            return
        e20.require_committed_code()
    started = time.time()
    groups = [0] if args.trial else list(range(e38.K))
    rows = runs(groups)
    result = compare(rows, groups)
    print(f"E38, the runs of the rounds without a limit, with {json.dumps(software)}")
    report(result)
    if args.trial:
        return
    hj.save_result(name, {
        "design": DESIGN, "software": software, "libraries_before_the_refresh": software == e38.ROUNDS_SOFTWARE,
        "product": e38.require_product(), "runs": len(rows), "rounds": result, "rows": rows,
        "wall_s": round(time.time() - started, 1)})


if __name__ == "__main__":
    main()
