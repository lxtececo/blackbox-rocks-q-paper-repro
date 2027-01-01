"""E34 - Replication of hardware round 9 (portfolio QAOA from 8 to 24 assets, one layer and two) on another device. Hardware round 10.

Analysis plan fixed before any run of this script.

Question. Round 9 (E33; ibm_kingston; five jobs on 26 December 2026 UTC) sampled the product's
portfolio circuit with one layer and with two at 8, 12, 16, 20 and 24 assets and found:
 H1  the selection that the product's rule returns from 200 shots is closer to the optimum for the
     trained bindings than for the null bindings: rejected in all ten cells, the trained bindings
     closer (p = 2 / 1024 each);
 H2  the approximation ratio of the samples, trained bindings against null bindings: rejected in
     all ten cells, the trained bindings higher;
 H3  the gap of that selection with one layer against two: rejected at 12 and at 16 assets, where
     two layers gave the lower gap, and not at 8, 20 and 24 assets.
Do these decisions hold on another device?

What is run. Nothing of round 9 is changed.
 - Instances, circuits and bindings are those of E33: ten instances per size, two circuits per
   instance, five trained and two null bindings per circuit, read from results/e33_trained.json,
   the file that round 9 used. A job records its checksum.
 - 4 000 shots per binding. One job per size: 20 circuits x 7 bindings x 4 000 = 560 000 shots.
 - Transpilation, sampler settings and the order of the jobs are those of E33 (e33.prepare,
   hardware_jobs.submit): optimisation level 3 for the device, the best of eight seeds by
   two-qubit gate count; XY4 dynamical decoupling and gate twirling; the job of 8 assets first, a
   larger size only after every smaller one has finished and only if the job of 8 assets recorded
   at most 1.5 times its estimated QPU seconds.
 - The global phase of every transpiled circuit is set to zero, as in round 9 from its job of 20
   assets on (the amendment of E33). Here that holds for all five jobs. It changes no measurement
   probability.
 - Analysis: the functions of E33 (analyse, summarise), unchanged, with its outcomes, its batches
   and its seeds. A job records the checksum of e33_hardware_portfolio_depth.py at submission and
   is analysed only while that file has this checksum.

Hypotheses and tests, exactly as in round 9. H1 and H2 in each of the ten cells (threshold
0.05 / 10) and H3 at each of the five sizes (threshold 0.05 / 5): Wilcoxon signed-rank tests over
the ten instances, two-sided.

Replication criteria. A rejection counts only in the direction that round 9 found.
 Primary.   H1 is rejected in all ten cells.
 Secondary. Each test of H2 and of H3 gives the decision it gave in round 9: H2 rejected in all ten
            cells; H3 rejected at 12 and at 16 assets with the lower gap for two layers, and not
            rejected at 8, 20 and 24 assets. Where neither round rejects H3, that does not show the
            two circuits to be equal; the interval of the difference is reported.
 Nothing else enters the criteria.

Reported descriptively only, whatever the outcome
 - per cell the values of round 9 next to those of this round: the gap from batches of 200 shots
   and from all shots, the approximation ratio and the share of its exact value that is kept, the
   share of the optimum's excess probability that is kept, the two-qubit gates, the product of the
   reported two-qubit fidelities and the age of the calibration data. No test is made between the
   rounds: they differ in the device, in the day and in the state of the calibration, and this
   design does not separate the three;
 - everything else that E33 describes.

Device. The account's plan lists two devices with at least 24 qubits, ibm_kingston and ibm_fez.
Round 9 ran on ibm_kingston; this round runs on ibm_fez, and --submit refuses any other device.
The reported errors and the queues of both devices were read before this plan was written
(--devices of E33). They do not enter the choice, since there is one other device. The jobs are
submitted once this plan is committed, whatever the age of the device's calibration data; that age
is recorded with every circuit. Before the plan was committed, a rehearsal without a job transpiled
the circuits of 8 and of 24 assets for ibm_fez: 95 and 213, 891 and 1 823 two-qubit gates, as on
ibm_kingston, with a product of the reported two-qubit fidelities of 0.82 and 0.65 at 8 assets and
0.15 and 0.02 at 24 (round 9: 0.88 and 0.76, 0.27 and 0.06). The plan was not changed after it.

What this round cannot show. An advantage over classical computing, as in round 9: the benchmark
of every instance is an enumeration that takes seconds.

No run is excluded. A job that ends in an error is submitted once more and both are listed. Raw
counts are archived before any analysis, and the result of a job is never replaced. The dry runs of
this design are those of E33; this script has none.

Usage
  e34_hardware_portfolio_depth_replication.py --plan      offline: the jobs, the QPU-seconds estimate, the record of round 9
  e34_hardware_portfolio_depth_replication.py --status    device, account usage, jobs
  e34_hardware_portfolio_depth_replication.py --submit --size N     submit the job of N assets
  e34_hardware_portfolio_depth_replication.py --collect   archive the counts of finished jobs, then analyse them
  e34_hardware_portfolio_depth_replication.py --analyse   analyse archived counts that have no result yet
  e34_hardware_portfolio_depth_replication.py --summary   the ten cells next to those of round 9, and the replication criteria
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import hardware_jobs as hj
from common import RESULTS, mean_ci, provenance

e33 = hj._import_script("e33_hardware_portfolio_depth")
e20 = hj.e20

EXPERIMENT = "e34"
STEM = "e34_hardware_portfolio_depth_replication"
DEVICE = "ibm_fez"
ROUND_9 = RESULTS / "e33_summary.json"
ROUND_9_STEM = "e33_hardware_portfolio_depth"
ROUND_9_H3 = {8: False, 12: True, 16: True, 20: False, 24: False}     # where round 9 rejected H3, two layers lower
THRESHOLDS = {"h1": e33.H1_THRESHOLD, "h2": e33.H2_THRESHOLD, "h3": e33.H3_THRESHOLD}
DESIGN = __doc__.split("\nUsage\n")[0].strip()


# --------------------------------------------------------------------------- round 9 as stored


def code_of_round_9() -> str:
    return hashlib.sha256(Path(e33.__file__).read_bytes()).hexdigest()


def calibration_age(result: dict) -> list:
    """Minutes between the calibration data of a job's circuits and its submission: [youngest, oldest]."""
    sent = datetime.strptime(result["job"]["submitted_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    ages = [(sent - datetime.fromisoformat(c["calibration_date"])).total_seconds() / 60 for c in result["circuits"]]
    return [min(ages), max(ages)]


def round_9() -> dict:
    """Round 9 as stored, by cell, by size and by job. Stops if its decisions are not those the plan states."""
    old = json.loads(ROUND_9.read_text())
    cells = {(row["n"], row["depth"]): row for row in old["table"]}
    h3 = {row["n"]: row for row in old["h3_one_layer_minus_two"]}
    stated = (sorted(cells) == [(n, depth) for n in e33.SIZES for depth in e33.DEPTHS]
              and all(holds(c["h1"], -1) and holds(c["h2"], +1) for c in cells.values())
              and all(holds(h3[n], +1) == ROUND_9_H3[n] and h3[n]["rejects"] == ROUND_9_H3[n] for n in e33.SIZES))
    if not stated:
        raise SystemExit(f"{ROUND_9.name} does not hold the decisions of round 9 that the plan states")
    results = {r["n"]: r for r in (json.loads(p.read_text()) for p in sorted(RESULTS.glob(f"{ROUND_9_STEM}_ibm_*.json")))}
    jobs = {}
    for job in old["jobs"]:
        result = results[job["n"]]
        if result["job"]["job_id"] != job["job_id"]:
            raise SystemExit(f"the stored result of round 9 for {job['n']} assets is not that of job {job['job_id']}")
        jobs[job["n"]] = {"device": job["device"], "submitted_utc": job["submitted_utc"], "usage_s": job["usage_s"],
                          "calibration_age_min": calibration_age(result),
                          "p_no_two_qubit_error": {d: result["cells"][str(d)]["circuits"]["p_no_two_qubit_error"]["mean"]
                                                   for d in e33.DEPTHS}}
    return {"cells": cells, "h3": h3, "jobs": jobs}


def holds(test: dict, sign: int) -> bool:
    """A test rejects, and the mean difference has the sign that round 9 found."""
    return bool(test["rejects"]) and sign * test["difference"]["mean"] > 0


# --------------------------------------------------------------------------- the jobs


def plan() -> None:
    circuits, checksum, _ = e33.load_trained()
    old = round_9()
    basis = hj.usage_basis()
    job = hj.qpu_seconds([(None, [None] * (e33.SEEDS + 2), e33.SHOTS)] * (len(e33.INSTANCES) * len(e33.DEPTHS)), basis)
    print(f"E34 on {DEVICE}: {len(e33.SIZES)} jobs, one per size {e33.SIZES}; per job {job['pubs']} circuits with "
          f"{e33.SEEDS + 2} bindings each")
    hj.print_estimate(job, basis)
    print(f"all jobs: {len(e33.SIZES) * job['seconds']:.0f} s estimated; round 9 recorded "
          f"{sum(j['usage_s'] for j in old['jobs'].values()):.0f} s on {old['jobs'][e33.SIZES[0]]['device']}")
    print(f"{e33.TRAINED.name}: sha256 {checksum[:12]}, {len(circuits)} circuits; script of E33: sha256 {code_of_round_9()[:12]}")
    print(f"round 9 as stored: H1 and H2 rejected in all {len(old['cells'])} cells; H3 rejected at "
          f"{[n for n in e33.SIZES if ROUND_9_H3[n]]} assets")


def submit(args) -> None:
    if args.size is None:
        raise SystemExit("not submitted: --submit needs --size")
    n, name = args.size, os.environ.get("QFPO_IBM_BACKEND")
    if name != DEVICE:
        raise SystemExit(f"not submitted: E34 runs on {DEVICE}, QFPO_IBM_BACKEND is {name}")
    e20.check_defaults()
    e20.require_committed_code()
    round_9()
    circuits, checksum, _ = e33.load_trained()
    opened, backend = hj.device()
    manifest = hj.load_manifest(EXPERIMENT)
    hj.refresh(manifest, opened)
    facts = {"kind": f"n{n}", "n": n, "shots": e33.SHOTS, "trained_sha256": checksum, "e33_sha256": code_of_round_9()}
    if not manifest["jobs"]:
        if n != e33.SIZES[0]:
            raise SystemExit(f"not submitted: the job of {e33.SIZES[0]} assets goes first")
        facts["devices_of_the_plan"] = e33.devices()
    else:
        done = {e["n"]: e for e in manifest["jobs"] if e["state"] == "DONE" and e["usage_s"]}
        missing = [m for m in e33.SIZES if m < n and m not in done]
        if missing:
            raise SystemExit(f"not submitted: no finished job with recorded QPU seconds for {missing} assets")
        first = done.get(e33.SIZES[0])
        if first and first["usage_s"] > e33.FIRST_JOB_FACTOR * first["estimate"]["seconds"]:
            raise SystemExit(f"not submitted: the job of {e33.SIZES[0]} assets used {first['usage_s']:.0f} s, more than "
                             f"{e33.FIRST_JOB_FACTOR} times its estimate of {first['estimate']['seconds']:.0f} s; stopping to reassess")
    pubs, facts["circuits"] = e33.prepare(n, backend, circuits)
    print(f"{n} assets on {backend.name}: two-qubit gates {sorted({(c['layers'], c['two_qubit_gates']) for c in facts['circuits']})}",
          flush=True)
    hj.submit(EXPERIMENT, __file__, opened, backend, pubs, e33.MAX_JOB_SECONDS, facts, again=args.again)


# --------------------------------------------------------------------------- analysis: that of E33


def analyse_jobs() -> None:
    todo = hj.to_analyse(EXPERIMENT, STEM)
    if not todo:
        print("E34: no archived job is without a result")
        return
    e20.check_defaults()
    e20.require_committed_code()
    circuits, checksum, _ = e33.load_trained()
    code = code_of_round_9()
    for entry, record in todo:
        started = time.time()
        if entry["trained_sha256"] != checksum or entry["e33_sha256"] != code:
            raise SystemExit(f"job {entry['job_id']} not analysed: {e33.TRAINED.name} or the script of E33 is not the file "
                             "it was submitted with")
        if any(shots != e33.SHOTS for pub in record["shots"] for shots in pub):
            raise SystemExit(f"job {entry['job_id']} not analysed: shots per binding {record['shots']}, requested {e33.SHOTS}")
        n = entry["n"]
        rows = e33.analyse([{"n": n, "instance": c["instance"], "depth": c["layers"], "bindings": c["bindings"], "counts": counts}
                            for c, counts in zip(entry["circuits"], record["counts"])])
        summary = e33.summarise(rows, circuits, n)
        for depth in e33.DEPTHS:
            mine = [c for c in entry["circuits"] if c["layers"] == depth]
            summary["cells"][str(depth)]["circuits"] = {
                "two_qubit_gates": [min(c["two_qubit_gates"] for c in mine), max(c["two_qubit_gates"] for c in mine)],
                "depth": mean_ci([c["depth"] for c in mine]),
                "p_no_two_qubit_error": mean_ci([c["p_no_two_qubit_error"] for c in mine])}
        print(f"{entry['device']}, job {entry['job_id']}: {len(rows)} bindings, QPU seconds {entry['usage_s']}", flush=True)
        e33.report(n, summary)
        hj.save_result(f"{STEM}_{entry['tag']}", {
            "design": DESIGN, "execution": entry["device"], "n": n, "defaults": e33.D, "shots": e33.SHOTS, "batch": e33.BATCH,
            "thresholds": THRESHOLDS, "devices_of_the_plan": entry.get("devices_of_the_plan"),
            "trained_sha256": checksum, "e33_sha256": code, **summary,
            "circuits": [{k: v for k, v in c.items() if k != "bindings"} for c in entry["circuits"]], "rows": rows,
            **hj.job_summary(EXPERIMENT, entry, __file__), "wall_s": round(time.time() - started, 1)})


def summary_table() -> None:
    """The ten cells of the first analysed job of every size next to round 9, and the replication criteria."""
    manifest = hj.load_manifest(EXPERIMENT)
    old = round_9()
    table, h3, jobs = [], [], []
    for n in e33.SIZES:
        entry = next((e for e in manifest["jobs"] if e["n"] == n and (hj.OUT / f"{STEM}_{e['tag']}.json").exists()), None)
        if entry is None:
            print(f"{n} assets: no analysed job")
            continue
        result = json.loads((hj.OUT / f"{STEM}_{entry['tag']}.json").read_text())
        jobs.append({"n": n, **result["job"], "calibration_age_min": calibration_age(result), "round_9": old["jobs"][n]})
        test, before = result["h3_one_layer_minus_two"], old["h3"][n]
        h3.append({"n": n, **test, "same_decision_as_round_9": holds(test, +1) == ROUND_9_H3[n] and test["rejects"] == ROUND_9_H3[n],
                   "round_9": {k: before[k] for k in ("difference", "negative", "positive", "ties", "wilcoxon_p", "rejects")}})
        for depth in e33.DEPTHS:
            cell, before = result["cells"][str(depth)], old["cells"][(n, depth)]
            row = {"n": n, "depth": depth, "two_qubit_gates": cell["circuits"]["two_qubit_gates"],
                   "circuit_depth": cell["circuits"]["depth"]["mean"],
                   "p_no_two_qubit_error": cell["circuits"]["p_no_two_qubit_error"]["mean"],
                   "batch_gap": cell["batch_gap"], "full_gap": cell["full_gap"], "ratio": cell["ratio"],
                   "p_optimum": cell["p_optimum"], "h1": cell["h1"], "h2": cell["h2"],
                   "h1_holds": holds(cell["h1"], -1), "h2_holds": holds(cell["h2"], +1),
                   "round_9": {"two_qubit_gates": before["two_qubit_gates"],
                               "p_no_two_qubit_error": old["jobs"][n]["p_no_two_qubit_error"][depth],
                               "batch_gap_qaoa": before["batch_gap"]["qaoa"]["mean"],
                               "batch_gap_null": before["batch_gap"]["null"]["mean"],
                               "full_gap_qaoa": before["full_gap"]["qaoa"]["mean"],
                               "full_gap_null": before["full_gap"]["null"]["mean"],
                               "ratio_qaoa": before["ratio"]["qaoa"]["mean"], "ratio_null": before["ratio"]["null"]["mean"],
                               "ratio_retained": before["ratio"]["retained"]["estimate"],
                               "p_optimum_retained": before["p_optimum"]["retained"]["estimate"]}}
            table.append(row)
            print(f"{n:>2} assets, {depth} layer(s), {row['two_qubit_gates'][0]}..{row['two_qubit_gates'][1]} two-qubit gates: "
                  f"batch gap {row['batch_gap']['qaoa']['mean']:.4f} vs {row['batch_gap']['null']['mean']:.4f} "
                  f"(round 9: {row['round_9']['batch_gap_qaoa']:.4f} vs {row['round_9']['batch_gap_null']:.4f}), H1 p="
                  f"{row['h1']['wilcoxon_p']} holds={row['h1_holds']}; ratio retained {row['ratio']['retained']['estimate']:.3f} "
                  f"(round 9: {row['round_9']['ratio_retained']:.3f}), H2 p={row['h2']['wilcoxon_p']} holds={row['h2_holds']}")
    for row in h3:
        print(f"{row['n']:>2} assets, one layer minus two: {row['difference']['mean']:+.4f}, p={row['wilcoxon_p']} "
              f"rejects={row['rejects']} (round 9: {row['round_9']['difference']['mean']:+.4f}, rejects="
              f"{row['round_9']['rejects']}); same decision: {row['same_decision_as_round_9']}")
    complete = len(table) == len(e33.SIZES) * len(e33.DEPTHS)
    replication = {"all_sizes_analysed": complete,
                   "primary_h1_holds_in_all_cells": complete and all(row["h1_holds"] for row in table),
                   "h1_holds_cells": sum(row["h1_holds"] for row in table),
                   "h2_holds_cells": sum(row["h2_holds"] for row in table),
                   "h3_same_decision_sizes": sum(row["same_decision_as_round_9"] for row in h3)}
    print(f"replication: {replication}")
    seconds = [job["usage_s"] for job in jobs if job["usage_s"]]
    path = hj.OUT / "e34_summary.json"             # derived from the job results; written again after a further job
    path.write_text(json.dumps({
        "provenance": provenance(), "design": DESIGN, "thresholds": THRESHOLDS, "replication": replication,
        "table": table, "h3_one_layer_minus_two": h3, "jobs": jobs,
        "qpu_seconds": {"recorded": float(sum(seconds)), "estimated": float(sum(job["estimate"]["seconds"] for job in jobs))},
        "submissions": [{k: e.get(k) for k in ("job_id", "device", "submitted_utc", "state", "n")} for e in manifest["jobs"]]},
        indent=2, default=float))
    print(f"wrote {path}")


def main(argv=None) -> None:
    p = hj.parser(__doc__, {"summary": "the ten cells next to those of round 9, and the replication criteria"})
    p.add_argument("--size", type=int, choices=e33.SIZES, help="with --submit: the number of assets of the job")
    args = hj.parse(p, argv)
    if args.size is not None and not args.submit:
        p.error("--size belongs to --submit")
    if args.plan:
        plan()
    elif args.dry_run:
        raise SystemExit("E34 has no dry run: the dry runs of this design are those of E33")
    elif args.status:
        hj.status(EXPERIMENT, *hj.device())
    elif args.submit:
        submit(args)
    elif args.collect:
        if not hj.load_manifest(EXPERIMENT)["jobs"]:
            raise SystemExit("E34: no job has been submitted")
        hj.collect(EXPERIMENT, hj.service())
        analyse_jobs()
    elif args.summary:
        summary_table()
    else:
        analyse_jobs()


if __name__ == "__main__":
    main()
