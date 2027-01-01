"""E43 - Checks after the review of 31 December 2026 that need a run. Simulation only, no device.

The review found three places where a stored result did not say what the text took from it. The runs are
repeated with the seeds of the experiment and must give the stored figures; what is new is the check.
All of it was written after the data had been seen.

  plans       E2: does each plan returned after repair and local search keep the rules (capacity of each
              site, most open sites, each region served once)? The stored result holds the cost only. The
              figures of the experiment are given again over the plans that keep them. And what do repair and
              local search return when uniformly random words take the place of the annealer, one per seed or
              the best of 200 under the QUBO? Same seeds, same code of the product.
  layouts     E3: does a layout that the mapping accepts also fit the machine? Aquila wants atoms at least
              4 um apart and rows at least 4 um apart. Counted for the layout as the mapping returns it and
              after its atoms have been moved to rows (fit_to_rows, December 2026). And for the 24
              instances of the comparison: is the drive at its limit, and is the state of lowest energy of
              the atoms, without drive, a largest set without conflict?
  dimensions  E12 and E35: random and oracle strings had been given a square of round(sqrt(D)) strings of
              each spin. The sampled space is a x b with a x b = D and need not be a square. Here both get
              a x b strings, with the factors of D closest to a square, so that every side has exactly D
              determinants. The stored control used one set of strings for both spins; "one set" keeps
              that, the shorter list being the start of the longer one, and changes the size only. "Two
              sets" draws them apart. The spin sizes of the stored runs are not on record. The orbitals of E12 were
              those the solver returned, and it returns others with other library versions; E35 stored
              their angles, and with these the stored errors come out again.
  estimators  E20: the paper defines the returns, covariances and penalty of each portfolio method in a table.
              The costs of all selections are computed from these definitions, without code of the product,
              and compared with the objectives the product builds, on the 30 instances.

Usage: e43_checks_with_a_run.py [--check] [PART ...]
  --check   runs again and compares with the stored file; writes nothing
  PART      only these parts; the others keep their stored value
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "AER_MAX_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from common import RESULTS, mean_ci, point_seed, pool_workers, save  # noqa: E402
from core.optimizers.fleet.samplers import SampleOutcome  # noqa: E402
from core.optimizers.network import quantum_solver  # noqa: E402
from core.optimizers.quantum.ibm import cvar_vqe_adapter, pce_portfolio_optimizer, qaoa_circuit  # noqa: E402
from core.preprocessing.covariance_estimation import ledoit_wolf_covariance  # noqa: E402
from core.quantum_math import portfolio_qubo  # noqa: E402
from scipy.stats import binomtest, mannwhitneyu, ttest_1samp  # noqa: E402
from sklearn.covariance import ledoit_wolf  # noqa: E402

import e19_portfolio as e19  # noqa: E402
import e2_facility as e2  # noqa: E402
import e3_rydberg as e3  # noqa: E402
import e42_corrected_statistics as e42  # noqa: E402

NAME = "e43_checks_with_a_run"
TOLERANCE = 1e-6


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


# --------------------------------------------------------------------------- plans of E2


def broken_rules(problem, solution) -> list:
    """The rules a plan breaks, read from its allocations and the scenario alone."""
    demand, site = {d.id: d.demand for d in problem.demand_points}, {s.id: s for s in problem.sites}
    served = [point for a in solution.allocations for point in a.demand_point_ids]
    out = []
    if sorted(served) != sorted(demand):
        out.append("each region served once")
    if problem.max_open_sites and len(solution.open_site_ids) > problem.max_open_sites:
        out.append("most open sites")
    if {a.site_id for a in solution.allocations if a.demand_point_ids} - set(solution.open_site_ids):
        out.append("a closed site serves")
    for a in solution.allocations:
        over = sum(demand[point] for point in a.demand_point_ids) - site[a.site_id].capacity
        if over > TOLERANCE:
            out.append(f"capacity of {a.site_id}: {over:g} too much")
    return out


def _plan(args) -> dict:
    scenario, backend, seed, options, optimum = args
    problem = e2.build_scenario(scenario)
    solution, _ = e2.solve_quantum(problem, backend=backend, seed=seed, sampler_options=options or None)
    return {"gap": 100 * (solution.total_cost - optimum) / optimum, "broken": broken_rules(problem, solution)}


def _against_benchmark(gaps, benchmark: float) -> dict:
    change = np.asarray(gaps) - benchmark
    moved = change[np.abs(change) > TOLERANCE]
    out = {"plans": len(gaps), "gap_pct": mean_ci(gaps), "minus_benchmark_pct": mean_ci(change),
           "cheaper": int((moved < 0).sum()), "dearer": int((moved > 0).sum()), "equal": int(len(change) - len(moved))}
    if len(moved):
        out["sign_test_p"] = float(binomtest(out["dearer"], len(moved)).pvalue)
        out["t_test_p"] = float(ttest_1samp(change, 0.0).pvalue)
    return out


def plans() -> dict:
    stored = load("e2_facility")
    jobs = []
    for row in stored["rows"]:
        for backend, cell in row["samplers"].items():
            jobs += [((row["scenario"], backend, "default"), (row["scenario"], backend, seed, None, row["exact"]["objective"]), gap)
                     for seed, gap in enumerate(cell["refined_gap_pct_runs"])]
    budget = next(r for r in stored["rows"] if r["scenario"] == stored["budget_scenario"])
    for name, cell in stored["budget"].items():
        backend, label = name.split("|")
        key, factor = label.split("x")
        base = e2.DEFAULT_READS if key == "reads" else int(min(max(8 * budget["qubo_vars"], 500), 4000))
        jobs += [((budget["scenario"], backend, label), (budget["scenario"], backend, seed, {key: base * int(factor)}, budget["exact"]["objective"]), gap)
                 for seed, gap in enumerate(cell["refined_gap_pct_runs"])]
    with ProcessPoolExecutor(max_workers=pool_workers()) as pool:
        found = list(pool.map(_plan, [job for _, job, _ in jobs]))
    out: dict = {}
    for (key, (_, _, seed, _, _), gap), plan in zip(jobs, found):
        assert abs(plan["gap"] - gap) < TOLERANCE, (key, seed, plan["gap"], gap)
        cell = out.setdefault(" ".join(key), {"runs": 0, "broken": {}, "gaps": {}})
        cell["runs"] += 1
        if plan["broken"]:
            cell["broken"][str(seed)] = plan["broken"]
        else:
            cell["gaps"][str(seed)] = plan["gap"]
    for name, cell in out.items():
        row = next(r for r in stored["rows"] if r["scenario"] == name.split()[0])
        cell["valid"] = _against_benchmark(list(cell.pop("gaps").values()), row["benchmark_gap_to_exact_pct"])
        cell["benchmark_gap_pct"] = row["benchmark_gap_to_exact_pct"]
    return {"plans_checked": len(jobs), "plans_that_break_a_rule": sum(len(c["broken"]) for c in out.values()),
            "same_gaps_as_stored": True, "cells": out, "random_words": _random_words(stored["rows"], out)}


WORDS = (1, 200)


def _random_plan(args) -> dict:
    scenario, words, seed, optimum = args
    problem = e2.build_scenario(scenario)
    rng = np.random.default_rng(seed)

    def random_word(qubo, **_) -> SampleOutcome:
        drawn = rng.integers(0, 2, size=(words, qubo.n_vars))
        energies = [qubo.energy(word) for word in drawn]
        best = int(np.argmin(energies))
        return SampleOutcome(bits=drawn[best], energy=float(energies[best]), backend_name="random words", platform="cpu",
                             execution_mode="simulator", reads=words)

    with patch.object(quantum_solver, "sample_qubo", random_word):
        solution, diagnostics = e2.solve_quantum(problem, backend="dwave", seed=seed)
    return {"gap": 100 * (solution.total_cost - optimum) / optimum, "broken": broken_rules(problem, solution),
            "raw_feasible": bool(diagnostics["raw_feasible"])}


def _random_words(rows: list, annealed: dict) -> dict:
    """The plans of E2 with random words in the place of the annealer; every mean is over the plans that keep the rules."""
    jobs = [(row["scenario"], words, seed, row["exact"]["objective"]) for row in rows for words in WORDS for seed in range(10)]
    with ProcessPoolExecutor(max_workers=pool_workers()) as pool:
        found = list(pool.map(_random_plan, jobs))
    out = {}
    for row in rows:
        for words in WORDS:
            cells = [plan for (scenario, w, _, _), plan in zip(jobs, found) if (scenario, w) == (row["scenario"], words)]
            good = [c["gap"] for c in cells if not c["broken"]]
            out[f"{row['scenario']}, best of {words}"] = {
                "runs": len(cells), "raw_feasible": sum(c["raw_feasible"] for c in cells),
                "broken": {str(i): c["broken"] for i, c in enumerate(cells) if c["broken"]},
                "valid": _against_benchmark(good, row["benchmark_gap_to_exact_pct"]), "gaps": [c["gap"] for c in cells],
                "annealing_minus_random": {}}
            for backend, cell in row["samplers"].items():
                broken = annealed[f"{row['scenario']} {backend} default"]["broken"]
                gaps = [gap for seed, gap in enumerate(cell["refined_gap_pct_runs"]) if str(seed) not in broken]
                out[f"{row['scenario']}, best of {words}"]["annealing_minus_random"][backend] = {
                    "mean_pct": float(np.mean(gaps) - np.mean(good)), "rank_test_p": float(mannwhitneyu(gaps, good).pvalue)}
    return out


# --------------------------------------------------------------------------- layouts of E3


def fits_machine(positions) -> tuple:
    """(atoms 4 um apart, rows 4 um apart), on the position grid of the machine."""
    grid = np.rint(np.asarray(positions) / e3.rm.POSITION_RESOLUTION_M).astype(int)
    apart = int(round(e3.rm.MIN_ATOM_SPACING_M / e3.rm.POSITION_RESOLUTION_M))
    gaps = [((a - b) ** 2).sum() for i, a in enumerate(grid) for b in grid[i + 1:]]
    rows = np.unique(grid[:, 1])
    return min(gaps) >= apart ** 2, len(rows) < 2 or int(np.diff(rows).min()) >= apart


def _layout(args) -> dict:
    points, ratio = args
    closest = min(math.dist(a, b) for i, a in enumerate(points) for b in points[i + 1:])
    graph = e3.rm.conflict_graph(e3.rm.SpacingProblem(e3.sites_from_km(points), ratio * closest))
    out = {"ratio": ratio, "accepted": False, "as_returned": False, "in_rows": False}
    try:
        layout = e3.rm.embed(graph, ratio * closest, max_atoms=e3.rm.MAX_AQUILA_ATOMS)
    except e3.rm.EmbeddingError:
        return out
    out["accepted"] = True
    out["apart"], out["rows"] = (bool(v) for v in fits_machine(layout.positions_m))
    out["as_returned"] = out["apart"] and out["rows"]
    try:
        out["in_rows"] = all(fits_machine(e3.rm.fit_to_rows(layout, graph).positions_m))
    except e3.rm.EmbeddingError:
        pass
    return out


def _lowest_state(graph, layout) -> tuple:
    """(is it free of conflicts, its size) for the atoms without drive, energies in units of the detuning."""
    n, at = graph.n, layout.positions_m
    pull = {(i, j): e3.rm.C6 / math.dist(at[i], at[j]) ** 6 / layout.delta_max for i in range(n) for j in range(i + 1, n)}
    lowest = min(range(1 << n), key=lambda m: sum(v for (i, j), v in pull.items() if m >> i & 1 and m >> j & 1) - bin(m).count("1"))
    chosen = [i for i in range(n) if lowest >> i & 1]
    return graph.is_independent(chosen), len(chosen)


def layouts() -> dict:
    rng, compared, trials = np.random.default_rng(2026), [], []   # the stream of E3, part (a) and then (c)
    while len(compared) < 24:
        points = e3.random_points(rng, 8)
        if points is None:
            continue
        spacing = min(math.dist(a, b) for i, a in enumerate(points) for b in points[i + 1:]) * float(rng.uniform(1.4, 2.4))
        graph = e3.rm.conflict_graph(e3.rm.SpacingProblem(e3.sites_from_km(points), spacing))
        if not graph.edges:
            continue
        try:
            compared.append((graph, e3.rm.embed(graph, spacing, max_atoms=e3.rm.MAX_LOCAL_ATOMS)))
        except e3.rm.EmbeddingError:
            continue
    for _ in range(2000):
        points = e3.random_points(rng, 10, box_km=60.0, d_min=4.0)
        if points is not None:
            trials.append((points, float(rng.uniform(1.0, 4.0))))
    with ProcessPoolExecutor(max_workers=pool_workers()) as pool:
        rows = list(pool.map(_layout, trials, chunksize=8))
    stored = load("e3_rydberg")
    assert len(rows) == stored["embed_failures"]["total"], "not the trials of E3"
    assert sum(not r["accepted"] for r in rows) == stored["embed_failures"]["ratio"] + stored["embed_failures"]["field"]

    def share(chosen, key):
        return sum(r[key] for r in chosen) / len(chosen)

    bins = []
    for low in np.arange(1.0, 4.0, 0.25):
        chosen = [r for r in rows if low <= r["ratio"] < low + 0.25]
        bins.append({"ratio_mid": float(low + 0.125), "layouts": len(chosen),
                     **{key: share(chosen, key) for key in ("accepted", "as_returned", "in_rows")}})
    accepted = [r for r in rows if r["accepted"]]
    states = [_lowest_state(graph, layout) for graph, layout in compared]
    largest = [len(e3.rm.exact_mis(graph)) for graph, _ in compared]
    return {
        "device_rules": {"atoms_apart_um": 4.0, "rows_apart_um": 4.0, "position_grid_um": 0.1},
        "layouts": len(rows), "accepted_by_the_mapping": len(accepted), "of_these_atoms_far_enough_apart": sum(r["apart"] for r in accepted),
        "of_these_rows_far_enough_apart": sum(r["rows"] for r in accepted), "of_these_fit_as_returned": sum(r["as_returned"] for r in accepted),
        "of_these_fit_after_the_move_to_rows": sum(r["in_rows"] for r in accepted), "by_ratio": bins,
        "comparison": {
            "instances": len(compared), "drive_at_its_limit": sum(layout.delta_max / 2.0 > e3.rm.OMEGA_MAX for _, layout in compared),
            "largest_detuning_over_drive": max(layout.delta_max / layout.omega_max for _, layout in compared),
            "lowest_state_is_a_largest_set": sum(free and size == best for (free, size), best in zip(states, largest)),
            "optimal_readouts_there": _readouts([free and size == best for (free, size), best in zip(states, largest)]),
        }}


def _readouts(good) -> dict:
    share = [row["cutoff"]["raw_optimal_fraction"] for row in load("e3_rydberg")["ablation"]]
    return {"where_it_is": mean_ci([s for s, g in zip(share, good) if g]), "where_it_is_not": mean_ci([s for s, g in zip(share, good) if not g])}


# --------------------------------------------------------------------------- controls of E12 and E35


def factors(dimension: int, most: int = 120) -> tuple:
    """a x b = dimension, a and b at most the number of strings of one spin, as close to a square as it goes."""
    a = next(k for k in range(int(math.isqrt(dimension)), 0, -1) if dimension % k == 0)
    assert dimension // a <= most, (dimension, a)
    return a, dimension // a


def _controls(args) -> dict:
    import e12_sqd_selected_ci as e12
    import e35_orbital_orientation as e35
    from pyscf.fci import cistring

    delta, bond, cpt, seed, dimension, stored = args
    if delta is None:
        angles = load("e35_orbital_orientation")["solver_orbitals"]["eq" if bond is None else str(bond)]
        problem = e35.turned(e35.problem_at(bond, 0.0), angles["occupied_pair_degrees"], angles["empty_pair_degrees"])
    else:
        problem = e35.problem_at(bond, delta)
    na = problem.nelec[0]
    lowest = e12.to_int([1] * na + [0] * (problem.norb - na))
    others = [int(s) for s in cistring.make_strings(range(problem.norb), na) if int(s) != lowest]
    order = e12.fci_marginal_order(problem)

    def random_error(a: int, b: int, two_sets: bool = False) -> float:
        errors = []
        for draw in range(e12.RANDOM_DRAWS):
            rng = np.random.default_rng(point_seed(12, int(10 * (bond or 0)), cpt, seed, draw))
            longer = [lowest] + [others[i] for i in rng.choice(len(others), size=b - 1, replace=False)]
            shorter = longer[:a] if not two_sets else [lowest] + [others[i] for i in rng.choice(len(others), size=a - 1, replace=False)]
            errors.append(e12.fixed_space_error(problem, shorter, longer)[0])
        return float(np.mean(errors))

    side = max(2, int(round(math.sqrt(dimension))))
    before = random_error(side, side)
    assert math.isclose(before, stored, rel_tol=1e-6), (delta, bond, cpt, seed, before, stored)
    a, b = factors(dimension)
    return {"strings": [a, b], "square": side * side, "random_err": random_error(a, b), "random_err_two_sets": random_error(a, b, True),
            "oracle_err": e12.fixed_space_error(problem, order[:a], order[:b])[0]}


def dimensions() -> dict:
    groups = {"E12, orbitals of the solver": (None, load("e12_sqd_selected_ci")["rows"])}
    for block in load("e35_orbital_orientation")["orientations"]:
        groups[f"E35, {block['delta_degrees']:g} degrees"] = (block["delta_degrees"], block["rows"])
    jobs = [(name, row, (delta, row["bond"], row["cpt"], row["seed"], row["platform_dim"], row["random_err"]))
            for name, (delta, rows) in groups.items() for row in rows]
    with ProcessPoolExecutor(max_workers=pool_workers()) as pool:
        found = list(pool.map(_controls, [job for _, _, job in jobs]))
    out: dict = {}
    for (name, row, _), new in zip(jobs, found):
        out.setdefault(name, []).append({"bond": row["bond"], "cpt": row["cpt"], "seed": row["seed"], "dimension": row["platform_dim"], **new,
                                         "sampled_err": row["platform_err"], "random_err_square": row["random_err"], "oracle_err_square": row["oracle_err"]})
    summary = {}
    for name, rows in out.items():
        ratios = {}
        for bond, cpt in sorted({(r["bond"] or 0.0, r["cpt"]) for r in rows}):
            chosen = [r for r in rows if (r["bond"] or 0.0, r["cpt"]) == (bond, cpt)]
            ratios[f"{'equilibrium' if not bond else f'{bond} A'}, effort {cpt}"] = {
                key: float(np.mean([r[field] for r in chosen]) / np.mean([r["sampled_err"] for r in chosen]))
                for key, field in (("random_over_sampled", "random_err"), ("random_over_sampled_two_sets", "random_err_two_sets"),
                                   ("random_over_sampled_square", "random_err_square"),
                                   ("oracle_over_sampled", "oracle_err"), ("oracle_over_sampled_square", "oracle_err_square"))}
        summary[name] = {"rows": len(rows), "rows_where_the_square_had_another_size": sum(r["square"] != r["dimension"] for r in rows),
                         "largest_difference_in_size_pct": max(100 * abs(r["square"] / r["dimension"] - 1) for r in rows),
                         "most_uneven_strings": max((r["strings"] for r in rows), key=lambda s: s[1] / s[0]), "by_setting": ratios,
                         "runs_where_random_strings_are_closer": sum(r["random_err"] < r["sampled_err"] for r in rows)}
    return {"summary": summary, "rows": out}


# --------------------------------------------------------------------------- objectives of E20


def _objectives(prices: np.ndarray, x: np.ndarray, cap: int) -> dict:
    """Cost of every selection under each method, from the table of estimators in the paper."""
    r = prices[1:] / prices[:-1] - 1
    logs, (t, n), held = np.log1p(r), r.shape, x.sum(axis=1)
    g, m, l = np.prod(1 + r, axis=0) ** (252 / t) - 1, 252 * r.mean(axis=0), 252 * logs.mean(axis=0)
    shrunk, shrunk_log = 252 * ledoit_wolf(r)[0], 252 * ledoit_wolf(logs)[0]
    sample = np.cov(r, rowvar=False)
    scale = np.sqrt(np.diag(sample))
    values, vectors = np.linalg.eigh(sample / np.outer(scale, scale))
    noise = values <= (1 + math.sqrt(n / (t - 1))) ** 2
    values[noise] = values[noise].mean()
    clean = (vectors * values) @ vectors.T
    clean /= np.sqrt(np.outer(np.diag(clean), np.diag(clean)))
    filtered = 252 * clean * np.outer(scale, scale)

    def objective(gain, risk, weight: float = 1.0) -> tuple:
        linear, pairs = -weight * gain + 0.5 * np.diag(risk), risk - np.diag(np.diag(risk))  # x'risk x / 2 on 0/1 words
        penalty = 2 * float(np.max(np.abs(linear) + 0.5 * np.abs(pairs).sum(axis=1)))
        return x @ linear + 0.5 * np.einsum("bi,ij,bj->b", x, pairs, x, optimize=True), penalty

    (qaoa, weight), (cvar, _), (bf, bf_weight) = objective(g, shrunk), objective(m, filtered), objective(l, shrunk_log, 0.5)
    off = (held - cap) ** 2
    return {"QAOA": qaoa, "CVaR-VQE": cvar, "CVaR-VQE, cap": cvar + 2.5 * off, "PCE": qaoa, "PCE, cap": qaoa + weight * off,
            "BF-DCQO": bf + bf_weight * off}


def _built(prices, x: np.ndarray, cap: int) -> dict:
    """The same from the objectives the product builds."""
    def cost(q, Q, const: float = 0.0) -> np.ndarray:
        return x @ np.asarray(q) + np.einsum("bi,ij,bj->b", x, np.triu(np.asarray(Q), 1), x, optimize=True) + const

    mean, sigma, _, _ = cvar_vqe_adapter._annualised_returns_and_cov(prices)
    logs = np.log(prices / prices.shift(1)).dropna()
    bf = portfolio_qubo(logs.mean().values * 252, ledoit_wolf_covariance(logs, annualization_factor=252.0)[0], cap, 0.5)
    out = {"QAOA": cost(*qaoa_circuit._build_qubo(prices, 0.5)[:2]), "BF-DCQO": cost(*bf[:3])}
    for label, k in (("", None), (", cap", cap)):
        out[f"CVaR-VQE{label}"] = cost(*cvar_vqe_adapter._build_markowitz_qubo(mean, sigma, risk_aversion=0.5, cardinality=k, cardinality_penalty=2.5))
        pce = object.__new__(pce_portfolio_optimizer.PCEPortfolioOptimizer)
        pce.config = SimpleNamespace(risk_aversion=0.5, cardinality=k)
        out[f"PCE{label}"] = cost(*pce.build_portfolio_qubo(prices)[:3])
    return out


def estimators() -> dict:
    largest, other = {}, []
    sizes, instances = (8, 12, 16), 10
    for n in sizes:
        x, cap = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(float), n // 3
        for instance in range(instances):
            prices = e19.make_prices(n, 1000 + 100 * (n // 4) + instance)
            own, built = _objectives(prices.to_numpy(), x, cap), _built(prices, x, cap)
            for name, cost in own.items():
                largest[name] = max(largest.get(name, 0.0), float(np.abs(cost - built[name]).max()))
                assert cost.argmin() == built[name].argmin(), (n, instance, name)
            if own["PCE, cap"].argmin() != own["CVaR-VQE, cap"].argmin():
                other.append([n, instance])
    assert max(largest.values()) < 1e-9, largest
    return {"instances": len(sizes) * instances, "largest_cost_difference_below": 1e-9, "same_optimum": True,
            "instances_where_pce_and_cvar_differ_with_a_cap": other}


PARTS = {"plans": plans, "layouts": layouts, "dimensions": dimensions, "estimators": estimators}


def main() -> None:
    chosen = [a for a in sys.argv[1:] if not a.startswith("--")] or list(PARTS)
    found = {}
    for name in chosen:
        started = time.time()
        found[name] = json.loads(json.dumps(PARTS[name](), default=float))
        print(f"{name}: {time.time() - started:.0f} s", flush=True)
    path = RESULTS / f"{NAME}.json"
    stored = json.loads(path.read_text()) if path.exists() else {}
    if "--check" in sys.argv:
        wrong = [w for name in chosen for w in e42.same(found[name], stored[name], name)]
        print("\n".join(wrong) or f"{', '.join(chosen)}: as stored")
        sys.exit(1 if wrong else 0)
    save(NAME, {"design": __doc__.split("Usage:")[0].strip(), **{name: found.get(name, stored.get(name)) for name in PARTS}})


if __name__ == "__main__":
    main()
