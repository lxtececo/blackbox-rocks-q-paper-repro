# Benchmark First: reproduction package

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24247106.svg)](https://doi.org/10.5281/zenodo.24247106)

Code, raw results and paper source for

> A. Nachtigall, *Benchmark First: Design and Empirical
> Lessons from a Vendor-Neutral Hybrid Quantum-Classical Platform*, 2027.

**Version 2.2.0** (January 2027): experiments E1 to E47 and fifteen hardware
rounds on eight devices of five vendors. For a quick way in, start with
[`paper/summary-deck.pdf`](paper/summary-deck.pdf): the paper in plain
words, section by section, on 43 slides. New since version 2.1.3: hardware
rounds 9 to 15, among them the first on devices of IonQ, IQM, Rigetti and QuEra;
protocols of quantum communication against the limits of their models; the
nitrogen experiments at four orientations of the orbitals and at equal
subspace dimension; the corrections after a review by an AI model of
another vendor; and stronger classical benchmarks for routing, pricing and the
displayed portfolio. [`CHANGES.md`](CHANGES.md) lists what changed from version to
version and keeps the record of corrections to earlier versions. Version 1.0.0
held E1 to E9 of the first version of the paper and is kept on Zenodo for the
record; later checks invalidated part of its results.

The experiments call the platform's own solver modules (`src/`), not a
separate reimplementation. Only those modules are included; the platform's
API, tenancy, billing and credential code is not part of this package.

## Contents

| Path | What |
|---|---|
| `src/core/` | The solver modules the experiments import, and nothing else of the platform: amplitude estimation, SqDRIFT and SQD, facility location with its exact MILP, the routing QUBO and its samplers, QAOA, Rydberg MIS, the portfolio methods (QAOA, CVaR-VQE, PCE, BF-DCQO) with the refinement step and the exact benchmark, and mission resource allocation (model, exact MILP, greedy baseline, QUBO, sampler with repair and fill) |
| `paper/experiments/eN_*.py` | One script per experiment (table under [Experiments](#experiments)) |
| `paper/experiments/results/*.json` | Raw results as published; each records commit and Python version; those of hardware runs also the identifiers of their jobs or tasks (see [What is stored of the hardware rounds](#what-is-stored-of-the-hardware-rounds)). Since version 2.2.0 their field names say `benchmark` where earlier versions used `referee` (for example `benchmark_agrees`); no value changed |
| `paper/experiments/results/raw/` | Raw counts of the hardware rounds from round 2 on, the circuits of rounds 3 to 10 as submitted, the native programs of round 13 as sent with the provider's figures that placed them, and the calibration snapshots stored for `e30` (it compares three of them) |
| `paper/experiments/RAW_FORMATS.md` | How to read the raw files, with an example for each kind of count that can be checked by hand |
| `paper/experiments/data/` | The simulated market data of the platform that E23 to E25 use, as fetched once |
| `paper/experiments/legacy/` | Portfolio modules of an earlier version of the platform, which E19 measured |
| `paper/main.tex`, `references.bib`, `figures/` | Paper source; `main.pdf` is the built paper: the main text, its references and the Supplementary Information in one file |
| `paper/summary-deck.pdf` | The paper in plain words: an overview, one or more slides per section, and an appendix for readers with a background in quantum computing. Built from the paper; it holds no result of its own |
| `CHANGES.md` | Release notes: what changed from version to version, and the record of corrections |
| `paper/PEER_REVIEW_2026-11-15.md` | The internal review report on the first version of the paper, which had the title "Every Quantum Run Needs a Referee" then, and how it was addressed |

## Experiments

What each script measures. The wall times are
those recorded in the stored results, on a 16-core workstation (the
portfolio experiments with 12 worker processes; set `QFPO_WORKERS`). A dash
means that the result records none. The paper reports all of them except
`e6`, `e7` and `e19`, which measured earlier versions of the code.

| Script | What it measures | Wall time | Needs |
|---|---|---|---|
| `e1_montecarlo` | Option pricing: amplitude estimation (MLAE) against classical Monte Carlo, 50 replicates, Cramér-Rao bound and coverage; bias against qubits; transpiled resources | 104 s | |
| `e2_facility` | Facility location: exact MILP (capacitated and uncapacitated), heuristic benchmark, two simulated annealers, 10 seeds, budget arm | 216 s | |
| `e3_rydberg` | Rydberg MIS: static- against untuned dynamic-radius mapping on 24 instances, sweep duration, embeddability of 2,000 instances | 80 s | |
| `e4_chemistry` | SqDRIFT + SQD on H₂, LiH, H₂O, N₂ (equilibrium and 1.8 Å), five seeds | 890 s | |
| `e5_fleet` | Routing: two presets × 10 instances × 5 seeds × 2 samplers. Run again with version 0.11.0 of the platform, whose classical construction serves every stop; the script writes that run (`e5_fleet_v0.11.0.json`) next to the first one | 161 s | |
| `e6_qaoa_control` | QAOA against a random control (first version of the paper) | 116 s | superseded by `e10` |
| `e7_chemistry_controls` | SQD against simple classical selections (first version of the paper) | 24 s | results of `e4`; superseded by `e12` |
| `e8_ibm_hardware` | Hardware round 1: MLAE, SqDRIFT on N₂ and QAOA through the platform path | hardware round 1 | `IBM_QUANTUM_TOKEN`; `--dry-run` on the simulator |
| `e8b_ibm_transpiled_cost` | MLAE circuits transpiled for `ibm_marrakesh` | - | `IBM_QUANTUM_TOKEN` (backend properties, no QPU time) |
| `e9_sqd_noise_control` | Uniform random bitstrings through the SQD call (round 1; extended by `e14`) | 194 s | results of `e8` |
| `e10_qaoa_exact` | QAOA output distribution evaluated exactly: Hamiltonian in problem units and normalised, the shipped sampler, exact-objective optimum; depth-1 landscape | 526 s | |
| `e11_rydberg_tuned_control` | Static-radius mapping against a dynamic-radius control tuned on held-out instances | 41 s | |
| `e12_sqd_selected_ci` | SqDRIFT subspaces against random strings, an FCI-weight oracle and PySCF selected CI, one solver | 917 s | |
| `e13_hardware_statistics` | Exact tests on the stored round-1 counts | - | stored counts of round 1 |
| `e14_ibm_hardware_controls` | Hardware round 2 (pre-registered): QAOA with matched nulls, amplitude-estimation depth probe, SQD on raw counts against shuffled and uniform input | hardware round 2 | `IBM_QUANTUM_TOKEN`; `--dry-run` |
| `e15_mlae_screened_qubits` | Follow-up to `e14`: depth probe on qubits screened by an in-session readout calibration | hardware | `IBM_QUANTUM_TOKEN`; `--dry-run` |
| `e16_hardware_summary` | Effective error per two-qubit gate and information-per-query bound from `e14` and `e15` | - | results of `e14`, `e15` |
| `e17_derived_statistics` | Derived numbers quoted in the text, computed from the stored results | - | stored results |
| `e18_published_calibration` | The device's published calibration at each round-2 job, per qubit, next to the readout errors the job measured | - | `IBM_QUANTUM_TOKEN` (calibration history, no QPU time) |
| `e19_portfolio` | The four portfolio methods of an earlier version of the platform against the exact optimum of their own objectives and a uniform null through the same code; not reported in the paper | 103 s | not runnable here, see below |
| `e20_portfolio_corrected` | The four portfolio methods on 30 instances: seven arms against the exact optimum and their nulls; run twice. `--tag v0.11.0` is the same evaluation with later library versions, stored under its own name | 365 s | |
| `e21_qaoa_fresh` | QAOA on 30 instances that no earlier run had touched, through the product's own seed argument | 31 s | |
| `e22_hardware_portfolio_qaoa` | Hardware round 3 (design committed before the first job): portfolio QAOA with transferred angles at 8, 12 and 16 qubits against two null bindings | hardware round 3 | `IBM_QUANTUM_TOKEN`; `--dry-run` |
| `e23_qaoa_product_data` | `e21` on the product's simulated market data | 32 s | the stored data file |
| `e24_displayed_allocation`, `e24_posthoc` | The product's executor on the instances of `e23`: what is displayed for the QAOA selection, its null, every asset, the exact optimum and uniform selections | 78 s | not runnable here, see below |
| `e25_qaoa_initial_angles` | The start of the portfolio QAOA's training against the opposite assignment of its two ramps, on the instances and seeds of `e21` and `e23` | 74 s | results of `e21` and `e23` |
| `e26_hardware_qaoa_replication` | Hardware round 4 (plan and device rule committed before the job): the three bindings of `e14`'s QAOA experiment on a second device, with a readout calibration in the job | hardware round 4 | `IBM_QUANTUM_TOKEN`; `--dry-run` |
| `e27_hardware_amplitude_estimation` | Hardware round 5 (criterion committed before the first job): amplitude estimation at 2,450 oracle queries on three screened 3-qubit sets against ideal unamplified sampling | hardware round 5 | `IBM_QUANTUM_TOKEN`; `--dry-run` |
| `e28_hardware_qaoa_device_training` | Hardware round 6 (plan committed before the first job, amended once before any training job): the product's hardware path for portfolio QAOA, training of ten 8-asset instances on the device, and one evaluation job with the start, the device-trained and the transferred angles and two nulls | hardware round 6 | `IBM_QUANTUM_TOKEN`; `--dry-run` |
| `e29_hardware_sqd_active_space` | Hardware round 7 (plan committed before the first job): the product's SqDRIFT pipeline for N₂ in a 24-qubit active space on the device, against strings drawn from the samples' marginals, uniform bits and noiseless samples of the same circuits | hardware round 7 | `IBM_QUANTUM_TOKEN`; `--dry-run` |
| `e30_hardware_calibration_staleness` | Hardware round 8 (plan committed before the first snapshot, amended once before any job): one QAOA circuit placed with the calibration data the device reports at submission and with data hours and days old, in one job with a null | hardware round 8 | `IBM_QUANTUM_TOKEN`; `--dry-run`; `--plan` runs offline |
| `e31_mission_allocation` | Mission resource allocation (plan committed before the evaluation run): 64 annealed reads against 64 and 1,024 uniform bitstrings through the product's repair and fill, the greedy baseline and the exact optimum on 60 generated instances and the four built-in scenarios; QAOA at depth 1 and 2 against uniform bitstrings, evaluated exactly on 40 small instances | 853 s | |
| `e32_mission_equal_time` | Mission resource allocation at equal time (plan committed before the evaluation run): the annealed arm against uniform bitstrings given its time, half of it and twice it, on 60 further instances; the time of the exact solver; 15 larger instances, described only | 4,893 s | its times depend on the machine, see below |
| `e33_hardware_portfolio_depth` | Hardware round 9 (plan and device rule committed before the training and the first job, amended once before any count was fetched): portfolio QAOA with one layer and with two at 8, 12, 16, 20 and 24 assets on a second device, five trained and two null bindings per circuit, against the exact optimum and the exact state of every binding | hardware round 9 | `IBM_QUANTUM_TOKEN`; `--dry-run` and `--plan` run offline on the stored angles |
| `e34_hardware_portfolio_depth_replication` | Hardware round 10 (plan and replication criteria committed before the first job): the circuits and bindings of `e33` on another device, analysed by the functions of `e33`; the summary holds the values of round 9 next to those of this round | hardware round 10 | `IBM_QUANTUM_TOKEN`; `--plan` runs offline on the stored angles |
| `e36_hardware_lucj_active_space` | Hardware round 11 (plan and device rule committed before the first job): the platform's LUCJ circuit and the SqDRIFT circuits of round 7 for N₂ in the 24-qubit active space, in the orbitals the platform fixes, on the device, against strings drawn from the samples' marginals, uniform bits and exact or noiseless samples of the same circuits; every error with its subspace dimension and the error of a selected CI of that dimension | hardware round 11 | `IBM_QUANTUM_TOKEN`; `--plan`, `--simulate` and `--dry-run` run offline |
| `hardware_jobs` | Used by `e26` to `e30`, `e33`, `e34` and `e36`: the record of submitted jobs, write-once archives of raw counts, the estimate of QPU seconds | - | |
| `e37_ionq_matched_null` | Hardware round 12 (plan and its amendments committed before the first task): the circuit of rounds 2A and 4 in the native gates of two trapped-ion devices, the trained binding against the null with the mixer off; step 0, a simulation of gate and readout errors that states the share to expect and the chance that the planned test rejects; a cross-check of the program on the vendor's hosted simulator | step 0: about 40 s on 16 cores | `--step0` runs here and uses the devices' published figures stored with the result; `--vendor-sim` needs the vendor's software kit and a key of its service; `--plan`, `--dry-run` and a device run need the platform's session module (see below) |
| `braket_jobs` | Used by `e37`, `e39`, `e40` and `e41`: the spending limit per device with its ledger, the record of planned and sent tasks, write-once archives of raw counts, a local stand-in for dry runs | - | |
| `e39_braket_matched_null` | Hardware round 13 (plan committed before the first task; amended twice: after the calibration tasks of the second device had failed the check, and before a screen of its qubits was sent): the three bindings of rounds 2A and 4 in the native gates of two superconducting devices of further vendors, IQM Garnet and Rigetti Cepheus-1-108Q, placed and routed from the figures the service lists; two calibration tasks must pass a check before the main tasks are sent | hardware round 13 | `--plan`, `--dry-run` and a device run need the platform's session module (see below); the results of the three dry runs are included |
| `braket_device_survey` | What the cloud provider listed on 29 December 2026 for the seven devices of the platform's table: kind, size, connections, native gates, shot limits, price, windows, state, and the provider's own fidelity figures in summary. It sends no task, and nothing in it is measured by us | - | without an argument it prints the stored survey; `--read` needs the platform's session module |
| `ibm_access_record` | The access under which the IBM rounds ran (plan, allocation of QPU time, seconds used, period; no identifier of the account) as the service returned it on 29 December 2026, and IBM's list prices of that day, typed in from IBM's page of access plans. It sends no job | - | without an argument it prints the stored record; `--read` needs `IBM_QUANTUM_TOKEN` |
| `e40_aquila_site_selection` | Hardware round 15, which was the planned experiment P4 (plan committed before any task): the 24 held-out instances of `e11` in two mappings on a neutral-atom device, in layouts in rows that the device can hold; three calibration tasks had to pass before the main tasks | hardware round 15 | `--analyse` reads the archived counts; `--plan` runs offline; `--dry-run` and a device run need the platform's session module (see below) |
| `e41_protocol_limits` | Hardware round 14 (plan committed before the first job): a Bell test, teleportation, chains of entangled pairs, a key exchange with an eavesdropper and order finding for 15, each with its control in the same program, on devices of IBM, IQM and Rigetti; a test for each protocol and job | hardware round 14 | `--analyse` reads the archived counts; a device run needs an account |
| `e42_corrected_statistics` | Statistics after the review of December 2026, from stored results only: budgets of `e2` against the same seeds, tests of `e31` and `e32` with the generator seed as the unit, answers before repair, the display of `e24` at three precisions, intervals of differences that no test resolved, the chance and price of a pass of the Bell test of `e41`, results whose commit lacks their script | 10 s | stored results; `--check` |
| `e43_checks_with_a_run` | Checks after the same review that need a run: the rules of every repaired plan of `e2` and random words in the place of its annealers, the layouts of `e3` under the rules of the machine, random and oracle strings of `e12` and `e35` with exactly the size of the sampled space, the objectives of the four portfolio methods computed from their definitions in the paper | 660 s | `--check` runs it again and compares |
| `e44_fleet_specialist` | Routing against PyVRP, an open-source solver for routing with time windows (written after `e5`): the best plan known for its 20 instances and the cost of every method above it; each annealing run of `e5` once more, and PyVRP for as long as it took; 40 instances of 8 stops against a complete search | 436 s | results of `e5`; the part with equal time depends on the machine |
| `e45_portfolio_continuous` | The displayed weights of `e24` against a continuous solver (written after `e24`): the lowest objective within the limits that the product's weighting step applies, and the highest return at the risk of the displayed portfolio. Each portfolio is tested against the limits first, gaps keep their sign, and the script stops when a portfolio is better than the best one | 4 s | results of `e24` |
| `e46_pricing_targets` | Option pricing against both targets, the price on the grid and the exact price (written after `e1`): the errors of `e1`, randomized quasi-Monte Carlo and the exact sum over the grid | 5 s | results of `e1` |
| `e47_fleet_null` | Routing with random words in the place of the annealer (written after `e5` and `e44`): each of the 200 annealing runs of `e5` again, next to it, on the same groups of stops, a plan from as many random words as the annealer reads or sweeps, and the cheapest of the random plans that are finished within its time. The result holds a fingerprint of every QUBO, and the time and cost of every plan | 165 s on 8 cores | results of `e5` and `e44`; the part with equal time depends on the machine |
| `e38_equal_dimension` | Hardware rounds 7 and 11 at equal subspace dimension (plan committed before the stored device samples were read again; amended once, before any comparison was seen): every input of both rounds held to 25 to 300 strings of each spin by the limit of the diagonalization software, five seeds per group, sign tests over the ten groups. It compares nothing unless the 140 runs without a limit return the stored energies of both rounds, and it refuses to run with other versions of numpy, scipy and pyscf than this archive pins | 5,707 s on 16 cores | results and raw counts of `e29` and `e36`; `--plan`; `--dry-run [--quick]` uses a stand-in for the device |
| `e38_stored_runs` | The 140 runs of rounds 7 and 11 without a limit, made again with the versions of the numerical libraries that are installed and compared one by one with the stored runs, next to the two rounds' tests on the stored and on the new runs. With the versions this archive pins all 140 return the stored energies exactly | 868 and 904 s on 16 cores, next to another run | results and raw counts of `e29` and `e36`; `--trial` runs one group and writes nothing |
| `e35_orbital_orientation` | The comparison of `e12` on N₂ at three further orientations of its two pairs of degenerate orbitals (plan committed before the evaluation run); the stored result of `e12` is the fourth | 1,909 s | results of `e12`; `--check` runs the assertions only and prints the orientation the solver returns on your machine |
| `portfolio_tables` | Generates the rows of nine tables of the paper from the stored results | - | stored results; `--check` compares its rows with `paper/main.tex` |
| `mission_tables` | The same for the paper's three mission tables | - | stored results; `--check` |
| `chemistry_tables` | The same for the two tables of `e35`, the two of `e36` and the three of `e38` | - | stored results; `--check` |
| `hardware_ion_tables` | The same for the table of hardware round 12 (`e37`), and a check that the paper's section on the round holds every figure it quotes from the result, from its raw archive and from rounds 2A and 4 | - | stored results; `--check` |
| `hardware_device_tables` | The same for the table of hardware round 13 (`e39`), for the table that sets the devices of rounds 2A, 4, 12 and 13 side by side and for the table of the surveyed devices; it computes the lean of the nulls of round 13 from its raw counts and the list price of one design of 30,000 shots on every device (for IBM from the QPU time of the job of round 4 and IBM's list price of a second), and checks every figure that the paper quotes on the round and on the comparison of the devices | - | stored results; `--check` |
| `device_overview` | Generates the table that compares all eight devices of the hardware rounds from the stored results and the raw counts, and checks every total of rounds, devices, vendors, jobs, seconds and dollars that the paper states | - | stored results and raw counts; `--check` |
| `hardware_figures` | Draws the diagram of hardware rounds 9 to 11 from the stored results of `e33`, `e34` and `e36`, and writes the drawn numbers next to it | - | stored results; `--check` fails if they no longer give those numbers |
| `experiment_figures` | Draws nine diagrams of single experiments from stored results: the portfolio methods against their nulls (`e20`), mission resource allocation by size (`e31`, `e32`), the three bindings of hardware rounds 2A and 4 (`e14`, `e26`), round 8 with its placements chosen from old calibration data (`e30`), the two ratios of the orientation experiment (`e35`, `e12`), rounds 7 and 11 at equal subspace dimension (`e38`), the step-0 simulation of round 12 (`e37`), round 12 with its counts per task and the share that the devices of rounds 2A, 4 and 12 kept (`e37`, `e14`, `e26`), the circuit of round 2A on the devices of rounds 2A, 4, 12 and 13 (`e14`, `e26`, `e37`, `e39`); writes the drawn numbers next to them | - | stored results; `--check` fails if they no longer give those numbers |
| `protocol_tables` | The same for the four tables, the figure and the quoted numbers of round 14 (`e41`) | - | results of `e41` and `e42`; `--check` |
| `site_tables` | The same for the three tables, the figure and the quoted numbers of round 15 (`e40`) | - | result of `e40`; `--check` |
| `benchmark_tables` | The same for the four tables, the two figures and the quoted numbers of `e44` to `e47` | - | their results; `--check` |
| `raw_examples` | Counts the examples of `RAW_FORMATS.md` from the raw files and compares them with the page and with the results | - | raw files; `--check` |
| `provenance_tables` | The same for the table of results whose recorded commit does not hold their script | - | result of `e42`; `--check` |
| `further_figures` | Draws the diagrams of `e1`, `e2`, `e5`, `e22`, `e27` and `e28` from stored results and stores the numbers they show | - | stored results; `--check` |
| `overview_tables` | Checks that every number of the two short tables of the main text stands in the overview tables | - | `paper/main.tex`; `--check` |
| `readability_report` | Long sentences and paragraphs of the main text | - | `paper/main.tex`; `--check` |
| `planned_p4_plan` | The figures the paper quotes from the plan of `e40` | - | the plan file of `e40`; `--check` |
| `planned_p2_power` | For the plan of hardware round 12: from the counts of round 4, the chance that the planned test rejects with 2,400 shots, and the values of the step-0 simulation and of the cross-check of `e37` that the paper quotes; reads no device result and sends no job | - | `--check` compares its values with `paper/main.tex` |

## What can be repeated, and how

Every script was imported in the container of this package, without a network
and without an account. In January 2027 the experiments on simulators and the
analyses of the device runs were repeated there. The table gives the outcome.

| Kind | Scripts | What you get |
|---|---|---|
| New run, the same numbers | `e1` to `e5`, `e10`, `e11`, `e20`, `e21`, `e23`, `e25`, `e31`, `e38_equal_dimension`, `e43`, `e45`, `e46`, the parts `plans` and `exact` of `e44`, and the annealed plans and the arm with an equal number of words of `e47` | The experiment runs again from its seeds. Every stored number came back exactly |
| New run, the same to 1e-9 Hartree | `e12`, `e35` | An iterative solver stops at its own threshold. No figure of the paper changes |
| New run, other numbers | `e9`, `e32`, `equal_time` of `e44`, the arm at equal time of `e47` | `e9` did not fix the number of threads when it was stored, and its orbitals were turned in another way (see the notes below); today it gives one and the same answer, with a mean error of 0.11, 0.001 and 0.004 mHa where 0.15, 0.001 and 0.011 are stored. The paper quotes the control of `e14` instead. `e32` and these parts of `e44` and `e47` give both methods the same time, and their times are those of the machine |
| Counts analysed again | `e22`, `e26`, `e27`, `e28`, `e30`, `e33`, `e34`, `e37`, `e39`, `e40`, `e41` with `--analyse` | A device run cannot be repeated exactly, but its counts are here. Move the stored result away first: the scripts write a result only where there is none. Every stored number came back; the record adds that the script changed since the jobs were sent, where its texts did |
| Counts analysed again through another script | `e29`, `e36` | `e38_stored_runs` repeats all their diagonalizations. All 140 returned the stored energy |
| Stored record of a device run | `e8`, `e14`, `e15` | Results; for `e14` and `e15` also job identifiers and raw counts, for `e8` seven of ten identifiers and no counts. These scripts analyse a job only when they fetch it, which needs the account that sent it; `e13`, `e16`, `e17` and `e42` read what is stored |
| Derived from stored results | `e13`, `e16`, `e17`, `e42`, and every script named `..._tables` or `..._figures` | The numbers, tables and figures of the paper. One part of `e42`, the results whose commit lacks their script, reads the history of the platform's repository; here `e42` keeps that part as it is stored |
| Record of an outside service | `e8b`, `e18`, `braket_device_survey`, `ibm_access_record` | What the provider stated on that day |
| Superseded | `e6`, `e7` | First version of the paper. They run, and give other numbers: the QAOA code has changed since `e6`, and `e7` did not fix the number of threads |
| Not runnable here | `e19`, `e24`, `e24_posthoc` | See [below](#what-cannot-be-re-run-from-this-package) |

"Every stored number" means the scientific fields. These fields describe a run
and differ from one to the next:

- `provenance` (commit, machine, versions) and the times: `wall_s`,
  `mean_wall_s`, `seconds`, `anneal_seconds`, `stages_seconds` and
  `block_seconds`;
- in `e44` the part `equal_time`, apart from the annealed plans in it;
- in `e32` the number of random bitstrings and everything computed from them;
- in `e47` the block `same_time`, `finished_at`, `costs` after the first entry,
  `finished_in_time`, `winning_pass` and the summaries of these. A repeat has to
  return `annealed`, `same_number`, `words`, `qubos` and `as_stored`.

## What is stored of the hardware rounds

| Round | Script | Job or task identifiers | Raw counts |
|---|---|---|---|
| 1 | `e8` | 7 of 10: four of pricing, three of chemistry. The three QAOA jobs have only their scores and their device | none |
| 2 | `e14`, `e15` | all | all |
| 3 to 5 | `e22`, `e26`, `e27` | all | all |
| 6 | `e28` | all | those of the evaluation job. The probes and the training jobs return expectation values, which are stored in their place |
| 7 to 11 | `e29`, `e30`, `e33`, `e34`, `e36` | all | all |
| 12 to 15 | `e37`, `e39`, `e41`, `e40` | all | all |

An analysis from stored counts needs no account and no network.

## What cannot be re-run from this package

- **`e19_portfolio`** measured the four portfolio methods of an earlier
  version of the platform. `src/` holds the current modules, and the
  script does not run against them. The seven modules it measured are under
  `paper/experiments/legacy/portfolio_as_shipped_f8d99e6b/`, byte for byte,
  for reading; they did not change between the commit the result records and
  that one. The stored result is the record of the run; the paper no longer
  reports it, and `CHANGES.md` describes what it found. `e20`, `e21`, `e23` and
  `e25` measure the current modules and run here.
- **`e24_displayed_allocation` and `e24_posthoc`** call the platform's result
  assembly (the executor that turns a selection into the displayed
  portfolio). That code is not part of this package. The two scripts, their
  inputs and their raw results are included; the scripts do not run here.
- **Device runs of `e37`, `e39`, `e40` and `e41`, `braket_device_survey`
  and `braket_jobs`** call the platform's module that opens a session with a
  cloud provider. That module handles credentials and stays out of this
  package; the prices and the limit of a job are in
  `src/core/braket_prices.py`. The step-0 simulation runs here (`--step0`, with the
  devices' published figures taken from the stored result), and so do the
  analyses of the archived counts of rounds 12 to 15 and the checks of the
  numbers (`planned_p2_power --check`, `hardware_ion_tables --check`,
  `hardware_device_tables --check`, `experiment_figures --check`). The plan
  modes, the dry runs, a new read of the survey and a device run do not;
  the results of the dry runs and of the cross-check on
  the vendor's simulator are included. Who wants to run on a device uses
  the platform with a credential of his own for the provider.
- **A new run on an IBM device** (rounds 1 to 11, and the IBM part of round 14)
  needs an IBM Quantum account and QPU time, and a device is not the same on
  another day. Their scripts, apart from `e34`, have a `--dry-run`, which runs the
  same analysis on a simulator without an account; `e34` repeats the design of
  `e33`.
- **`e32_mission_equal_time`** runs here, but it compares methods at equal
  time, and its times are those of the workstation it ran on. A re-run
  measures other times and therefore gives the random arm other numbers of
  bitstrings; its stored result is the record of the run the paper reports.

One substitution was made in two copied files: the address of the development
gateway from which the simulated market data were fetched is replaced by
`https://dev-gateway.invalid` in
`paper/experiments/results/e23_qaoa_product_data.json` and
`paper/experiments/data/e23_simulated_market.json`. No number is affected.

## Run

Docker (recommended, pinned environment):

```bash
docker build -t qfpo-repro .
docker run --rm -v "$PWD/paper/experiments/results:/home/repro/benchmark-first/paper/experiments/results" qfpo-repro e21_qaoa_fresh
docker run --rm qfpo-repro all          # every simulator experiment
```

Local Python 3.12:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./run.sh e1_montecarlo                   # or: ./run.sh all
```

`./run.sh all` runs the simulator experiments. `./run.sh analyses` runs the
scripts that only read stored results. Hardware scripts are never part of
either: name them. With `--analyse` they read the stored counts and need no
account; a new run on an IBM device needs `IBM_QUANTUM_TOKEN`.

## Reproducibility notes

- Seeds are fixed in every script. The scripts of the experiments on
  simulators pin the numerical libraries to one thread per process, except
  `e3_rydberg` (paper, Section 7). `e6`, `e7`, `e8` and `e9` do not either.
- The versions of the libraries matter as well. `requirements.txt` pins
  them. With numpy 2.4.1, scipy 1.17.0 and pyscf 2.14.0 the 140 runs of
  hardware rounds 7 and 11 return their stored energies bit for bit; with
  numpy 2.4.6, scipy 1.17.1 and pyscf 2.15.1 nine of them return another
  energy, by 0.09 to 7.0 mHa and in one run of four determinants by 47 mHa
  (`e38_stored_runs`, paper Section S9.14). `e38_equal_dimension` therefore
  refuses to run with other versions. The quick dry run of its design
  phase was made with the later versions; it is not part of this archive,
  and its figures stand in the header of the script.
- The nitrogen experiments (`e4`, `e7`, `e9`, `e12`, and the analyses of
  `e8`, `e14` and `e29`) take the orbitals as the mean-field solver returns
  them. Nitrogen has pairs of orbitals of equal energy, and how a pair is
  turned is then set by rounding. With one thread it was the same in every
  run on the workstation of the paper, and the first run of `e12` returned
  its stored value bit for bit on 28 December 2026. On another processor or
  with other numerical libraries it can differ, and with it every nitrogen
  number. `./run.sh e35_orbital_orientation --check` prints the angle on
  your machine; the paper's is 32.1 degrees at equilibrium and 33.0 at
  1.8 Angstrom. `e35` measures how far the numbers move with that angle.
- `e20` to `e23`, `e25`, `e31`, `e32` and the hardware scripts from `e26` on
  stop when the code they load differs from the
  committed state of a git checkout. In an archive download, which is no git
  checkout, they print a notice and run; the result then records the commit as
  unknown.
- `e25_qaoa_initial_angles` reports how many of its runs return the stored
  results of `e21` and `e23` exactly. In the platform repository that was 300
  of 300.
- Who recounts `e3`, `e11` or `e40` from the stored points: the platform puts
  the points of an instance on a map and measures distances in a flat
  projection around their centre. That shrinks one axis by at most 0.6%, and in
  one of the 24 instances of `e40` it makes one more pair a conflict than the
  plain distance of the points does. The plan file of `e40` holds the list of
  conflicts that the experiment used.
- Hardware results depend on the device on that day. The counts of rounds 2 to 15
  are in this archive, so nothing has to be fetched from a provider to repeat an
  analysis.
- Re-running a script overwrites its JSON in `paper/experiments/results/`.
  Compare against the published version with `git diff`.

## Licence and citation

Code: Apache-2.0 (`LICENSE`). Paper, figures, results and the summary deck:
CC-BY-4.0 (`LICENSE-CC-BY-4.0`). The BLACKBOX.ROCKS logo and wordmark on
the cover of the deck are not part of the licensed material. Cite via
`CITATION.cff` or the Zenodo DOI:
[10.5281/zenodo.24247106](https://doi.org/10.5281/zenodo.24247106) (all
versions; it resolves to the latest, and its page lists the DOI of each
version). This is version 2.2.0,
[10.5281/zenodo.25871398](https://doi.org/10.5281/zenodo.25871398). Version 2.1.3,
[10.5281/zenodo.24837098](https://doi.org/10.5281/zenodo.24837098), holds
experiments E1 to E32 and eight hardware rounds, with the paper under its
earlier title. Version 2.1.2,
[10.5281/zenodo.24729597](https://doi.org/10.5281/zenodo.24729597), holds
the same code and results; its copy of the paper lacks the statement of
competing interests. Version 2.1.1,
[10.5281/zenodo.24569405](https://doi.org/10.5281/zenodo.24569405), holds
the same code and results, with the paper in its earlier arrangement, which
has no Supplementary Information. Version 2.1.0,
[10.5281/zenodo.24566863](https://doi.org/10.5281/zenodo.24566863), holds
the same without the summary deck. Version 2.0.1,
[10.5281/zenodo.24368162](https://doi.org/10.5281/zenodo.24368162), holds
experiments E1 to E25, three hardware rounds and the paper as it stood on
19 November 2026. Version 2.0.0,
[10.5281/zenodo.24347819](https://doi.org/10.5281/zenodo.24347819), holds the
same code, results and figures as 2.0.1; its copy of the paper has an
earlier wording of two passages. Version 1.0.0,
[10.5281/zenodo.24247107](https://doi.org/10.5281/zenodo.24247107), holds the
results of the first version of the paper, including those that
[`CHANGES.md`](CHANGES.md) lists as corrected; it is kept for the record.
