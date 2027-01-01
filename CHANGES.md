# Release notes

What changed from version to version of this archive, and the record of
corrections. The paper reports the platform as it is and the experiments run
on that code. Where an earlier version of the paper or of this archive
reported a result that a later check invalidated, the correction is listed
here, under [Corrections](#corrections). Every version stays on Zenodo.

## Version 2.2.0 (January 2027)

Seven more hardware rounds, 9 to 15. The twelfth ran on a trapped-ion device,
the thirteenth on superconducting devices of two further vendors, with a
comparison of the devices. The fourteenth holds chips against the limits of
quantum communication, and the fifteenth ran site selection on a neutral-atom
machine. One table compares all eight devices. Three experiments use stronger
classical benchmarks for routing, for the displayed portfolio and for option
pricing, and one gives routing the control it lacked. An experiment turns the nitrogen orbitals, and one compares the
inputs of rounds 7 and 11 at equal subspace dimension. The paper has a new
title, a new term and a text that is easier to read.

The stored results of E1 to E32 are unchanged, apart from the names of fields
(see below). The derived figures (`e17`) were computed again. E5, E20 and E24
were run again with version 0.11.0 of the platform, and both runs are in this
archive. Some statements of version 2.1.3 of the paper are corrected after a
review; the first entry lists them.

- Review of 31 December 2026. An AI model of another vendor reviewed the
  platform, the experiments, the paper and the deck, and wrote 106
  findings. Each critical and each major one was repeated with calculations
  of its own before anything was changed. Two new scripts hold what the
  stored results had not given: `e42_corrected_statistics` reads stored
  results only, `e43_checks_with_a_run` runs the platform's modules. Both
  have `--check`. No stored result was changed; where an experiment was run
  again, both results are here. What changed in the paper:
  - Facility location (`e2`). One of the 100 repaired plans gives a site 10
    units more than it holds: seed 6 of the first annealer on the largest
    instance. Over the nine valid plans that annealer is 3.27% above the
    optimum (before: 3.50% over ten). Uniformly random words in the place
    of the annealer, with the same repair and local search, were not shown
    to end at higher costs. More annealing is now compared with the same
    seed at the default budget.
  - Vehicle routing (`e5`). The classical construction could leave a stop
    out while a truck stood idle. It is corrected, and the experiment was
    run again (`e5_fleet_v0.11.0.json`); the first result is kept. The
    construction now serves every stop. With 90 stops the annealed plans
    leave 4.9 and 4.6 stops out on average and are 10% and 12% longer for
    each stop they serve; with 120 stops they are 60% and 51% longer.
  - Displayed portfolio (`e24`). In 138 of 150 runs no weight differs from
    that of the classical steps alone by more than 0.05 percentage points;
    in 128 of them the two look identical at the printed precision. The
    paper had called all 138 the same portfolio. `e24` was run again with
    version 0.11.0 of the platform and gives the same weights.
  - Portfolio methods (`e20`). CVaR-VQE without a cap on the assets is a
    second arm that beats its null; it was measured on one set of
    instances. The paper had named QAOA only. `e20` was run again with
    later library versions: single runs differ, no decision of the main
    table does (`e20_portfolio_corrected_v0.11.0.json`).
  - Molecular energy (`e12`, `e35`). The random strings filled a square
    close to the size of the sampled space. With exactly its size
    (`e43`) the factor is 7 to 120. This part of `e43` ran with the library
    versions that this archive pins, as `e12` and `e35` did; with later
    versions two of its 200 random subspaces have another energy.
  - Site selection (`e3`). 1,210 of 2,000 instances fit the rule of the
    mapping. None of the layouts fits the machine as returned, because it
    holds atoms in rows; 1,206 fit after the atoms are moved to rows. In 6
    of 24 instances the state of lowest energy is not a largest set.
  - Mission allocation (`e31`, `e32`). The sizes of one generator seed share
    data. Tests with the seed as the unit stand next to the planned ones as
    a check that was not planned.
  - Wording. A test that did not reject is reported as "not shown", with
    the interval of the difference, and no longer as equal. The rule of a
    benchmark next to every result is called a design rule, and the methods
    without one are named.
- Package. Seventeen scripts could not be imported from the first builds of
  this version, because the prices of the devices stood in the module that
  reads credentials, which is left out. They are in `src/core/braket_prices.py`
  now, and the builder refuses a module that cannot load. Every script was
  imported in the container of this archive, without a network. The stored
  counts of rounds 3 to 6, 8 to 10 and 12 to 15 were analysed again there,
  and the experiments on simulators were repeated: the table "What can be
  repeated, and how" of the README gives the outcome. Two statements on
  repeats were corrected: `e6`, `e7`, `e8` and `e9` do not fix the number of
  threads, and a new run of `e9` gives other numbers than its stored one.
  `RAW_FORMATS.md` is new: it shows how to read the raw files, with examples
  to count by hand.
- Results written from 2027 on name the versions of their libraries and the
  Python files that no commit holds.
- Stronger classical benchmarks (`e44_fleet_specialist`,
  `e45_portfolio_continuous`, `e46_pricing_targets`, 1 January 2027, classical
  calculation only). The review had proposed them. All three were written after
  the results they refer to were known, and none of their comparisons is a
  planned test.
  - Routing. PyVRP, an open-source solver for routing with time windows, plans
    the instances of `e5` under the same rules and for the same cost. Against the
    best plan known, its plans cost 0.2% more with 90 stops and 0.1% more with
    120, those of the platform's construction 24% and 6%, and the annealed plans
    83% to 85% and 46% to 53%. With as much time as each annealing run took,
    PyVRP found a cheaper plan in 200 of 200 cases. On 40 instances of 8 stops it
    reached the optimum of a complete search in all 200 runs. The paper had
    compared annealing with the construction only and had named this comparison
    as missing.
  - Displayed portfolio. In 140 of 150 QAOA runs of `e24` no portfolio within
    the limits of the product has a higher return at the same risk; with a
    random selection that holds in 132 runs, without any selection on all 30
    instances.
  - Option pricing. An error of 0.03 against the exact price takes 21,132 oracle
    queries with amplitude estimation, 122,162 antithetic paths and 328 points of
    quasi-Monte Carlo. The gain of amplitude estimation that the paper reports is
    one over sampling.
  The abstract, the two tables at a glance, Table S1, the summary of findings,
  Sections 8.1, 8.5 and 8.6, the discussion and the conclusion state these
  results. New files: the three scripts and their results, and
  `benchmark_tables.py`, which generates the tables and figures. `requirements.txt`
  pins PyVRP 0.14.1.
- The control of routing (`e47_fleet_null`, 1 January 2027, classical calculation
  only). Routing was the one workload without a control. The script makes the 200
  annealed plans of `e5` again, each comes back as stored, and next to each it
  makes plans from random words in the place of the annealer, with every other
  step and the groups of stops unchanged. With 90 stops the annealed plans cost 7%
  and 4% more than the random ones at an equal number of words, and 4% and 14%
  more at equal time; three of these four intervals contain zero. With 120 stops
  they cost 11% and 13% less at an equal number, and 11% and 8% less at equal
  time. It was written after the results of `e5` and
  `e44` were known and describes only. The abstract, Tables 1, S1 and S22, the
  summary of findings, Sections 8.6, 9.3 and S6, the limitations and the
  conclusion state it.
- Check before the release. On 1 January 2027 a model of the same vendor checked the
  corrected version and named 16 more points. Each was repeated with own
  calculations and is corrected here:
  - `e45` had used a limit that the product does not apply, a Herfindahl index of
    0.33 instead of 0.3342, and had set gaps below zero to zero. 120 of the 150
    portfolios of QAOA lie above 0.33. The script now takes the limits from the
    code of the product, tests every portfolio first and stops when one is better
    than the best. The counts fell from 145 to 140, and the largest gap rose
    from 0.11 to 0.33 points a year.
  - `e47` had counted a random plan that was started in time and finished late, and
    had drawn new groups of stops for the random plans. Both arms now answer the
    same first QUBO, and only finished plans count.
  - The paper states for mission planning at equal time that the sizes differ: the
    annealed reads were ahead with 12 and 14 assets, the random bitstrings with
    fewer. It names for which runs of the product a comparison exists, what this
    archive holds of round 1, and how the 65 test functions of the named methods
    are counted.
  - Table 7 names the circuit with the most two-qubit gates that was ahead of a null.
  The results of `e45` and `e47` from before that check were never released.
- All devices in one table. Table 7 compares the eight devices of the fifteen
  rounds: kind, size, listed fidelity, rounds, jobs, shots, QPU time, list price
  and what came back. `device_overview.py` generates it from the stored results
  and the raw counts, and checks every total of rounds, devices, vendors, jobs,
  seconds and dollars that the paper states. The table of the one 18-qubit
  circuit on five devices is Table S52.

- The orientation of the nitrogen orbitals (`e35_orbital_orientation`, 28
  December 2026, simulator). A condition that earlier versions did not
  state: restricted Hartree-Fock leaves the two pairs of pi orbitals of N2
  free to turn about the bond axis, and every N2 experiment took the
  orbitals as the solver returned them. With one thread that is one
  orientation, 32.1 degrees between the pairs at equilibrium and 33.0 at
  1.8 Angstrom. The energies do not depend on it; the integrals, the
  circuits and every subspace energy do. `e35` repeats `e12` with nothing
  changed but the orbitals, at 0, 22.5 and 45 degrees; the plan with its
  four read-outs was committed before the run. What it found: the pipeline
  is more accurate than random strings and less accurate than selected CI
  in every run at every orientation, as in `e12`; the factors are 7 to 120
  (with random strings of exactly the same size, `e43`) and 3 to 52 over
  the four orientations (`e12` alone: 14 to 90 and 6 to 41; with the first
  control, 14 to 80); the error of the pipeline itself changes by a factor of 2.2 to 4.3.
  The abstract, Table S1, the summary of findings, Section 8.2 and the
  conclusion now give the ranges over the four orientations; Section S2
  has the paragraph and Tables S9 and S10. New files: the script, its
  result and `chemistry_tables.py`, which generates and checks the two
  tables.
- Code for it. `e12_sqd_selected_ci.py` is split into functions of the
  problem, which `e35` calls; its `main()` makes the same calls in the
  same order, and the scoring functions return the stored summary from the
  stored rows. `build_problem` in `src/core/optimizers/chemistry` has a new
  option, `fix_gauge`, which gives the orientation of 0 degrees on every
  machine (the platform uses it from version 0.9.1); without the option it
  returns what it returned before, and the experiments up to E34 call it
  without. `lucj.py` in the same directory is the second circuit family of
  the platform; hardware round 11 (`e36`) uses it.

- Hardware round 9 (`e33_hardware_portfolio_depth`, 26 December 2026, on
  `ibm_kingston`). The portfolio circuit of round 3 with one layer and with
  two at 8, 12, 16, 20 and 24 assets: ten instances per size, five trained
  and two null bindings per circuit, 4,000 shots per binding, five jobs,
  869 s of QPU time. The plan, with the rule that chose the device, was
  committed before the angles were trained and before the first job. The
  paper reports the round in Section S9.11 with Tables S40 and S41, in the
  overview of the hardware rounds and in the finding of Section 8.9. New
  files: the script; `results/e33_trained.json` with the trained angles and
  the exact values of every binding; four dry runs; `e33_submission.json`;
  one result file per job; `e33_summary.json`; and under `results/raw` the
  circuits as submitted and the raw counts of the five jobs.
- Amendment of round 9. The plan was amended once, after the jobs of 8, 12
  and 16 assets had run and before any count of the round was fetched. The
  service did not take the job of 20 assets: the global phase of a
  transpiled circuit is a symbolic expression in its angles, and for the
  circuits with two layers at 20 and 24 assets it is longer than the
  circuit format of the service allows. From that job on the script sets
  the global phase to zero, which changes no measurement probability. The
  amendment stands in the plan at the head of the script. The script
  therefore differs from the one that submitted the first three jobs, and
  their result files record that the analysis code changed since the
  submission; those of the jobs of 20 and 24 assets record no change.
- Hardware round 10 (`e34_hardware_portfolio_depth_replication`, 27
  December 2026, on `ibm_fez`). Round 9 repeated on another device with
  nothing changed: the instances, circuits and bindings of
  `results/e33_trained.json`, 4,000 shots per binding, five jobs, 850 s of
  QPU time, analysed by the functions of `e33`. The plan, with the criteria
  of a replication, was committed before the first job. The primary
  criterion was met: the returned selection is better than that of the
  nulls in all ten cells. The test of one layer against two gave the
  decision of round 9 at three of the five sizes. The paper reports the
  round in Section S9.12 with Tables S42 and S43, in the overview of the
  hardware rounds and in the finding of Section 8.9. New files: the script;
  `e34_submission.json`; one result file per job; `e34_summary.json`, which
  holds the values of round 9 next to those of this round; and under
  `results/raw` the circuits as submitted and the raw counts of the five
  jobs. A job records the checksum of `e33_hardware_portfolio_depth.py` and
  is analysed only while that file has it.
- Hardware round 11 (`e36_hardware_lucj_active_space`, 28 December 2026,
  on `ibm_kingston`). The question of round 7 put to the platform's second
  circuit family, LUCJ: N2 at 1.8 Angstrom in the 24-qubit active space,
  in the orbitals the platform fixes, with the SqDRIFT circuits of round 7
  built anew for these orbitals next to it. Ten groups of 5,000 samples
  per family, four jobs, 55 s of QPU time. The plan, with the rule that
  chose the device and with the reading of a confirmed primary test, was
  committed before the first job; it reports the design phase that
  preceded it. The primary test is confirmed: the pipeline returns a
  smaller error from the device's samples of the LUCJ circuit than from
  strings with the same marginals in 10 of 10 groups (6.0 against 11.1
  mHa), through a larger subspace. For the SqDRIFT circuits the test does
  not reject, as in round 7. Uniform bits give the smallest error (4.3
  mHa) through the largest subspace. The plan's two tests "at equal
  dimension" divide every error by that of a selected CI of the run's own
  dimension. After the result it was seen that this ratio itself grows
  with the dimension, so the two tests do not separate the quality of the
  samples from the size of the subspace; the paper reports them as planned
  and name this limit. The paper reports the round in Section S9.13 with Tables
  S44 and S45, in the overview of the hardware rounds and in the finding
  of Section 8.9. New files: the script; `e36_submission.json`; the result
  `e36_hardware_lucj_active_space_ibm_kingston_20261228T100331Z.json`; the
  dry run of the plan; and under `results/raw` the exact distribution of
  the LUCJ circuit with its ten groups of samples, the noiseless samples
  of the ten SqDRIFT groups, the circuits as submitted and the raw counts
  of the four jobs. `chemistry_tables.py` generates and checks the two
  tables of the round as well.
- Rounds 7 and 11 at equal subspace dimension (`e38_equal_dimension`, 29
  December 2026, no device time). Rounds 7 and 11 ended with the same
  obstacle: the input that builds the larger subspace has the smaller
  error from the size alone. E38 holds every input of both rounds to one
  dimension, with the limit the diagonalization software offers (25 to
  300 strings of each spin, five seeds per group), and compares the inputs
  there with sign tests over the ten groups. The plan was committed before
  the stored device samples were read again. No primary test rejects: the
  device's samples are not separated from strings with their marginals (9
  of 10 groups for the LUCJ circuit at 150 strings, 24.1 against 27.7 mHa;
  6 of 10 for the SqDRIFT circuits in both rounds). Against uniform bits
  the device's samples are ahead in 10 of 10 groups in all three sample
  sets, where without a limit uniform bits had the smallest error. Against
  the noiseless SqDRIFT samples, at 50 strings, they are behind (10 of 10
  groups in round 7, 9 of 10 in round 11). A selected CI of the same
  dimension is 2 to 25 times more accurate than the pipeline from any
  input. The paper reports it in Section S9.14 with Tables S46 to S48 and
  Figure S19, in the finding of Section 8.9, in the discussion and in the
  limitations; it was the planned experiment P1, which has left the table
  of planned experiments. New files: the script, its
  result and, under `results/raw`, the archive of all 6,020 runs.
- Amendment of E38, and what it found. The analysis was started once from
  the commit of the plan. It made its runs and stopped at its own check:
  the runs without a limit, which repeat the runs of the two rounds, did
  not all return the stored energies. Nothing was compared, printed or
  stored. The cause: the plan, its dry run and that first run were made
  with numpy 2.4.6, scipy 1.17.1 and pyscf 2.15.1, the versions the
  platform has since its release 0.9.5, and not with the versions this
  archive pins (2.4.1, 1.17.0, 2.14.0), with which rounds 7 and 11 were
  analysed. `e38_stored_runs` repeats only the 140 runs without a limit
  and stores both outcomes: with the later versions nine runs differ (0.09
  to 7.0 mHa, and 47 mHa for one input of four determinants), with the
  pinned versions none does, and the problem of round 7 is built as it
  was. The amendment, committed before the second run, is one change: the
  script runs with the pinned versions and refuses others. The rule, the
  dimensions, the tests and the checks are unchanged.
  `data/e38_environment_before_refresh.txt` is the package list of the
  workstation from before the refresh. On the runs with the later versions
  no decision of round 7 or 11 changes (Table S46 and the text next to
  it). The paper now notes, in Section 8.2 and in the limitations, that a
  seed is bit-reproducible for one set of library versions.
- A statement corrected. The paper had stated that each result file records the
  library versions. Up to 2026 a result file records the code commit, the
  Python version and the machine type; the library versions are those
  `requirements.txt` pins. The results of `e38` name theirs.
- What the result file of round 11 records. It names three files with
  uncommitted changes at the time of the analysis: the job manifest, which
  the same step had just updated, and the source and the bibliography of
  the paper, which were being edited while the jobs ran. The record of the
  fourth job names the bibliography for the same reason. No code was
  uncommitted: the script refuses to submit and to analyse otherwise, and
  every job records that the analysis code is the one it was submitted
  with.

- Title and term. The paper is now called "Benchmark First: Design and
  Empirical Lessons from a Vendor-Neutral Hybrid Quantum-Classical
  Platform". What earlier versions called the referee of
  a result, the exact answer or the classical method on the same instance,
  is now called its benchmark, in the paper, the summary deck and the texts
  of this archive. Where the paper speaks of published benchmark suites for
  devices, it names them as such.
- Code. `src/core/portfolio_referee.py` is now
  `src/core/portfolio_benchmark.py` and its function `referee` is
  `benchmark`.
- Two descriptions of the platform corrected; no result changes. The
  benchmark of the routing workload is a savings construction refined by
  local search (stops reordered within a route and moved between routes);
  the paper had named the construction only. And the table of workloads and
  Section 4 now name LUCJ, the second circuit family for molecular
  energies, next to SqDRIFT.
- Code of the exact energy. `build_problem` in
  `src/core/optimizers/chemistry` now starts its exact solver from the
  Hartree-Fock determinant, holds the spin to a singlet and refuses a
  result that is not converged. Without this the solver could return the
  triplet, 1.4 mHa above the singlet, for N2 at 2.5 Angstrom with orbitals
  as the mean field leaves them. No experiment ran there: at the bond
  lengths of the paper, 1.09 and 1.8 Angstrom, the old call gave the
  singlet at each of 36 orientations of the orbitals, and the reference of
  rounds 7 and 11 is the same to 2e-13 Ha with the spin held. The problem,
  the LUCJ angles and the diagonalization now run on one numeric thread,
  as the workers of every experiment did.
- Field names. In the experiment scripts and in the stored result files
  the word `referee` is replaced by `benchmark` wherever it occurred, in
  field names and in the descriptions stored with the results:
  `referee_agrees` is `benchmark_agrees`, `referee_gap_to_exact_pct` is
  `benchmark_gap_to_exact_pct`, `better_than_referee` is
  `better_than_benchmark`, and so on for every name that held the word. To
  read a result file of an earlier version with the scripts of this one,
  rename its fields by the same rule. No value changed: 13 scripts and 16
  result files hold the renaming, and every script and every stored result
  file was compared with its earlier state (389,241 numeric values in the
  result files). The raw archives under `results/raw` are untouched. The
  figure of the earlier portfolio experiment E19 is now
  `figures/portfolio_benchmark.pdf`.
- Checksums. The submission records of the hardware rounds hold a checksum
  of the script that submitted the jobs. The scripts of rounds 3 and 6
  (`e22`, `e28`) changed by the renaming, so a new analysis of their stored
  counts reports that the analysis code changed since the submission. The
  scripts of rounds 4, 5, 7 and 8 and `hardware_jobs.py` are unchanged.
- Introduction. Two short tables show the experiments at a glance: Table 1
  the experiments on simulators, one row per use case with its question,
  and Table 2 the hardware rounds, one row per question with its rounds.
  Each row names the method under test, what it is compared with and the
  result. Four tables give the full overview, Table S1
  for the simulators and Tables S2 to S4 for the hardware rounds, each with
  use case,
  setting, method, control, benchmark and result. They open the
  Supplementary Information as an unnumbered section. A new script,
  `overview_tables`, checks that every number of the two short tables
  stands in the overview rows of the same experiment. The summary of findings
  explains every abbreviation it uses, and a list of abbreviations stands
  before the references.
- Text. Section 8.7 and Section S7 (site selection on Rydberg arrays)
  explain the two blockade radii before they compare the mappings. In
  Section 7 the paragraphs on benchmarks and controls and on the hardware
  protocol are lists, as are the summary and the round-by-round part of the
  finding in Section 8.9; parts of the conclusion have shorter sentences.
  The longest sentences and paragraphs of the main text are split: no
  sentence has more than 60 words and no paragraph more than 260
  (`readability_report`, a new script that lists them and fails above
  these limits). Where the text had "tell from" and "says", it now has
  "distinguish", "state" and "show".
  Apart from the entries of this list, the content is that of version 2.1.3.
- Dashes. The paper has no en or em dashes any more. Ranges are written
  with a hyphen or with "to", ranges of citations are written out, and
  `build.sh` stops when a dash reaches the PDF. `mission_tables.py` and
  `portfolio_tables.py` write ranges and empty cells with a hyphen.
- `paper/build.sh` also stops when a table or figure is taller than its
  page. `portfolio_tables.py` generates and checks nine tables, the two
  of round 9 and the two of round 10 among them.
- Figure 4 was drawn again from the stored result of `e1`, with hyphens in
  two labels of its legend (`e1_montecarlo.py --figure`, which draws the
  figure without a new run). Its data are unchanged.
- Planned experiments. A new section of the main text lists the two
  experiments that are planned next: facility location and routing on an
  annealer of D-Wave (P5), and option pricing on a trapped-ion device of
  Quantinuum (P6). Neither has been run, and for neither machine does an
  account exist. Three more, P1, P2 and P4, ran while this version was prepared
  and are reported as E38 (see above) and as hardware rounds 12 and 15 (see
  below). P3, a repeat of round 12 on IonQ Forte 1, was dropped on 1 January
  2027 before any task was sent: it would have sent the same circuit to a second
  device of the same vendor and kind. Section S11 gives the vendors' figures of
  the two machines, the design of both runs and the open points. The paragraph
  "Outlook: other hardware" of the research agenda is replaced by this section.
- The plan of round 12. `e37_ionq_matched_null` is the committed plan
  of the first device experiment on trapped ions. It writes the
  circuit of rounds 2A and 4 in the native gates of two IonQ devices (45
  two-qubit gates) and tests the trained binding against one null, the
  one with the mixer off, with 1,200 shots each. What 2,400 shots can decide
  (`planned_p2_power`) is computed from the counts of round 4.
  Its step 0 is a simulation: random error patterns, each simulated
  exactly, give the share of the ideal excess that the circuit keeps and
  the chance that the test rejects, for any gate error. The paper quotes
  its values for the figures the provider lists for the two devices
  (`planned_p2_power --check`). `braket_jobs` holds the spending limit
  per device, the record of tasks and a local stand-in for dry runs.
  Before the first task the plan was amended in the script: the run on
  IonQ Forte Enterprise 1 comes first, with a repeat on Forte 1 after it, which
  was later dropped; the vendor's hosted simulator ran the same program as a cross-check (its
  exact mode agrees with the ideal distribution, and its noise models of
  the two devices give kept shares of 0.63 and 0.78). The 24 tasks were sent on
  28 December 2026; the entry on hardware round 12 reports them, and Section
  S9.15 holds the plan.
- The plan of P4. `e40_aquila_site_selection` is the committed plan of the
  first experiment on an analog neutral-atom device: the 24 held-out
  instances of E11 in the static and the tuned mapping. Building the path
  to the device changed the design. The device holds its atoms in rows at
  least 4 um apart, and none of the 48 layouts of E11 is within its
  limits. The platform's module gained a layout in rows, the program
  rounded to the resolutions of the device and a check against the limits
  that the service lists (stored read: `e40_aquila_capabilities.json`).
  The plan sends the instances in layouts in rows, and the local
  simulator has run those layouts again with 2,000 shots for each program
  (`e40_aquila_site_selection_plan.json`, with a digest of every
  program). The control is tuned again for these layouts, to the sweep
  ratio 2; the control at the ratio 1.5 of E11 is sent as well, outside
  the tests. Three calibration tasks must pass before the main tasks.
  Four two-sided Wilcoxon tests are fixed, at alpha 0.01. The design is
  87 tasks and 17,100 shots, 197.10 dollars at the listed prices. Step 0:
  with the readout errors that the service lists, the two tests of the
  device against the simulator would reject with a chance of 1.00 each,
  the two between the mappings with 0.01 and 0.61. Section S7 states the
  plan; `planned_p4_plan --check` holds its 18 figures against the plan
  file. New files: the script, the two stored files, its three dry-run
  results and the check script. The tasks were sent later; the entry on
  hardware round 15 reports them.
- Hardware round 12 (`e37_ionq_matched_null`, IonQ Forte Enterprise 1
  through Amazon Braket, 28 and 29 December 2026): the first round on a
  device of another kind and of another vendor. All 24 tasks completed;
  none failed, none was sent twice, none is excluded. The planned test
  rejects: 23 constraint-satisfying samples in the 1,200 shots of the
  trained binding against 1 in those of the null (one-sided Fisher exact
  test, p = 1.4e-06). The device kept 70% of the ideal excess, with a 95%
  interval from 41% to 102%; the two simulations before the run had given
  0.64 and 0.63. The superconducting devices of rounds 2A and 4 kept 20%
  and 40%; the plan has no test between devices, and the rounds differ in
  more than the device, so that comparison is descriptive. The paper
  reports the round in Section S9.15 with Table S49 and Figure S20, in
  the abstract, in Sections 8.9 and 12, in the discussion, the
  limitations and the conclusion. New files: the
  result, the raw archive of the 24 tasks with what the provider returned
  next to the counts, and `hardware_ion_tables.py`, which generates and
  checks the table and checks every figure the section quotes. The
  analysis counts samples and applies exact tests; with the library
  versions that `requirements.txt` pins it returns the stored values.
- Hardware round 13 (`e39_braket_matched_null`, IQM Garnet and Rigetti
  Cepheus-1-108Q through Amazon Braket, 29 December 2026): the test of
  rounds 2A and 4 on superconducting devices of two further vendors. The
  round was not among the planned experiments; its plan was committed
  before the first task. The circuit is placed and routed for each device
  from the figures the service lists, written in native gates and run as
  written, with the two nulls of round 2A and 10,000 shots for each
  binding. Two calibration tasks go first, and the main tasks are sent
  only if every bit shows its prepared value in more than half of the
  shots. On IQM Garnet (153 two-qubit gates) all 17 tasks completed and
  the planned test rejects: 35 constraint-satisfying samples in the
  10,000 shots of the trained binding against 30 in the 20,000 of the two
  nulls (one-sided Fisher exact test, p = 5.2e-04). The device kept 8% of
  the ideal excess, with a 95% interval from 3% to 13%. Its nulls are not
  uniform: their approximation ratios are 0.205 and 0.052 where uniform
  strings give 0. An analysis made after the result, and labelled post
  hoc, shows that the readings lean towards 0 and that single bits with
  the nulls' shares of ones give the nulls' figures. On Rigetti
  Cepheus-1-108Q a first job (168 two-qubit gates) ended at the check:
  five of the twelve qubits prepared in 0 were read as 1 in more
  than a quarter of the shots, on qubits chosen from figures listed two
  minutes before. Its 15 main tasks were not sent.
  Amendment 1, committed before that job was closed, gives the analysis a
  report for such a job and changes nothing else. Amendment 2, committed
  before any further task, places a further job on a device from a
  screen: four tasks that prepare and measure every qubit, all in 0, all
  in 1 and in the two colourings of the device's graph. A qubit is used
  only if it showed its prepared value in at least a floor of the shots
  of all four tasks, and the floor is the highest of 0.95 to 0.70 at
  which the region of the plan reaches its 22 qubits. The screen of all
  107 qubits showed what the listed figures do not: a qubit prepared in 0
  was read as 1 in a median of 3.5% of the shots when its neighbours were
  prepared in 0 and of 13.8% when they were prepared in 1. The further
  job was placed at the floor 0.85 (204 two-qubit gates), passed the
  check and completed its 17 tasks. The planned test rejects close to its
  threshold: 18 constraint-satisfying samples in the 10,000 shots of the
  trained binding against 15 in the 20,000 of the two nulls (p = 9.7e-03,
  alpha 0.01). The device kept 4% of the ideal excess, with a 95%
  interval from 1% to 8%, and its null with the mixer off scored an
  approximation ratio of 0.139 where the trained binding scored 0.147.
  The paper reports the
  round in Section S9.16 with Tables S50 and S51, in the abstract, the
  overview, the methods, Section 8.9, the discussion, the limitations and
  the conclusion. New files: the script, its three dry-run results, the
  four results (IQM Garnet; on Rigetti Cepheus-1-108Q the first job, the
  screen and the further job), the raw archives of the tasks and of the
  native programs with the figures that placed them.
- The devices side by side. The circuit of round 2A has now been sent,
  with one test, to five devices of four vendors. Section 8.9 has a
  paragraph and Figure 6 on it, Section S9.17 the details with Table S52, and
  the discussion a new part on the two kinds of qubit. What is set side
  by side: the two-qubit gates of the circuit (45 on trapped ions, 90 in
  CZ gates before routing, 153 to 214 after it), the figures the
  providers list against what the jobs measured, the nulls, the kept
  shares (0.20, 0.40, 0.70, 0.08 and 0.04), the shots, the time and the
  price.
  Every comparison is descriptive: no plan has a test between devices,
  and the rounds differ in more than the device. Table S53 lists the
  seven devices of the platform's table at the cloud provider as its
  service listed them on 29 December 2026 (`braket_device_survey`, with
  the stored read); those figures are the provider's and are not measured
  by us. `hardware_device_tables.py` generates the four tables and
  checks every figure that the paper quotes on round 13 and on the
  comparison, in the Supplementary Information and in the main text.
- Hardware round 14 (`e41_protocol_limits`, 30 December 2026 to 1 January
  2027): four protocols of quantum communication and order finding for 15, on
  `ibm_kingston`, `ibm_fez`, IQM Garnet, IQM Emerald and Rigetti Cepheus-1-108Q,
  with two jobs on each. A Bell test, teleportation, a chain of one to six entangled pairs and a
  key exchange with an eavesdropper are held against the best value of a
  stated model without entanglement or superposition; order finding has no
  such limit, and its test asks only whether a signal is left. Every protocol
  runs with a control that has the same gates with the angles at zero that
  create superposition, or, in the key exchange, all bits in one basis. Both
  are one compiled program, so they use the same qubits. The plan was
  committed before the first job. 47 of 50 tests passed, and 28 of the 30 against a
  limit without entanglement; on the Rigetti device the Bell test did not pass in
  two jobs and the key exchange not in one. No control passed. It is no test of
  an advantage in computing: all qubits of a run sit on one chip. The rule of
  the plan for a pair whose readings depend on the setting of the other side
  was found to leave no room for its error; one pair is concerned, and no
  result changes (`e42_corrected_statistics`). The paper reports the round in
  Section 8.10 and in Section S10. New files: the script,
  `protocol_tables.py`, which generates the tables and the figure and checks
  the sentences that quote numbers, three dry runs, the submission records, the
  results and the raw archives. New in `src/core`: the package
  `quantum_security`, which holds the circuits and the evaluation that the
  platform uses as well.
- Hardware round 15 (`e40_aquila_site_selection`, QuEra Aquila through Amazon
  Braket, 1 January 2027): the planned experiment P4, the first round on an analog
  machine of neutral atoms. 87 tasks, USD 197.10 at the listed prices; one task
  outside the tests failed on the machine and was not sent again. With the static
  mapping 64.8% of the raw shots are optimal against 89.1% on the simulator, with
  the dynamic one 59.7% against 81.2% (p = 1.2e-7 and 2.4e-7); the readout errors
  measured in the same job are large enough to explain the gap. Between the
  mappings no difference in optimal shots was shown (p = 0.13), and the static one
  gave more valid shots, 97.2% against 85.3% (p = 3.2e-4), as on the simulator.
  The paper reports it in Section 8.7 and in
  Section S7, and P4 leaves the table of planned experiments. New files: the
  result, the raw archives of the tasks, the submission record and
  `site_tables.py`, which generates the tables and the figure and checks the
  sentences that quote numbers.
- Two descriptions of the platform. Mission allocation has a gate-based
  method since version 0.9.20 of the platform, to run the workload on
  devices; the paper had stated that none was built. The measured result and
  the rule fixed before that run are unchanged. The size of the platform
  (Table 3) is counted by a script, `platform_size.py`, which gives the
  numbers of the earlier table on the commit that wrote it.
- What the devices cost. The IBM rounds were not paid for: the account is
  on IBM's free Open plan and holds an allocation of 180 minutes of QPU
  time for the year to 18 June 2027 (`ibm_access_record`, with the stored
  read of 29 December 2026, without identifiers of the account). So that
  a reader without such an allocation can compare, Table S52 has three
  rows on cost: what was paid for each job, the list price of a shot, and
  the list price of one design on every device, the 30,000 shots in 15
  tasks of round 13. IBM bills QPU time and not shots; its page of access
  plans listed, on 29 December 2026, prices from 96, 72 and 48 dollars a
  minute for the Pay-As-You-Go, Flex and Premium plans. At the first, 1.60
  dollars a second, a shot of round 4 (0.29 ms of QPU time) is 0.00046
  dollars, the job of round 4 is 59.20 dollars and the 2,927 s of the
  eleven IBM rounds are 4,683.20 dollars. The 30,000 shots cost 13.88
  dollars on an IBM device, 17.25 on Rigetti Cepheus-1-108Q, 48.00 on IQM
  Garnet and 2,404.50 on IonQ Forte Enterprise 1. The paper states the
  limits of that comparison: the IBM figure scales the QPU time of one
  job, the prices are list prices of one day, and a shot is not worth the
  same on every device. Section S9.17 has two new paragraphs on it, the
  methods name the allocation, and the limitations name the costs.
- Diagrams. Twenty-two are new and no result changes. In the main text:
  Figure 2, how an encoding is locked (the conversion module, the
  exhaustive test, the inventory of modules and the checks on the
  experiments); Figure 3, the depth-matched null of the hardware rounds on QAOA (one
  transpiled circuit bound three ways); Figure 6, the circuit of round 2A
  on the devices of rounds 2A, 4, 12 and 13 (`experiment_figures`, from
  the stored results of `e14`, `e26`, `e37` and `e39`); Figure 8, rounds 9
  to 11
  (`hardware_figures`, drawn from the stored results of `e33`, `e34` and
  `e36`; its data are those of the tables); Figure 9, round 14 against its
  limits (`protocol_tables`, from the results of `e41`); Figure 10, the path of an
  experiment from the plan to the paper. In the Supplementary
  Information, drawn by `experiment_figures` from the stored results:
  Figure S4, the two ratios of the orientation experiment for every
  setting (`e35`, `e12`); Figure S8, the four portfolio methods against
  their nulls (`e20`); Figure S14, mission resource allocation at equal
  reads and at equal time (`e31`, `e32`); Figure S15, the three bindings
  of rounds 2A and 4 (`e14`, `e26`); Figure S18, round 8, the placements
  chosen from old calibration data (`e30`); Figure S19, rounds 7 and 11
  at equal subspace dimension (`e38`); Figure S20, round 12, the counts
  of its tasks and the share that the devices of rounds 2A, 4 and 12 kept
  (`e37`, `e14`, `e26`); Figure S21, the step-0
  simulation of round 12 (`e37`). Drawn by a second
  script, `further_figures`, from the stored results, with the numbers it
  draws stored next to the figures and a check of its own: Figure S1, the
  error of each schedule of the amplitude estimation against the depth of
  its deepest circuit (`e1`); Figure S5, facility location before and
  after the repair (`e2`); Figure S9, vehicle routing, the ten instances
  of each size and sampler (`e5`); Figure S16, hardware rounds 3 and 6
  (`e22`, `e28`); Figure S17, hardware round 5 (`e27`). Three more come from the scripts that
  check their results: Figure S2, option pricing against both targets, and Figure
  S10, the cost of the routing plans (`benchmark_tables`); Figure S13, round 15
  (`site_tables`). Figures 2 and 3
  of version 2.1.3 are Figures 4 and 5, its Figure 4 is Figure 7, and
  Figures S1 to S5 are
  Figures S3, S6, S7, S11 and S12.
- Numbers. Sections 1 to 11 of the main text keep their numbers; the
  planned experiments are Section 12 and the conclusion is Section 13.
  Tables 1 and 2 are the two tables at a glance. Tables 1 to 4 of version 2.1.3 are
  Tables 3 to 6, the table of all devices is Table 7, that of round 14 is
  Table 8 and the table of planned experiments is Table 9. In the
  Supplementary Information the equations and Sections S1 to S9 keep their
  numbers. Tables S1 to S4 are the overview tables. Tables S1 to S24 of
  version 2.1.3 are, in their order, Tables S5, S7, S8, S11 to S13, S15 to S18,
  S20, S23, S27 and S29 to S39. New are Tables S6, S9, S10, S14, S19, S21, S22,
  S24 to S26, S28 and S40 to S58.
  Round 9 adds Section S9.11, round 10 Section S9.12, round 11 Section S9.13,
  E38 Section S9.14, round 12 Section S9.15, and round 13 Sections S9.16 and
  S9.17. Round 14 adds Sections 8.10 and S10. The planned experiments are
  Section S11, and the experiment index, Section S10 before, is Section S12.
  The reference list holds the 60 entries of version 2.1.3 in another
  order, because the introduction now cites more of them, and 39 new ones. The
  paper has 112 pages: the main text with its references 38, the Supplementary
  Information 74.

## Version 2.1.3 (4 December 2026)

The paper states the author's competing interests, in a paragraph of that
name after the acknowledgements: the author operates the platform that the
paper describes and offers it commercially. The list of earlier versions in
the availability paragraph includes version 2.1.2. Nothing else in the
paper changed: it still has 48 pages, and the numbers of its sections,
tables, figures and references are those of version 2.1.2. Code, results
and figures are those of version 2.1.2. `paper/summary-deck.pdf` was built
again and differs only in the version of the package that it names.

## Version 2.1.2 (1 December 2026)

A new arrangement of the paper. Code and results are those of versions
2.1.0 and 2.1.1, and no number that the paper reports changed.

- The paper has a main text in two columns (21 pages with its references)
  and, after the references, a Supplementary Information in one column (27
  pages) with its own table of contents. Before, it was one text of 63
  pages in one column.
- Sections 1 to 12 keep their numbers. Each of Sections 8.1 to 8.9 now
  holds the summary and the finding of its result. The full account
  (protocol, tables, further analyses) is in Sections S1 to S9 of the
  Supplementary Information, in the same order and in the wording of
  version 2.1.1. The hardware rounds, Sections 8.9.1 to 8.9.10 before, are
  Sections S9.1 to S9.10. The experiment index, Appendix A before, is
  Section S10.
- Numbers of tables, figures and equations. Tables 1 to 4 and Figure 1 keep
  theirs. Tables 5 to 28 are Tables S1 to S24, in the same order. Figures
  2, 4 and 9 stay in the main text as Figures 2, 3 and 4; Figures 3, 5, 6,
  7 and 8 are Figures S1 to S5. Equations 5 and 6 are S1 and S2.
- References. The list holds the same 60 entries. It follows the order of
  first citation, so its last four changed places: numbers 57, 58, 59 and
  60 before are 59, 57, 60 and 58 now.
- Wording. Only sentences that describe the arrangement changed: the guide
  to the paper at the end of the introduction; the opening of Section 8;
  one closing sentence per summary of Sections 8.1 to 8.9, which points to
  the Supplementary Information; the note that opens the Supplementary
  Information; six cross-references inside the full accounts, which now
  name the S sections; one sentence of round 3, which named "the end of
  this section" and now names the finding of Section 8.9; and the list of
  earlier versions in the availability paragraph. The summaries of Sections
  8.1 to 8.9 are set as ordinary text without the label "In brief".
  Equation 1 is set on two lines. The date of the paper is December 2026.
- `paper/build.sh` also stops when a line is too wide for its column.
- `paper/summary-deck.pdf` was built again. It states the new number of
  pages and lists the Supplementary Information in its map of the paper.
  One source line of the deck of version 2.1.1 named the table of workloads
  "table 3"; it was Table 4 of the paper then and is Table 4 now.

## Version 2.1.1 (26 November 2026)

Adds `paper/summary-deck.pdf`, a summary of the paper in plain words: an
overview, one or more slides per section, and an appendix for readers with
a background in quantum computing. The deck is built from the paper and
holds no result of its own. It is under CC-BY-4.0; the logo and wordmark on
its cover are excluded. The paper names the deck in its availability
paragraph and cites this version. Code, results and figures are those of
version 2.1.0.

## Version 2.1.0 (26 November 2026)

New experiments and code:

- Hardware rounds 4 to 8 on three IBM Heron devices (`e26` to `e30`): the
  scripts, which contain the plans, the records of every submitted job, the
  raw counts and, for `e30`, the calibration snapshots it compares.
  `hardware_jobs.py` holds what these scripts share.
- The seventh workload, mission resource allocation: its solver modules
  (`src/core/optimizers/mission`), two experiments planned before their runs
  (`e31`, `e32`) and `mission_tables.py`, which generates the paper's three
  mission tables.

The paper:

- It now reports the platform as it stands. The account of earlier defects
  and their corrections that versions 2.0.0 and 2.0.1 of the paper contained
  (its audit of the first version, the portfolio methods as they first
  shipped, and what the product had stated without a measurement) is no
  longer in the paper. It is kept below.
- `e19_portfolio` measured the portfolio methods of an earlier version of the
  platform. Its script, inputs and result stay in the archive; the paper no
  longer reports it.
- The sections of the results are renumbered: portfolio selection 8.5,
  vehicle routing 8.6, Rydberg arrays 8.7, mission resource allocation 8.8,
  hardware 8.9.
- The abstract is rewritten as a summary for readers outside the field.

Code that changed in files version 2.0.1 already contained:

- `src/core/optimizers/chemistry/sqdrift.py`: the SQD call states the width
  of a sample (`num_bits`). Before, the width was taken from the largest
  outcome sampled, so that a set of samples in which none sets the highest
  qubit was read with too few bits. Found in the simulator pilot of hardware
  round 7, before the plan of that round was committed. The stored results
  of `e4` and `e12` were produced before this change. Run again with it on
  26 November 2026, both scripts return every stored value unchanged (1,326
  and 641 values; only the provenance record and the run time differ).
- `paper/experiments/e14_ibm_hardware_controls.py`: restructured so that
  `e26` and `e30` reuse its circuit and its scoring of a placement; a gate
  that the device reports with error 1 now gives a placement the score 0.
  The stored result of `e14` is unchanged.
- `run.sh all` includes `e31` and `e32`; `paper/build.sh` stops when a page
  of the paper is overfull.

## Version 2.0.1 (19 November 2026)

Text of the paper only, in two passages of its methodology section. Code,
results and figures are those of version 2.0.0.

## Version 2.0.0 (18 November 2026)

Experiments E1 to E25 and three hardware rounds on `ibm_marrakesh`. It
supersedes version 1.0.0; the corrections are listed below.

## Version 1.0.0 (15 November 2026)

Experiments E1 to E9 of the first version of the paper.

## Corrections

### Results of version 1.0.0 that an audit invalidated

The audit recomputed each headline number of the first version of the paper
from the code and checked each statistical statement against the stored
data. `paper/PEER_REVIEW_2026-11-15.md` is the internal review report on
that version and describes how it was addressed. In
all four cases the encoding was correct, which is why the encoding tests had
passed.

| What was wrong | What version 1.0.0 reported | What the corrected experiment shows |
|---|---|---|
| The simulator path passed one seed to the sampler for a whole batch of circuits, so that all circuits of a batch drew their shots from one random stream | Amplitude estimation with an error 2.4 times below its Cramér-Rao bound, a convergence slope of −1.14 and a "70×" saving of queries | Each circuit has its own generator. The estimator sits on its bound, with a slope of −0.96 and 38 times fewer queries than classical sampling (`e1`) |
| The cost Hamiltonian of QAOA was not normalised (largest coefficient 9 × 10⁴) | QAOA "no better than random sampling", deeper circuits worse | The Hamiltonian is divided by its largest coefficient. Evaluated exactly, the ansatz reaches approximation ratios of 0.66 to 0.83; the platform's training reaches 0.17 to 0.31 (`e10`, which replaces `e6`) |
| The control of the Rydberg mapping had a fixed, untuned sweep ratio | The mapping "raises valid readouts from 42% to 97%" | Against a control tuned on held-out instances the mapping shows no gain in optimal readouts and seven points in valid ones (`e11`) |
| Selected CI was named as the proper classical benchmark and not run | SqDRIFT "beats classical selection" for stretched N₂ | At matched dimension selected CI is 6 to 41 times more accurate (`e12`, which replaces `e7`) |

Statistics of version 1.0.0 that were corrected: confidence intervals
computed with z = 1.96 from two to ten runs, which are 1.2 to 6.5 times too
narrow; routing runs on the same instance counted as independent; seeds
reused across the points of a convergence curve; an unseeded simulator; and
statements about hardware that the stored counts did not support.

The QAOA job of hardware round 1 ran the circuit without normalisation and
without a control. It is uninformative; round 2A replaces it.

An internal figure that predates version 1.0.0 gave the annealing pipeline
a distance gap of +1.24% on the 90-stop routing instance. It was obsolete:
the classical construction had since improved by 14% on the same instance,
and the quantum figure had not been regenerated. Versions 1.0.0 to 2.0.1 of
the paper mentioned it for that reason. `e5` is the regenerated comparison:
the annealing pipelines are 13% to 60% longer on average.

### Encoding errors found by the exhaustive test

Before the conversion from QUBO to Ising existed once and was tested on
every bitstring, independently written conversions in different vendor paths
contained: a sign flip of the linear field; pair coefficients at half
weight; QUBO coefficients put on Pauli terms without conversion; big-endian
strings decoded as little-endian; a dropped variance diagonal; an equality
where an inequality was intended; and oversized penalty weights. None
crashed. The paper lists them as the classes of error the test catches.

### The portfolio methods as they shipped until November 2026

`e19_portfolio` measured the four gate-model portfolio methods as they then
were, against the exact optimum of each method's own QUBO and against
uniform bits pushed through the same code. Version 2.0.0 of the paper
reported what it found; the corrected methods are measured in `e20` to
`e25`. The modules `e19` measured are under
`paper/experiments/legacy/portfolio_as_shipped_f8d99e6b/`.

- **Refinement step of the BF-DCQO path.** A private copy of the conversion
  from QUBO to Ising, outside the tested one, assigned the diagonal term over
  pair shares it had already accumulated, flipped the sign of the linear
  field and halved the pair energy. With it the path returned the first K
  assets of the input in 150 of 150 runs, and so did its null. It was in
  production from May to November 2026. The step now uses the tested
  conversion, and a test lists every module that builds an Ising Hamiltonian
  together with the test that covers it.
- **BF-DCQO.** The circuit contained no counterdiabatic term, and its QUBO
  was a minimum-variance selection: the risk-aversion parameter was never
  read, and expected returns did not enter. Re-implemented after its source.
- **CVaR-VQE.** The objective took its CVaR over per-round estimates of the
  mean energy, which in simulator mode is the mean itself; the budget of 20
  evaluations was smaller than the optimiser's first simplex at 12 and 16
  assets; the selection was read from a single shot; and with a cap on the
  number of assets the cardinality target was set to the number of assets
  passed in. Re-implemented after its source.
- **PCE.** The method measured in the computational basis only and
  evaluated X and Y strings as if they were Z. Re-implemented after its
  source.
- **QAOA.** The method returned the most frequent of its 200 final samples,
  an exact optimum in 26%, 20% and 6% of runs at 8, 12 and 16 assets, where
  the cheapest of the same samples is one in 98%, 84% and 76%. It now
  returns the cheapest.
- **Seeds and defaults.** The methods exposed no seed for their simulators.
  Four sets of default values existed (executor, gateway, user interface,
  assistant), so that a run started from the interface was not the run the
  experiment measured. The methods now take a seed, and a test compares the
  interface's simulator presets with the measured table.
- **Start of the QAOA training (`e25`).** A comment in the code assigned the
  rising ramp of the initial angles to γ and the falling one to β; the code
  assigns them the other way round. `e25` measured the order the comment
  described, with a decision rule committed before the run. It was better in
  no comparison and worse in four, so the product keeps its order and the
  comment was corrected.

### What the product had stated without a measurement

Found while the product was evaluated in November 2026, by following
statements on the screen back to the line that produced them, and corrected
with tests:

- a per-result "quantum advantage" that three executors computed from the
  Sharpe ratio of the returned portfolio;
- a template that answered a failed annealing run with an equal-weight
  portfolio and invented key figures, an annealing method that returned
  random weights on the simulator, and a worker that stored a run reporting
  failure as completed;
- a method catalogue that listed a "true quantum advantage potential", and
  two recommenders that ranked the paradigms by fixed scores;
- a selector that preferred QAOA for 11 to 50 assets, annealing above 50
  and CVaR-VQE under a tail-risk constraint, held in place by a regression
  test that a selector returning the classical method would have failed;
- a request for real market data that was answered with generated prices
  under the real ticker symbols and recorded as a run on market data;
- a chemistry result that reported a "mean-field error closed by the quantum
  run: 100.0%" for a subspace that covers the whole space;
- runtimes and break-even sizes that nobody had measured, and the quadratic
  speed-up of amplitude estimation without the condition under which it was
  measured;
- a job detail saying that the QAOA circuit had been warm-started from a
  classical solution, which the code reports and does not use;
- eleven panel options that no back-end read;
- a reference of the programming interface that described calls the public
  hosts do not serve and gave 16 portfolio methods where 14 execute.

### Two defects of the platform outside the experiments

- A run was recorded as executed on a vendor while the worker fell back to
  a local simulator, because a credential resolved in the API process is not
  available in the worker process. Workers now resolve credentials again and
  fail a hardware run for which none resolves.
- Twice a field sent by one component was dropped by the next: once because
  a schema library ignores undeclared keys, once because the gateway nested
  a field that the receiver declares at the top level. In the second case a
  check of the tenant's hardware credential did not run for hardware
  requests routed through the gateway; it was repaired the same day.
