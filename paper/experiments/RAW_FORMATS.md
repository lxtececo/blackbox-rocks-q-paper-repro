# Raw files: how to read them, with examples to count by hand

`results/raw/` holds what the devices returned, before any analysis. Each file
is JSON packed with gzip:

```python
import gzip, json
raw = json.load(gzip.open("results/raw/<file>"))
```

In a text of zeros and ones the **last** character is classical bit 0.
`raw_examples.py --check` holds every number of this page to the files.

## The formats

| Files | Rounds | Where the counts are |
|---|---|---|
| `e14-*`, `e15-*`, `e26_*`, `e27_*`, `e29_*`, `e30_*`, `e33_*`, `e34_*`, `e36_*`, `e41ibm_*` with a job ID of IBM at the end | 2, 4, 5, 7 to 11, 14 | `counts[circuit][binding]`: text of bits to number of shots. `shots` has the same order. A readout calibration is a circuit of its own in the same job |
| `e22_job*` | 3 | `counts[instance][binding]`: here the key is a number. Bit *i* of the number is asset *i* |
| `e28_*_s*` | 6, the training | `result`: expectation values of an Estimator job. They hold no counts |
| `e37_*_tasks`, `e39_*_tasks` | 12, 13 | `tasks[...]` in the order of sending, each with its `label` and its `counts` |
| `e41_*_counts` | 14, Amazon Braket | `circuits[...]` in the order of the program set, each with its `part`, the number of its `circuit` and its `counts` |
| `e40_*_tasks` | 15 | `tasks[...]`, each with its `label` and its `counts`. A text has 16 characters. The last eight are the picture before the drive and the first eight the picture after it, in both with site 0 last. 1: an atom was seen. An atom that is missing after the drive was excited, and its site is selected |
| `*_programs`, `*_native`, `*_set`, `*.qpy.gz` | 3 to 15 | The circuits and programs as sent |
| `e30_snapshot_*` | 8 | The error figures that the device reported, as read on that day |
| `e29_sim_*`, `e36_sim_*`, `e36_lucj_exact` | none | Samples of the simulator for the comparison with the device |
| `e37_vendor_sim_*` | none | `counts` of the vendor's hosted simulator, for the cross-check before round 12 |
| `e24_uniform_selections*` | none | The displayed objective of random selections, no device |
| `e38_runs` | none | The 6,020 diagonalizations of E38, one row each |

## Example 1: a circuit of the depth probe, round 2B

File `e15-probe_dbtq398vv3fc73c0d98g.json.gz`, entry `counts[14][0]`: 4,000
shots of the state preparation alone, on the qubits 123, 122 and 136.

| 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
|---|---|---|---|---|---|---|---|
| 105 | 1795 | 1311 | 34 | 31 | 79 | 569 | 76 |

The first character is the objective qubit. It is 1 in
31 + 79 + 569 + 76 = **755** shots. The result file has this number as
`sets[2].rows[0].objective_hits`.

## Example 2: a portfolio selection, round 3

File `e22_job0_dbu49a1jbrss73a78id0.json.gz`, entry `counts[0][0]`: 4,000 shots
of instance 10 with the first trained angles. The most frequent number is 198,
with **60** shots. In bits that is 11000110: the assets 1, 2, 6 and 7. It is the
optimum of this instance, and the result file has the 60 as
`rows[0].optimum_shots`.

## Example 3: a task of the trapped-ion round, round 12

File `e37_ionq-forte-enterprise-1_20261228T200010Z_tasks.json.gz`, entry
`tasks[0]`: 100 shots of the trained binding, 100 different texts. Cut a text
into groups, here the first that satisfies the constraints:

| 00 | 1000 | 0100 | 1000 | 1100 |
|---|---|---|---|---|
| two auxiliary bits | region 3 | region 2 | region 1 | open sites |

In the last group the characters stand for the sites 3, 2, 1 and 0. A text
satisfies the constraints if each region has exactly one 1, if that site is
open, and if at most two sites are open. Two of the 100 texts do:
`001000010010001100` and `010001000100010001`. The result file has the **2** as
`tasks[0].constraint_satisfying`. A third text, `001000100000011011`, gives
each region one open site, but it opens three sites, so it does not count.

## Example 4: a setting of the Bell test, round 14

File `e41_iqm-emerald_20261230T212130Z_counts.json.gz`, entries `circuits[4]` and
`circuits[5]`: one setting, twice 200 shots. The last two characters are pair 1.

| | Last two characters equal | different | Correlation |
|---|---|---|---|
| `circuits[4]` | 176 | 24 | (176 - 24) / 200 = 0.76 |
| `circuits[5]` | 178 | 22 | (178 - 22) / 200 = 0.78 |
| both | 354 | 46 | (354 - 46) / 400 = **0.77** |

The result file has 0.77 as `bell.quantum.pairs[0].correlations.A0B0`. With the
other three settings, S = 0.77 + 0.72 + 0.665 + 0.69 = **2.845**.

## Example 5: an instance of site selection, round 15

File `e40_quera-aquila_20270101T040752Z_tasks.json.gz`, entry `tasks[3]`: 200
shots of the first instance with the static mapping. Only the sites 5 and 7 are
too close to each other there, so a largest selection leaves out one of the two
and has seven sites. In **192** shots the last eight characters are `11111111`:
every atom was seen before the drive. The other 8 shots do not count. The
picture after the drive, in the first eight characters, is in these 192 shots:

| First eight characters | Atom still there | Selected | Shots |
|---|---|---|---|
| `00100000` | site 5 | all sites but 5 | 63 |
| `10000000` | site 7 | all sites but 7 | 55 |
| any other | | | 74 |

63 + 55 = 118 shots are optimal as read, and 118 / 192 = **0.6146**. The result
file has this number as `instances[0].static.device.raw_optimal`.
