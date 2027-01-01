"""The examples of RAW_FORMATS.md, counted from the raw files and held against the page and the results.

    python raw_examples.py --check
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS, PAGE = HERE / "results", HERE / "RAW_FORMATS.md"


def raw(name: str) -> dict:
    with gzip.open(RESULTS / "raw" / f"{name}.json.gz", "rt") as file:
        return json.load(file)


def result(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def depth_probe() -> tuple:
    counts = raw("e15-probe_dbtq398vv3fc73c0d98g")["counts"][14][0]
    texts = sorted(counts)
    ones = [counts[text] for text in texts if text[0] == "1"]
    stored = result("e15_mlae_screened_qubits")["sets"][2]["rows"][0]["objective_hits"]
    return ("| " + " | ".join(texts) + " |", "| " + " | ".join(str(counts[text]) for text in texts) + " |",
            f"{' + '.join(map(str, ones))} = **{sum(ones)}** shots"), sum(ones), stored


def portfolio() -> tuple:
    counts = raw("e22_job0_dbu49a1jbrss73a78id0")["counts"][0][0]
    number, shots = max(counts.items(), key=lambda item: item[1])
    row = result("e22_hardware_portfolio_qaoa")["rows"][0]
    assert (row["instance"], row["binding"], row["arm"]) == (10, 0, "qaoa")
    assets = [asset for asset in range(8) if int(number) >> asset & 1]
    return (f"The most frequent number is {number}, with **{shots}** shots. In bits that is {int(number):b}: the assets "
            f"{', '.join(map(str, assets[:-1]))} and {assets[-1]}.",), shots, row["optimum_shots"]


def satisfies(text: str) -> bool:
    """One site for each of three regions, only open sites, at most two of them open."""
    regions, sites = [text[2:6], text[6:10], text[10:14]], text[14:]
    return (all(region.count("1") == 1 and sites[region.index("1")] == "1" for region in regions)
            and sites.count("1") <= 2)


def trapped_ions() -> tuple:
    counts = raw("e37_ionq-forte-enterprise-1_20261228T200010Z_tasks")["tasks"][0]["counts"]
    good, third = sorted(text for text in counts if satisfies(text)), "001000100000011011"
    assert len(counts) == sum(counts.values()) == 100 and third in counts and third[14:].count("1") == 3
    first = good[0]
    stored = result("e37_ionq_matched_null_ionq-forte-enterprise-1_20261228T200010Z")["tasks"][0]
    return (f"| {first[:2]} | {first[2:6]} | {first[6:10]} | {first[10:14]} | {first[14:]} |",
            f"`{good[0]}` and `{good[1]}`. The result file has the **{len(good)}** as", f"`{third}`"), len(good), stored["constraint_satisfying"]


def bell() -> tuple:
    circuits = raw("e41_iqm-emerald_20261230T212130Z_counts")["circuits"]
    lines, sums = [], [0, 0]
    for entry in (4, 5):
        assert (circuits[entry]["part"], circuits[entry]["circuit"]) == ("bell", 2)
        same = sum(shots for text, shots in circuits[entry]["counts"].items() if text[-1] == text[-2])
        other = sum(circuits[entry]["counts"].values()) - same
        sums = [sums[0] + same, sums[1] + other]
        lines.append(f"| `circuits[{entry}]` | {same} | {other} | ({same} - {other}) / {same + other} = {(same - other) / (same + other):.2f} |")
    both = (sums[0] - sums[1]) / sum(sums)
    lines.append(f"| both | {sums[0]} | {sums[1]} | ({sums[0]} - {sums[1]}) / {sum(sums)} = **{both:.2f}** |")
    pair = result("e41_protocol_limits_iqm-emerald_20261230T212130Z")["bell"]["quantum"]["pairs"][0]
    a, b, c, d = (pair["correlations"][key] for key in ("A0B0", "A0B1", "A1B0", "A1B1"))
    lines.append(f"S = {a:g} + {b:g} + {c:g} + {-d:g} = **{a + b + c - d:.3f}**")
    assert abs(a + b + c - d - pair["s"]) < 1e-12
    return tuple(lines), both, a


def site_selection() -> tuple:
    task = raw("e40_quera-aquila_20270101T040752Z_tasks")["tasks"][3]
    instance = result("e40_aquila_site_selection_plan")["instances"][0]
    assert task["label"] == "i00_static" and instance["conflicts"] == [[5, 7]] and sum(task["counts"].values()) == 200
    after = {text[:8]: shots for text, shots in task["counts"].items() if text[8:] == "11111111"}
    loaded, five, seven = sum(after.values()), after["00100000"], after["10000000"]
    share = (five + seven) / loaded
    stored = result("e40_aquila_site_selection_quera-aquila_20270101T040752Z")["instances"][0]["static"]["device"]
    assert stored["counted"] == loaded
    return (f"In **{loaded}** shots", f"| all sites but 5 | {five} |", f"| all sites but 7 | {seven} |",
            f"| any other | | | {loaded - five - seven} |",
            f"{five} + {seven} = {five + seven} shots are optimal as read, and {five + seven} / {loaded} = **{share:.4f}**"), round(share, 4), stored["raw_optimal"]


EXAMPLES = (depth_probe, portfolio, trapped_ions, bell, site_selection)


def main() -> None:
    page = " ".join(PAGE.read_text(encoding="utf-8").split())
    wrong = []
    for example in EXAMPLES:
        phrases, counted, stored = example()
        wrong += [f"{example.__name__}: not on the page: {phrase}" for phrase in phrases if phrase not in page]
        if abs(counted - stored) > 1e-12:
            wrong.append(f"{example.__name__}: counted {counted}, stored {stored}")
    print("\n".join(wrong) or f"{len(EXAMPLES)} examples: counted from the raw files, as on the page and in the results")
    if "--check" in sys.argv and wrong:
        sys.exit(1)


if __name__ == "__main__":
    main()
