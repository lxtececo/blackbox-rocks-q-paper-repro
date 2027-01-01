"""The two short tables of the main text against the overview tables of the Supplementary Information.

The tables "at a glance" state every experiment in one row: the simulator
experiments by use case, the hardware rounds by question.
The overview tables hold the full statement of each experiment: setting,
method, control, benchmark and result. Every number of a short table must
stand in the overview row, or rows, of the same experiment: a use case is
matched by the section it names, a hardware question by its rounds.

It reads main.tex only. Usage::

    python overview_tables.py            # the rows and their numbers
    python overview_tables.py --check    # fail if a number is not in its overview rows
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

MAIN_TEX = Path(__file__).resolve().parents[1] / "main.tex"
SHORT, FULL = (r"\label{tab:glance-sim}", r"\label{tab:glance-hw}"), r"\begin{supplement}{overview}"


def rows(tabular: str) -> list[list[str]]:
    """The rows of a tabular body as lists of cells, rules and spacing left out."""
    body = re.sub(r"\\(toprule|midrule|bottomrule|addlinespace)(\[[^\]]*\])?", "", tabular)
    cells = [[" ".join(cell.split()) for cell in row.split("&")] for row in body.split(r"\\")]
    return [row for row in cells if len(row) > 1]


def tabulars(text: str) -> list[str]:
    return re.findall(r"\\begin\{tabular\}\{[^\n]*\n(.*?)\\end\{tabular\}", text, flags=re.S)


def numbers(text: str) -> list[str]:
    """Every number of a cell, in one spelling: no thin space, no reference, no command."""
    text = re.sub(r"\\(ref|cite)\{[^}]*\}", " ", text).replace(r"\,", "").replace("{,}", "")
    text = re.sub(r"\(E[0-9][^)]*\)|\bE[0-9]+\b", " ", text)           # script numbers are not results
    return re.findall(r"\d+(?:\.\d+)?", text)


def load() -> tuple[list[list[str]], list[list[str]]]:
    text = MAIN_TEX.read_text(encoding="utf-8")
    short = []
    for label in SHORT:
        at = text.index(label)
        short += rows(tabulars(text[text.rindex(r"\begin{table*}", 0, at):at])[0])[1:]   # without the header
    start = text.index(FULL)
    full = [row for body in tabulars(text[start:text.index(r"\end{supplement}", start)]) for row in rows(body)]
    return short, full


def partners(row: list[str], full: list[list[str]]) -> list[list[str]]:
    """The overview rows of the same experiment."""
    section = re.search(r"\\ref\{(sec:res-[a-z0-9]+)\}", row[0])
    rounds = re.search(r"Rounds?~([0-9A-C, ]+)$", row[0])
    if rounds:
        wanted = {name.strip() for name in rounds.group(1).split(",")}
        return [other for other in full if re.match(r"([0-9]+[A-C]?) \(E", other[0])
                and re.match(r"([0-9]+[A-C]?) \(E", other[0]).group(1) in wanted]
    return [other for other in full if section and "{" + section.group(1) + "}" in other[0]]


def main() -> None:
    short, full = load()
    missing, total = [], 0
    for row in short:
        held = partners(row, full)
        there = {n for other in held for cell in other for n in numbers(cell)}
        mine = [n for cell in row for n in numbers(cell)]
        total += len(mine)
        gone = [n for n in mine if n not in there]
        name = re.search(r"\\textbf\{([^}]*)\}", row[0]).group(1)
        if not held:
            missing.append(f"{name}: no overview row found")
        missing += [f"{name}: {n}" for n in gone]
        if "--check" not in sys.argv:
            print(f"{name}: {len(held)} overview row(s); numbers {', '.join(mine)}")
    if "--check" in sys.argv:
        for line in missing:
            print(f"NOT IN THE OVERVIEW TABLES: {line}")
        print(f"{total - len([m for m in missing if 'no overview row' not in m])} of {total} numbers of the two tables "
              f"of the experiments at a glance stand in the overview rows of the same experiment ({len(short)} rows)")
        raise SystemExit(1 if missing else 0)


if __name__ == "__main__":
    main()
