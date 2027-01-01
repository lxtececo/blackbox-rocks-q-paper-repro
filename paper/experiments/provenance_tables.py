"""The rows of the table of results whose recorded commit does not hold their script, from the result of E42.

A result file names the commit that was checked out when it was written. Some experiments were run before their
script was committed; the script is in a later commit. Rehearsals of device jobs (dry runs, noise models) are counted
and not listed.

Usage: provenance_tables.py [--check]
  --check   fails if a row is not in main.tex
"""

from __future__ import annotations

import json
import re
import sys

from common import RESULTS

REHEARSAL = re.compile(r"dryrun|dry_run|noisesim|_noise_\d|quick")


def tt(text: str) -> str:
    return "\\texttt{" + text.replace("_", "\\_") + "}"


def rows() -> list[str]:
    found = json.loads((RESULTS / "e42_corrected_statistics.json").read_text())["producers"]["results_whose_commit_lacks_it"]
    listed = {name: r for name, r in found.items() if not REHEARSAL.search(name)}
    out = [f"{tt(name.removesuffix('.json'))} & {tt(r['recorded_commit'])} & {tt(r['first_commit_with_the_script'])} \\\\"
           for name, r in sorted(listed.items(), key=lambda item: (int(re.match(r"e(\d+)", item[0]).group(1)), item[0]))]
    return [*out, f"Rehearsals of device jobs & \\multicolumn{{2}}{{l}}{{{len(found) - len(listed)} files, listed in the result of E42}} \\\\"]


def main(argv: list[str]) -> int:
    if "--check" not in argv:
        print("\n".join(rows()))
        return 0
    text = (RESULTS.parent.parent / "main.tex").read_text()
    missing = [row for row in rows() if row not in text]
    print("\n".join(f"NOT IN main.tex: {row}" for row in missing) or f"{len(rows())} of {len(rows())} generated rows are in main.tex")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
