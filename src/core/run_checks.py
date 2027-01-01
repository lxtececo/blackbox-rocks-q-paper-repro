"""Two blocks that every workspace returns in one form, so that one component draws them.

``controls``  How good the answer is at each stage of the run, next to random words that take
              the same steps: as many words as the run looked at, and the passes that are finished
              within the time of the run. Repair and local search are strong. Where random words
              end at the same answer, the run does not show that its sampler was needed. One run
              cannot show which step made the answer.
``effort``    What the run has counted: samples, evaluations, time, and the rule that ended it. A
              read, a shot and a sweep are different amounts of work, so each is named.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

#: The control with equal time stops here, also for a run that took longer.
CONTROL_SECONDS = 10.0

#: Values that differ by less are the same number, apart from rounding in floating point.
_SAME = 1e-9


def count(number: float) -> str:
    """A number with thousands separators."""
    return f"{number:,.0f}"


def seconds(value: float) -> str:
    """A duration with the decimals its size calls for."""
    if value < 0.095:
        return f"{1000 * value:.0f} ms" if value >= 0.0005 else "under 1 ms"
    return f"{value:.1f} s" if value < 100 else f"{value:,.0f} s"


def plural(number: int, word: str) -> str:
    return f"{count(number)} {word}{'' if number == 1 else 's'}"


def listed(parts: Sequence[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + f" and {parts[-1]}"


class Timed(NamedTuple):
    """The passes of a control within a time. Only a pass that was finished in time counts."""

    best: Optional[Any]  # the cheapest of them; None when no pass was finished in time
    finished: int
    seconds: float  # when the last one that counts was finished
    made: List[Tuple[float, Any]]  # when each pass was finished and its cost, in order; the last one can be late


def passes_in_time(budget_s: float, first: Any, first_s: float, once: Callable[[int], Any], cost: Callable[[Any], Any]) -> Timed:
    """The cheapest of the passes that are finished within ``budget_s``.

    ``first`` was made before and took ``first_s``; the clock starts where it started. ``once(k)``
    makes pass ``k`` from words of its own. The caller measures the run from the same start to the
    same finish as a pass.
    """
    started = time.monotonic() - first_s
    best, finished, last, made = None, 0, 0.0, []
    plan, at = first, first_s
    while True:
        made.append((at, cost(plan)))
        if at > budget_s:
            break
        best = plan if best is None or cost(plan) < cost(best) else best
        finished, last = finished + 1, at
        if time.monotonic() - started >= budget_s:
            break
        plan = once(len(made))
        at = time.monotonic() - started
    return Timed(best, finished, last, made)


def time_label(budget_s: float, run_s: float, timed: Timed, one: str = "pass", many: str = "passes") -> str:
    """Sub-label of the column with equal time: the limit, and what was finished within it."""
    limit = "same time" if budget_s >= run_s else f"up to {seconds(budget_s)}"
    if not timed.finished:
        return f"{limit}, no {one} was finished"
    return f"{limit}, {count(timed.finished)} {one if timed.finished == 1 else many} finished in {seconds(timed.seconds)}"


def cell(value: Optional[float] = None, text: Optional[str] = None, valid: bool = True) -> Dict[str, Any]:
    """One entry of the table: a number, or words where a number would mislead. ``valid`` is False for an answer that breaks a rule."""
    return {"value": None if value is None else round(float(value), 6), "text": text, "valid": bool(valid)}


def controls_block(
    *,
    measure: str,
    better: str,
    digits: int,
    columns: Sequence[Dict[str, str]],
    rows: Sequence[Dict[str, Any]],
    reading: str,
    reference: Optional[Dict[str, Any]] = None,
    unit: str = "",
    title: str = "Compared through the same steps",
) -> Dict[str, Any]:
    """``columns``: key, label and sub-label; ``rows``: label and one :func:`cell` per column key."""
    return {
        "title": title,
        "measure": measure, "better": better, "digits": digits, "unit": unit, "columns": list(columns), "rows": list(rows),
        "reference": reference, "reading": reading,
    }


def effort_row(label: str, run: str, other: Optional[str] = None, note: Optional[str] = None) -> Dict[str, Any]:
    """One line of the card: what was counted, for the run and for what it is compared with."""
    return {"label": label, "run": run, "other": other, "note": note}


def effort_block(rows: Sequence[Optional[Dict[str, Any]]], other_label: Optional[str] = None) -> Dict[str, Any]:
    return {"rows": [row for row in rows if row], "other_label": other_label}


def reading_of(
    run: float, by_number: Optional[float], by_time: Optional[float], *, what: str, better: str = "lower", digits: int = 1,
) -> str:
    """One sentence: where the answer of the run stands against the better of its controls. It compares and does not explain."""
    sign, side = (1.0, "below") if better == "lower" else (-1.0, "above")
    others = [(sign * value, value, which) for value, which in ((by_number, "with the same number of words"), (by_time, "in the same time")) if value is not None]
    if not others:
        return "There is no answer from random words to compare with."
    _, other, which = min(others, key=lambda entry: entry[0])
    gain = sign * (other - run)
    base = abs(other if gain > 0 else run)  # the value the sentence compares with
    change = 100.0 * gain / base if base else 0.0
    if abs(gain) <= _SAME * max(1.0, base):
        return f"Random words through the same steps end at the same {what}."
    if abs(change) < 0.5 * 10.0 ** -digits:
        return f"Random words through the same steps end within {10.0 ** -digits:g}% of the {what} of this run."
    if change > 0:
        return f"The {what} of this run is {change:.{digits}f}% {side} the best one from random words through the same steps."
    return f"Random words through the same steps end {-change:.{digits}f}% {side} the {what} of this run, {which}."


def artifact_of(block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The last row of the table as a bar chart for Job History, with the reference where there is one."""
    row = block["rows"][-1]
    bars: List[Tuple[str, float]] = [
        (column["label"] + (f", {column['sub']}" if column.get("sub") else ""), row["cells"][column["key"]]["value"])
        for column in block["columns"] if row["cells"].get(column["key"], {}).get("value") is not None
    ]
    if block.get("reference") and block["reference"].get("value") is not None:
        bars.append((block["reference"]["label"], block["reference"]["value"]))
    if len(bars) < 2:
        return None
    unit = f" ({block['unit']})" if block["unit"] else ""
    return {
        "name": "controls", "kind": "comparison", "title": f"{row['label']}: this run and random words", "stage": "post", "format": "chartjs",
        "spec": {
            "type": "bar",
            "data": {"labels": [label for label, _ in bars], "datasets": [{
                "label": f"{block['measure']}{unit}, {block['better']} is better", "data": [round(value, block["digits"]) for _, value in bars],
                "backgroundColor": ["rgba(124, 58, 237, 0.75)"] + ["rgba(148, 163, 184, 0.75)"] * (len(bars) - 1),
            }]},
            "options": {"scales": {"y": {"title": {"display": True, "text": f"{block['measure']}{unit}"}}}},
        },
    }


#: What the lines of the step in Job History mean; a line of the card can bring its own note.
_NOTES = {
    "reading": "Where the run stands against its controls, in one sentence.",
    "Time": "Time of the run without its comparisons, next to that of the reference.",
    "Stopped when": "The rule that ended the search.",
}


def notes_of(effort: Dict[str, Any], controls: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    own = {row["label"]: row["note"] or _NOTES.get(row["label"]) for row in effort["rows"]}
    return {**({"reading": _NOTES["reading"]} if controls else {}), **{label: note for label, note in own.items() if note}}


def lines_of(effort: Dict[str, Any]) -> Dict[str, str]:
    """The card as plain lines, for the details of a step in Job History."""
    other = effort.get("other_label")
    return {
        row["label"]: row["run"] + (f"; {other}: {row['other']}" if other and row.get("other") else "") for row in effort["rows"]
    }
