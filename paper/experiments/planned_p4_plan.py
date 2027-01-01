"""The figures that the paper quotes on the planned experiment P4 (Section "Planned experiments").

P4 sends the site-selection instances of E11 to a neutral-atom device, in layouts that the device can
hold. Its plan is the script e40_aquila_site_selection.py; ``--plan`` of that script writes the plan
file that is read here, next to the stored figures of the device and the stored survey with the fee
of a task. Reads no device result and sends no job. Usage::

    python planned_p4_plan.py            # the phrases quoted in the paper
    python planned_p4_plan.py --check    # fail if main.tex does not quote them
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from hardware_ion_tables import power_of_ten

HERE = Path(__file__).resolve().parent
PLAN = HERE / "results" / "e40_aquila_site_selection_plan.json"
CAPABILITIES = HERE / "results" / "e40_aquila_capabilities.json"
SURVEY = HERE / "results" / "braket_device_survey_20261229.json"
MAIN_TEX = HERE.parent / "main.tex"
WORDS = {3: "three", 4: "four"}


def thousands(number: int) -> str:
    return f"{number:,}".replace(",", r"\,")


def quoted() -> dict:
    """Phrases of the main text and of the Supplementary Information on P4, built from the plan file."""
    plan = json.loads(PLAN.read_text())
    properties = json.loads(CAPABILITIES.read_text())["properties"]
    fee, price = json.loads(SURVEY.read_text())["task_fee_usd"], properties["service"]["deviceCost"]["price"]
    tasks = plan["order_of_the_tasks"]                       # [task, program, shots] in the order of sending
    calibration = [row for row in tasks if row[0] in plan["calibration"]]
    repeats = [row for row in tasks if row[0] != row[1]]
    main = [row for row in tasks if row not in calibration and row not in repeats]
    shots, cost = sum(row[2] for row in tasks), len(tasks) * fee + sum(row[2] for row in tasks) * price
    instances, zero, tuned = plan["instances"], plan["step_zero"], plan["tuning"]
    arms = len(main) // len(instances)
    as_they_are, moves = plan["layouts_as_they_are"], zero["largest_move_um"]
    at = {row["ratio"]: row["raw_optimal"]["mean"] for row in tuned["curve"]}
    best, old = tuned["best_ratio"], tuned["ratio_of_e11"]
    sim, noisy = zero["simulator_on_the_layouts_for_the_device"], zero["simulator_with_the_listed_readout_errors"]
    both, errors = zero["simulator_between_mappings"]["static against tuned"], zero["listed_errors"]
    chance = zero["chance_that_a_test_rejects_with_the_listed_readout_errors"]
    reference = {row[arm]["simulator"]["shots"] for row in instances for arm in ("static", "tuned", "e11ratio")}
    assert len({row[2] for row in main}) == len({row[2] for row in calibration}) == len(reference) == 1
    assert as_they_are["within_the_limits"] == 0 and len(repeats) == 4 * arms and tuned["instances"] == len(instances)
    assert f"{chance['T1a']:.2f}" == f"{chance['T1b']:.2f}" and len(chance) == 4
    return {
        "table, cost": f"{len(tasks)} tasks and {thousands(shots)} shots cost {cost:.2f}",
        "cost, programs": f"{len(main)} programs of {main[0][2]} shots, the {len(instances)} instances in "
                          f"{WORDS[arms]} mappings",
        "cost, repeats": f"the {len(repeats)} programs of the first four instances a second time",
        "cost, calibration": f"{WORDS[len(calibration)]} calibration tasks of {calibration[0][2]} shots",
        "cost, sum": f"${len(tasks)} \\times {fee:.2f} + {shots:,} \\times {price:g} = {cost:.2f}$".replace(",", "{,}"),
        "layouts as they are": f"none of the {as_they_are['break_the_row_rule']} layouts of the {len(instances)} held-out "
                               "instances is within the limits",
        "moves": f"the largest move of an atom is {moves['largest']:.1f}\\,$\\mu$m, the median over the layouts "
                 f"{moves['median']:.1f}\\,$\\mu$m",
        "reference": f"with {thousands(reference.pop())} shots for each program",
        "tuning": f"which is {best:g} (a mean share of {at[best]:.2f}, against {at[old]:.2f} at the ratio {old:g}",
        "tuning instances": f"on its {tuned['instances']} tuning instances",
        "second control": f"{sim['e11ratio']['raw_optimal']['mean']:.2f} at the ratio {old:g} and "
                          f"{sim['tuned']['raw_optimal']['mean']:.2f} at the ratio {best:g}",
        "tests": f"{WORDS[len(chance)]} two-sided Wilcoxon",
        "simulator, optimal": f"{sim['static']['raw_optimal']['mean']:.2f} for the static and "
                              f"{sim['tuned']['raw_optimal']['mean']:.2f} for the tuned mapping "
                              f"($p = {both['raw_optimal']['wilcoxon_p']:.2f}$)",
        "simulator, independent": f"{sim['static']['raw_independent']['mean']:.3f} against "
                                  f"{sim['tuned']['raw_independent']['mean']:.3f} "
                                  f"($p = {power_of_ten(both['raw_independent']['wilcoxon_p'])}$)",
        "listed errors": rf"read as excited in {100 * errors['ground_read_as_excited']:g}\% of the cases and an excited "
                         rf"atom as ground in {100 * errors['excited_read_as_ground']:g}\%",
        "with the listed errors, optimal": f"the mean raw optimal shares are {noisy['static']['raw_optimal']['mean']:.2f} "
                                           f"and {noisy['tuned']['raw_optimal']['mean']:.2f}",
        "with the listed errors, independent": "the mean raw independent shares "
                                               f"{noisy['static']['raw_independent']['mean']:.2f} and "
                                               f"{noisy['tuned']['raw_independent']['mean']:.2f}",
        "chances": f"would reject with a chance of {chance['T1a']:.2f} each, the test between the mappings on the "
                   f"optimal share with {chance['T2']:.2f}, and the one on the independent share with {chance['T3']:.2f}",
    }


def main() -> None:
    phrases = quoted()
    if "--check" in sys.argv:
        text = " ".join(MAIN_TEX.read_text().split())
        missing = [f"{name}: {phrase}" for name, phrase in phrases.items() if phrase not in text]
        for line in missing:
            print(f"NOT IN main.tex: {line}")
        print(f"{len(phrases) - len(missing)} of {len(phrases)} figures of the planned experiment P4 are quoted in main.tex")
        raise SystemExit(1 if missing else 0)
    for name, phrase in phrases.items():
        print(f"% {name}: {phrase}")


if __name__ == "__main__":
    main()
