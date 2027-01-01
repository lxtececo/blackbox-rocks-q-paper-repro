"""The devices a run can be sent to: one table for every workspace.

A platform is what a request names. It says which device answers, whose account pays and how many
qubits a circuit may use. The prices of Amazon Braket devices are those of ``core.braket_prices``;
the runner reads the listed price again before anything is sent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

from core.braket_prices import DEFAULT_JOB_LIMIT_USD, DEVICES, TASK_FEE_USD, cents_up, task_usd

GATE = "gate"
ANNEALING = "annealing"
ANALOG = "analog"

#: The day the prices and widths below were compared with what the devices list.
PRICES_READ = "1 January 2027"

#: Circuits that travel in one paid Amazon Braket task (a program set).
CIRCUITS_PER_TASK = 100

#: Highest cost limit a single run may name.
MAX_JOB_LIMIT_USD = 1_000.0


@dataclass(frozen=True)
class HardwarePlatform:
    """One entry of a device picker."""

    key: str
    label: str
    model: str
    technology: str
    #: Widest circuit. For IBM the narrowest machine a job can land on; ``None``: not a fixed number.
    qubits: Optional[int]
    #: Name of the stored credential, and of the account that is billed.
    vendor: str
    account: str
    #: Keys of ``braket_prices.DEVICES``; the first one that is open runs the job.
    braket_devices: tuple[str, ...] = ()


PLATFORMS: Dict[str, HardwarePlatform] = {
    p.key: p for p in (
        HardwarePlatform("ibm", "IBM Quantum", GATE, "superconducting", 127, "ibm_quantum", "IBM Quantum"),
        HardwarePlatform("ionq", "IonQ", GATE, "trapped ions", 36, "ionq", "IonQ"),
        HardwarePlatform("ionq-braket", "IonQ Forte", GATE, "trapped ions", 36, "aws_braket", "Amazon Braket",
                         ("ionq-forte-1", "ionq-forte-enterprise-1")),
        HardwarePlatform("iqm", "IQM Garnet", GATE, "superconducting", 20, "aws_braket", "Amazon Braket",
                         ("iqm-garnet",)),
        HardwarePlatform("iqm-emerald", "IQM Emerald", GATE, "superconducting", 54, "aws_braket", "Amazon Braket",
                         ("iqm-emerald",)),
        HardwarePlatform("rigetti", "Rigetti Cepheus", GATE, "superconducting", 107, "aws_braket", "Amazon Braket",
                         ("rigetti-cepheus",)),
        HardwarePlatform("aqt", "AQT Ibex", GATE, "trapped ions", 12, "aws_braket", "Amazon Braket",
                         ("aqt-ibex",)),
        HardwarePlatform("dwave", "D-Wave Leap", ANNEALING, "superconducting annealer", None, "dwave", "D-Wave Leap"),
        HardwarePlatform("quera", "QuEra Aquila", ANALOG, "neutral atoms", 256, "aws_braket", "Amazon Braket",
                         ("quera-aquila",)),
    )
}

#: Every device that runs measured circuits, in the order of the pickers.
GATE_PLATFORMS: tuple[str, ...] = tuple(k for k, p in PLATFORMS.items() if p.model == GATE)
BRAKET_GATE_PLATFORMS: tuple[str, ...] = tuple(k for k in GATE_PLATFORMS if PLATFORMS[k].braket_devices)


def platform_for(key: Optional[str]) -> Optional[HardwarePlatform]:
    return PLATFORMS.get((key or "").strip().lower())


def braket_price(entry: HardwarePlatform) -> Dict[str, Any]:
    """Price and limits of a platform's devices. The run goes to the first open one, so the highest price and the
    tightest limits count."""
    devices = [DEVICES[key] for key in entry.braket_devices]
    return {
        "task_fee_usd": TASK_FEE_USD,
        "usd_per_shot": max(d.usd_per_shot for d in devices),
        "min_shots": max(d.min_shots for d in devices),
        "max_shots": min(d.max_shots for d in devices),
        "max_task_shots": min(d.max_task_shots for d in devices),
        "circuits_per_task": CIRCUITS_PER_TASK,
    }


def braket_usd(entry: HardwarePlatform, circuits: int, shots: int) -> float:
    """Dollars of a run at the prices of the table, not rounded, with the tasks the runner splits it into.

    A circuit with more shots than the device takes at once runs several times, and a task holds a limited number of
    circuits and of shots (``braket_runner.repeats`` and ``split``)."""
    price = braket_price(entry)
    copies = max(1, -(-shots // price["max_shots"]))
    each = -(-shots // copies)
    in_one_task = max(1, min(price["circuits_per_task"], price["max_task_shots"] // max(1, each)))
    tasks = -(-circuits * copies // in_one_task)
    return task_usd(tasks, circuits * copies * each, price["usd_per_shot"])


def largest_cost_usd(platform: Optional[str], circuits: int, shots: int) -> Optional[float]:
    """Dollars of ``circuits`` circuits of ``shots`` shots at the prices of the table, rounded up to the cent.

    ``None`` where the provider bills by another rule than a price per shot.
    """
    entry = platform_for(platform)
    if entry is None or not entry.braket_devices or circuits < 1:
        return None
    return cents_up(braket_usd(entry, circuits, shots))


def catalogue(keys: Iterable[str]) -> List[Dict[str, Any]]:
    """The entries of a device picker, for the front end."""
    entries = []
    for key in keys:
        p = PLATFORMS[key]
        entry: Dict[str, Any] = {
            "id": p.key, "label": p.label, "model": p.model, "technology": p.technology,
            "qubits": p.qubits, "account": p.account, "credential": p.vendor,
        }
        if p.braket_devices:
            entry["price"] = {**braket_price(p), "job_limit_usd": DEFAULT_JOB_LIMIT_USD, "read_on": PRICES_READ}
        entries.append(entry)
    return entries


__all__ = [
    "ANALOG", "ANNEALING", "BRAKET_GATE_PLATFORMS", "CIRCUITS_PER_TASK", "GATE", "GATE_PLATFORMS",
    "HardwarePlatform", "MAX_JOB_LIMIT_USD", "PLATFORMS", "PRICES_READ", "catalogue", "largest_cost_usd",
    "platform_for",
]
