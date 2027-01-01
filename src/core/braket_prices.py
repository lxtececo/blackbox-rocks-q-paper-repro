"""What the devices of Amazon Braket cost, what they take in one task, and the limit of a job.

No account and no credential is needed here: ``core.braket_session`` opens a device, and this module prices what is
sent to it. Every cost is rounded up to the cent, once for a whole run."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Optional

#: Fee of one task on a device. It is on Amazon's price list, not in the device properties.
TASK_FEE_USD = 0.30

#: Limit of one job when the caller states none (``optimization_config.max_cost_usd``).
DEFAULT_JOB_LIMIT_USD = 25.0


class BudgetExceeded(ValueError):
    """A submit would cost more than the stated limit."""


@dataclass(frozen=True)
class BraketDevice:
    """A device of the account, with the figures the service listed when the entry was written."""

    key: str
    arn: str
    provider: str
    kind: str            # "gate" or "analog"
    usd_per_shot: float
    min_shots: int
    #: Shots of one circuit, and of all circuits of one paid task together.
    max_shots: int
    max_task_shots: int


# Read from the service on 1 January 2027; the price of a shot stands on Amazon's price list as well.
DEVICES: dict[str, BraketDevice] = {
    d.key: d for d in (
        BraketDevice("ionq-forte-1", "arn:aws:braket:us-east-1::device/qpu/ionq/Forte-1",
                     "IonQ", "gate", 0.08, 100, 5000, 100_000),
        BraketDevice("ionq-forte-enterprise-1", "arn:aws:braket:us-east-1::device/qpu/ionq/Forte-Enterprise-1",
                     "IonQ", "gate", 0.08, 100, 5000, 100_000),
        BraketDevice("quera-aquila", "arn:aws:braket:us-east-1::device/qpu/quera/Aquila",
                     "QuEra", "analog", 0.01, 1, 1000, 1000),
        BraketDevice("iqm-garnet", "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet",
                     "IQM", "gate", 0.00145, 1, 20000, 200_000),
        BraketDevice("iqm-emerald", "arn:aws:braket:eu-north-1::device/qpu/iqm/Emerald",
                     "IQM", "gate", 0.0016, 1, 50000, 200_000),
        BraketDevice("rigetti-cepheus", "arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q",
                     "Rigetti", "gate", 0.000425, 10, 50000, 200_000),
        BraketDevice("aqt-ibex", "arn:aws:braket:eu-north-1::device/qpu/aqt/Ibex-Q1",
                     "AQT", "gate", 0.0235, 1, 2000, 10_000),
    )
}


def cents_up(usd: float) -> float:
    """Dollars rounded up to the cent. The form of a run rounds in the same way (``frontend/src/lib/useDeviceRun.js``)."""
    return math.ceil(100.0 * usd - 1e-6) / 100.0


def task_usd(tasks: int, shots: int, usd_per_shot: float, task_fee: float = TASK_FEE_USD) -> float:
    """Dollars for ``tasks`` tasks with ``shots`` shots in all, not rounded."""
    if tasks < 0 or shots < 0:
        raise ValueError("tasks and shots must not be negative")
    return tasks * task_fee + shots * usd_per_shot


def submit_cost(tasks: int, shots_per_task: int, usd_per_shot: float, task_fee: float = TASK_FEE_USD) -> float:
    """Dollars for ``tasks`` tasks of ``shots_per_task`` shots each, rounded up to the cent."""
    return cents_up(task_usd(tasks, tasks * shots_per_task, usd_per_shot, task_fee))


def require_within(cost_usd: float, limit_usd: float, what: str = "this submit") -> None:
    """Refuse a submit above the limit, with both figures in the message."""
    if cost_usd > limit_usd + 1e-9:
        raise BudgetExceeded(
            f"{what} would cost up to USD {cost_usd:.2f}, above the limit of USD {limit_usd:.2f}; "
            "state a higher limit (max_cost_usd) or reduce shots or iterations"
        )


def job_limit(optimization_config: Optional[dict[str, Any]]) -> float:
    """The limit of one job: the caller's ``max_cost_usd``, else the default."""
    stated = (optimization_config or {}).get("max_cost_usd")
    if stated is None:
        return float(os.getenv("BRAKET_JOB_LIMIT_USD", DEFAULT_JOB_LIMIT_USD))
    limit = float(stated)
    if limit <= 0:
        raise ValueError("max_cost_usd must be positive")
    return limit


def read_device(device: Any) -> dict[str, Any]:
    """What the service says about a device (``braket.aws.AwsDevice``): a free call."""
    service = device.properties.service
    cost = getattr(service, "deviceCost", None)
    shots = tuple(getattr(service, "shotsRange", None) or ())
    return {
        "arn": device.arn,
        "name": device.name,
        "provider": device.provider_name,
        "status": device.status,
        "usd_per_unit": float(cost.price) if cost is not None else None,
        "unit": str(cost.unit) if cost is not None else None,
        "min_shots": int(shots[0]) if len(shots) == 2 else None,
        "max_shots": int(shots[1]) if len(shots) == 2 else None,
    }


def usd_per_shot(device: Any) -> float:
    """The device's price of one shot as the service states it."""
    facts = read_device(device)
    if facts["usd_per_unit"] is None or facts["unit"] != "shot":
        raise ValueError(f"{facts['name']} states no price per shot (unit: {facts['unit']})")
    return float(facts["usd_per_unit"])


class MeteredDevice:
    """A device whose every task is priced first, refused above the limit and written to the folder."""

    def __init__(self, device: Any, *, usd_per_shot: float, limit_usd: float,
                 s3_folder: Optional[tuple[str, str]] = None, task_fee: float = TASK_FEE_USD) -> None:
        self._device = device
        self.usd_per_shot = float(usd_per_shot)
        self.limit_usd = float(limit_usd)
        self.s3_folder = s3_folder
        self.task_fee = float(task_fee)
        self.tasks = 0
        self.shots = 0

    @property
    def spent_usd(self) -> float:
        return cents_up(task_usd(self.tasks, self.shots, self.usd_per_shot, self.task_fee))

    def run(self, task_specification: Any, *args: Any, shots: int, **kwargs: Any) -> Any:
        cost = cents_up(task_usd(self.tasks + 1, self.shots + int(shots), self.usd_per_shot, self.task_fee))
        require_within(cost, self.limit_usd, f"task {self.tasks + 1} of this job")
        if self.s3_folder is not None:
            kwargs.setdefault("s3_destination_folder", self.s3_folder)
        task = self._device.run(task_specification, *args, shots=int(shots), **kwargs)
        self.tasks += 1
        self.shots += int(shots)
        return task

    def summary(self) -> dict[str, Any]:
        return {"tasks": self.tasks, "shots": self.shots, "cost_usd": self.spent_usd, "limit_usd": self.limit_usd}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._device, name)

    def __str__(self) -> str:
        return str(self._device)


__all__ = [
    "BraketDevice", "BudgetExceeded", "DEFAULT_JOB_LIMIT_USD", "DEVICES", "MeteredDevice", "TASK_FEE_USD", "cents_up", "job_limit",
    "read_device", "require_within", "submit_cost", "task_usd", "usd_per_shot",
]
