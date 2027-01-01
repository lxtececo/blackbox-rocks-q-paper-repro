"""Measured circuits on the gate devices of Amazon Braket.

Up to 100 circuits travel as one program set, which is one paid task. The largest cost of a run is
known, and held against its limit, before anything is sent. A device that is closed is refused at once,
with its next opening time: a task would otherwise wait for hours in the queue and hold a worker."""

from __future__ import annotations

import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import groupby
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from core.braket_prices import DEVICES, MeteredDevice, cents_up, job_limit, read_device, require_within, task_usd
from core.hardware_platforms import CIRCUITS_PER_TASK, PLATFORMS, HardwarePlatform
from core.optimizers.quantum.shared.circuit_groups import group
from core.optimizers.quantum.shared.circuit_runner import (
    MAX_WAIT_SECONDS,
    CircuitRunResult,
    HardwareUnavailableError,
    waited_too_long,
)

logger = logging.getLogger(__name__)

#: Gates that every gate device on Amazon Braket takes by name; the provider compiles them further.
BASIS_GATES = ["h", "rx", "ry", "rz", "cx"]

_WEEKDAYS = ("MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY")
_DAY_GROUPS = {"EVERYDAY": range(7), "WEEKDAYS": range(5), "WEEKENDS": range(5, 7), "WEEKEND": range(5, 7)}


@dataclass(frozen=True)
class TaskLimits:
    """What the device accepts in one task."""

    circuits: int
    min_shots: int
    #: Shots of one circuit, and of all circuits of a program set together.
    max_shots: int
    max_set_shots: int


def task_limits(device: Any) -> TaskLimits:
    facts = read_device(device)
    circuits, set_shots = 1, 0
    for action, properties in (getattr(device.properties, "action", None) or {}).items():
        if "program_set" in str(getattr(action, "value", action)):
            circuits = int(getattr(properties, "maximumExecutables", None) or CIRCUITS_PER_TASK)
            set_shots = int(getattr(properties, "maximumTotalShots", None) or 0)
    top = facts["max_shots"] or 10_000
    return TaskLimits(circuits=max(1, circuits), min_shots=facts["min_shots"] or 1, max_shots=top,
                      max_set_shots=set_shots or top)


def repeats(shots: int, limits: TaskLimits) -> Tuple[int, int]:
    """``(copies, shots of each)``: a circuit with more shots than the device takes at once runs several times."""
    copies = max(1, -(-shots // limits.max_shots)) if limits.circuits > 1 else 1
    return copies, -(-shots // copies)


def split(circuits: int, shots: int, limits: TaskLimits, name: str) -> List[int]:
    """How many circuits each task carries. ValueError where the device takes no such task."""
    if circuits < 1:
        raise ValueError("there is no circuit to run")
    if shots > limits.max_shots:
        raise ValueError(f"{name} takes at most {limits.max_shots:,} shots for a circuit, {shots:,} were requested")
    each = max(1, min(limits.circuits, limits.max_set_shots // shots))
    sizes = [each] * (circuits // each) + ([circuits % each] if circuits % each else [])
    if min(sizes) * shots < limits.min_shots:
        raise ValueError(f"{name} takes at least {limits.min_shots:,} shots in a task, "
                         f"{min(sizes) * shots:,} were requested")
    return sizes


def next_opening(windows: Iterable[Any], now: datetime) -> Optional[datetime]:
    """Start of the first window after ``now``, from the hours the device lists (UTC)."""
    starts = []
    for window in windows or ():
        day = str(getattr(window.executionDay, "name", window.executionDay)).upper()
        days = _DAY_GROUPS.get(day) or ([_WEEKDAYS.index(day)] if day in _WEEKDAYS else [])
        for ahead in range(8):
            date = (now + timedelta(days=ahead)).date()
            start = datetime.combine(date, window.windowStartHour, tzinfo=timezone.utc)
            if date.weekday() in days and start > now:
                starts.append(start)
                break
    return min(starts, default=None)


def device_state(device: Any, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Whether a device takes jobs now, and otherwise when its hours begin."""
    now = now or datetime.now(timezone.utc)
    status = str(getattr(device, "status", "")).upper()
    if status == "ONLINE" and bool(getattr(device, "is_available", True)):
        return {"open": True, "status": status, "opens_at": None}
    opens = None
    if status in ("ONLINE", "PAUSED"):
        opens = next_opening(getattr(device.properties.service, "executionWindows", None), now)
    return {"open": False, "status": status, "opens_at": opens.isoformat() if opens else None}


def _closed_text(name: str, state: Dict[str, Any]) -> str:
    if state["opens_at"]:
        opens = datetime.fromisoformat(state["opens_at"])
        return f"{name} is closed now, its next hours begin on {opens:%A, %d %B at %H:%M} UTC"
    return f"{name} is {state['status'].lower() or 'not available'}"


def first_open(arns: Sequence[str], label: str, max_cost_usd: Optional[float] = None) -> Any:
    """The first of these devices that takes jobs now, metered against the limit of the run."""
    from core.braket_session import VENDOR, metered_device
    from core.quantum_credential_context import current_credential

    credential = current_credential(VENDOR)
    if max_cost_usd is not None and (credential is None or credential.source != "tenant"):
        max_cost_usd = min(float(max_cost_usd), job_limit(None))  # the platform pays: its own limit holds
    closed = []
    for arn in arns:
        try:
            device = metered_device(arn, max_tasks=0, shots=0, optimization_config={"max_cost_usd": max_cost_usd})
        except Exception as exc:  # noqa: BLE001 - account, region or service: named to the user
            raise HardwareUnavailableError(f"{label} on Amazon Braket is unavailable: {exc}") from exc
        state = device_state(device)
        if state["open"]:
            return device
        closed.append(_closed_text(_name(device), state))
    raise HardwareUnavailableError(f"{'; '.join(closed)}. Nothing was sent.")


def open_device(entry: HardwarePlatform, max_cost_usd: Optional[float] = None) -> Any:
    """The device of a platform that runs a job now."""
    return first_open([DEVICES[key].arn for key in entry.braket_devices], entry.label, max_cost_usd)


def _name(device: Any) -> str:
    """Maker and device; the listing names some devices with their maker already."""
    maker, name = str(getattr(device, "provider_name", "") or ""), str(device.name)
    return name if name.lower().startswith(maker.lower()) else f"{maker} {name}"


def _priced(device: Any, name: str, circuits: int, shots: int) -> Tuple[List[int], float, int, int]:
    """``(tasks, largest cost, copies of a circuit, shots of a copy)``; refused above the limit."""
    limits = task_limits(device)
    copies, each = repeats(shots, limits)
    sizes = split(circuits * copies, each, limits, name)
    cost = cents_up(task_usd(len(sizes), sum(sizes) * each, device.usd_per_shot, device.task_fee))
    require_within(cost, device.limit_usd, f"{circuits} circuit{'s' if circuits != 1 else ''} of {shots:,} shots on {name}")
    return sizes, cost, copies, each


def check_braket(platform: str, *, circuits: int, shots: int, min_qubits: int = 1,
                 max_cost_usd: Optional[float] = None) -> float:
    """Dollars a run costs at most, or the reason why it cannot be sent. Called before any training."""
    entry = _entry(platform, min_qubits)
    device = open_device(entry, max_cost_usd)
    return _priced(device, _name(device), circuits, shots)[1]


def _entry(platform: str, min_qubits: int) -> HardwarePlatform:
    entry = PLATFORMS[platform]
    if entry.qubits is not None and min_qubits > entry.qubits:
        raise HardwareUnavailableError(
            f"{entry.label} is too small: the circuit needs {min_qubits} qubits, the device has {entry.qubits}"
        )
    return entry


def to_braket(circuit: Any) -> Tuple[Any, List[Tuple[int, int]]]:
    """The circuit for the device and its (qubit, classical bit) pairs; measurements have to be final."""
    from core.optimizers.quantum.shared.qiskit_to_braket import qiskit_to_braket

    pairs: List[Tuple[int, int]] = []
    touched, measured = set(), set()
    for instruction in circuit.data:
        qubits = [circuit.find_bit(q).index for q in instruction.qubits]
        name = instruction.operation.name
        if name == "measure":
            pairs.append((qubits[0], circuit.find_bit(instruction.clbits[0]).index))
            measured.add(qubits[0])
        elif name != "barrier":
            if measured.intersection(qubits):
                raise ValueError("a gate after a measurement cannot run on this device")
            touched.update(qubits)
    if not pairs:
        raise ValueError("the circuit has no measurement")
    program = qiskit_to_braket(circuit)
    for qubit, _ in pairs:
        if qubit not in touched:
            program.rz(qubit, 0.0)  # a qubit without a gate is not part of the program
    for qubit, _ in pairs:
        program.measure(qubit)
    return program, pairs


@dataclass(frozen=True)
class Execution:
    """One circuit to measure: a program, the values of its inputs, its (qubit, bit) pairs and its place in the run."""

    program: Any
    names: Tuple[str, ...]
    values: Tuple[float, ...]
    pairs: List[Tuple[int, int]]
    index: int


def executions(circuits: Sequence[Any], copies: int = 1) -> List[Execution]:
    """The run in the order it is sent. Circuits that differ in angles only share one program."""
    from qiskit import transpile

    out: List[Execution] = []
    for entry in group(circuits):
        compiled = transpile(entry.template, basis_gates=BASIS_GATES, optimization_level=1)
        template, names, rows = entry.inputs(compiled, repeated=copies * len(entry.members) > 1)
        program, pairs = to_braket(template)
        for index, row in zip(entry.members, rows):
            out += [Execution(program, tuple(names), tuple(row), pairs, index)] * copies
    return out


def task_program(chunk: Sequence[Execution]) -> Any:
    """What one task runs: a circuit, or a program set in which a shared program is compiled once."""
    from braket.program_sets import CircuitBinding, ProgramSet

    if len(chunk) == 1:
        only = chunk[0]
        return only.program.make_bound_circuit(dict(zip(only.names, only.values))) if only.names else only.program
    parts: List[Any] = []
    for _, same in groupby(chunk, key=lambda e: id(e.program)):
        rows = list(same)
        if rows[0].names:
            parts.append(CircuitBinding(rows[0].program, {name: [r.values[k] for r in rows] for k, name in enumerate(rows[0].names)}))
        else:
            parts += [r.program for r in rows]
    return ProgramSet(parts)


def to_qiskit_counts(counts: Dict[str, int], measured_qubits: Sequence[int], pairs: Sequence[Tuple[int, int]],
                     width: int) -> Dict[str, int]:
    """Counts by classical register: Braket lists the measured qubits from left to right, Qiskit puts bit 0 last."""
    column = {int(qubit): k for k, qubit in enumerate(measured_qubits)}
    out: Dict[str, int] = {}
    for key, count in counts.items():
        word = ["0"] * width
        for qubit, bit in pairs:
            word[width - 1 - bit] = str(key)[column[qubit]]
        name = "".join(word)
        out[name] = out.get(name, 0) + int(count)
    return out


def send(device: Any, program: Any, shots: int) -> Any:
    """One task on a metered device, or a run on the local simulator."""
    wait = {"poll_timeout_seconds": MAX_WAIT_SECONDS} if isinstance(device, MeteredDevice) else {}
    return device.run(program, shots=shots, **wait)


def finished(task: Any, name: str) -> Any:
    """The result of a task; one that is still queued after the longest wait is cancelled."""
    result = task.result()
    if result is not None:
        return result
    state = str(getattr(task, "state", str)()).upper()
    if state == "RUNNING":
        result = task.result()
        if result is not None:
            return result
    if state in ("CREATED", "QUEUED"):
        task.cancel()
        raise waited_too_long(name)
    reason = ""
    try:
        reason = str(task.metadata().get("failureReason") or "")
    except Exception:  # noqa: BLE001 - the reason is an extra  # nosec B110
        pass
    raise HardwareUnavailableError(f"the task on {name} failed{': ' + reason if reason else ''}")


#: The boto3 session of the account that paid for the task whose results are being read.
_PAYER: ContextVar[Any] = ContextVar("braket_payer", default=None)


class _PayerStorage:
    """``boto3`` as the SDK's reader of program sets sees it.

    That reader opens the storage with the credential of the process (SDK 1.129). The results lie in the
    storage of the tenant whose account ran the task, which only the tenant's credential opens."""

    def client(self, *args: Any, **kwargs: Any) -> Any:
        import boto3

        return (_PAYER.get() or boto3).client(*args, **kwargs)


def _entries(task: Any, size: int, name: str, session: Any = None) -> List[Any]:
    """One measured entry for each circuit of a task."""
    from braket.tasks import program_set_quantum_task_result

    if not isinstance(program_set_quantum_task_result.boto3, _PayerStorage):
        program_set_quantum_task_result.boto3 = _PayerStorage()
    token = _PAYER.set(session)
    try:
        result = finished(task, name)
    finally:
        _PAYER.reset(token)
    if size == 1:
        return [result]
    entries = [result[p][k] for p in range(len(result)) for k in range(len(result[p]))]
    if len(entries) != size:
        raise HardwareUnavailableError(f"the task on {name} returned {len(entries)} of {size} circuits")
    for k, entry in enumerate(entries):
        if not hasattr(entry, "counts"):
            reason = getattr(getattr(entry, "failureMetadata", None), "failureReason", None) or "no reason given"
            raise HardwareUnavailableError(f"circuit {k + 1} of the task on {name} failed: {reason}")
    return entries


def run_braket(
    circuits: Sequence[Any],
    *,
    platform: str,
    shots: int,
    job_label: str,
    min_qubits: int,
    max_cost_usd: Optional[float] = None,
) -> CircuitRunResult:
    """Run the circuits on the device of ``platform`` and return their counts in Qiskit order."""
    entry = _entry(platform, min_qubits)
    started = time.monotonic()
    device = open_device(entry, max_cost_usd)
    name = _name(device)
    sizes, cost, copies, each = _priced(device, name, len(circuits), int(shots))

    queue = executions(circuits, copies)
    logger.info("[circuit-runner] braket real device=%s circuits=%d shots=%d tasks=%d usd=%.2f label=%s",
                name, len(circuits), shots, len(sizes), cost, job_label)

    tasks, vendor_runs, start = [], [], 0
    for size in sizes:
        task = send(device, task_program(queue[start:start + size]), each * size)
        start += size
        tasks.append((task, size))
        arn = str(getattr(task, "id", "") or "")
        if arn.startswith("arn:"):
            vendor_runs.append({
                "vendor": "braket",
                "vendor_label": "AWS Braket",
                "job_id": arn,
                "stage": job_label if len(sizes) == 1 else f"{job_label} #{len(tasks)}",
                "backend": name,
                "region": arn.split(":")[3] or "us-east-1",
                "submitted_at": datetime.now(timezone.utc).isoformat(),
            })

    counts: List[Dict[str, int]] = [{} for _ in circuits]
    done = 0
    payer = getattr(getattr(device, "aws_session", None), "boto_session", None)
    for task, size in tasks:
        for measured in _entries(task, size, name, payer):
            sent = queue[done]
            done += 1
            raw = measured.measurement_counts if size == 1 else measured.counts
            read = to_qiskit_counts(raw, measured.measured_qubits, sent.pairs, circuits[sent.index].num_clbits)
            for word, count in read.items():
                counts[sent.index][word] = counts[sent.index].get(word, 0) + count
    return CircuitRunResult(
        counts=counts,
        backend_name=name,
        platform=platform,
        execution_mode="real",
        shots=each * copies,
        elapsed_ms=int((time.monotonic() - started) * 1000),
        vendor_runs=vendor_runs,
        cost=device.summary(),
    )


__all__ = [
    "BASIS_GATES", "Execution", "TaskLimits", "check_braket", "device_state", "executions", "finished", "first_open", "next_opening",
    "open_device", "repeats", "run_braket", "send", "split", "task_limits", "task_program", "to_braket", "to_qiskit_counts",
]
