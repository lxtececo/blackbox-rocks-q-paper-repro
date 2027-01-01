"""Shared parts of the experiments on Amazon Braket devices (E37 on), next to hardware_jobs.py.

Platform code. The session of the device's region, the results folder, the price the service states and
the refusal above a limit come from the platform's module core/braket_session.py. This module adds what
an experiment needs around them: a spending limit per device, a manifest, archives and a local stand-in.

Limit and ledger. LIMIT_USD dollars per device. The ledger is computed, not stored: the sum, over the
manifests in results/, of every task that was sent to the device, at its full price, finished or not.
A task that failed still counts, until a person adds "released_usd" to its entry.
The account can also hold a spending limit on a device at the provider, which then refuses a task above
it by itself. provider_limit() reads it; submit() shows it, refuses above what it leaves and stores it
with the job. The ledger here stays the record of the experiments; the provider's is the one that bills.

Manifest. results/<experiment>_submission.json lists the jobs of an experiment; a job is one set of tasks
on one device. The tasks of a job are written to the manifest as PLANNED before the first one is sent.
A task is marked SENDING before the call that creates it and CREATED with its identifier after it.
submit() sends only tasks that are still PLANNED, so a job that broke off is continued and no task is
sent twice. If the service refuses a task, it goes back to PLANNED. If the call ends in any other way,
the task stays SENDING: whether it exists is not known, it counts against the limit, and the job is not
continued until a person has looked and set the entry to PLANNED or to CREATED with its identifier.
A job whose remaining tasks will not be sent is closed by collect(close=True): they become WITHDRAWN,
cost nothing, and the job is archived with the tasks that exist.

Files. A job gets the tag <device>_<UTC time>. Its programs go to
results/raw/<experiment>_<tag>_programs.json.gz when the job is planned, its raw counts to
results/raw/<experiment>_<tag>_tasks.json.gz before any analysis. Neither is ever replaced. The second
also holds what the provider returns next to the counts and the reason of a task that failed.

Account. A task is stored by its identifier without the account number; its full name is rebuilt from the
session when the task is read. The keys are found by the AWS software kit in its usual places; the
results bucket and its prefix come from the environment or the repository's .env. Nothing here prints or
stores a key or the account number.

Bit order. Braket writes qubit 0 first, Qiskit last. Counts are stored in Qiskit's order, the order of
every earlier archive.

Dry runs. LocalDevice stands in for a device: the same submit, ledger and collect code runs against the
exact output of the SDK's local simulator, sampled with a seed. A dry run says nothing about a device.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import hardware_jobs as hj
import numpy as np
from common import provenance

LIMIT_USD = 200.0                   # per device: the founder's decision of 28 December 2026
FINAL = ("COMPLETED", "FAILED", "CANCELLED", "WITHDRAWN")
NOT_SENT = ("PLANNED", "SENDING")   # no identifier yet
NO_COST = ("PLANNED", "WITHDRAWN")  # never existed at the provider


class Refused(RuntimeError):
    """The stand-in's answer when it refuses a task: no task exists."""


def _refusal(exc: Exception) -> bool:
    """True if the error says that no task was created: the service answered with an error, or the limit refused."""
    from botocore.exceptions import ClientError
    from core import braket_session as bs

    return isinstance(exc, (ClientError, bs.BudgetExceeded, Refused))


def _utc(form: str = "%Y-%m-%dT%H:%M:%SZ") -> str:
    return time.strftime(form, time.gmtime())


def _reason(exc: Exception) -> str:
    """Type and first 200 characters of an error, with any account number masked."""
    return f"{type(exc).__name__}: {re.sub(r'[0-9]{12}', '<account>', str(exc))[:200]}"


def _masked(text: str) -> str:
    """A text with the account number of every resource name replaced; other numbers stay as they are."""
    return re.sub(r"(arn:aws:[a-z0-9-]*:[a-z0-9-]*:)[0-9]{12}", r"\1<account>", text)


def code_hash(script: str) -> str:
    """SHA-256 of an experiment script, of this module and of hardware_jobs.py."""
    return hashlib.sha256(b"".join(Path(p).read_bytes() for p in (script, __file__, hj.__file__))).hexdigest()


# --------------------------------------------------------------------------- devices


def load_env() -> None:
    """Results bucket and prefix from the repository's .env when the environment has none."""
    env = Path(__file__).resolve().parents[4] / ".env"
    wanted = [name for name in ("AWS_BRAKET_S3_BUCKET", "AWS_BRAKET_S3_PREFIX") if name not in os.environ]
    if not wanted or not env.exists():
        return
    for line in env.read_text().splitlines():
        name, _, value = line.partition("=")
        if name in wanted:
            os.environ[name] = value.strip().strip('"').strip("'")


def open_device(key: str) -> tuple:
    """(access, device) of a device of the platform's table, through the platform's session. A free call."""
    from braket.aws import AwsDevice
    from core import braket_session as bs

    if key not in bs.DEVICES:
        raise SystemExit(f"unknown device {key}; the platform's table has {', '.join(sorted(bs.DEVICES))}")
    load_env()
    try:
        access = bs.braket_access(bs.DEVICES[key].arn)
        return access, AwsDevice(bs.DEVICES[key].arn, aws_session=access.session)
    except Exception as exc:  # noqa: BLE001 - no key, no network, or the service refuses
        raise SystemExit(f"device {key} could not be opened ({_reason(exc)}); nothing was sent or written") from None


def published(device) -> dict:
    """What the service states about a device: status, price, shot limits and the provider's own figures."""
    from core import braket_session as bs

    if hasattr(device, "published"):
        return device.published()
    facts = bs.read_device(device)
    props = json.loads(device.properties.json())
    provider = props.get("provider") or {}
    return {"name": facts["name"], "status": str(facts["status"]), "usd_per_shot": facts["usd_per_unit"],
            "unit": facts["unit"], "min_shots": facts["min_shots"], "max_shots": facts["max_shots"],
            "fidelity": {name: value.get("mean") for name, value in (provider.get("fidelity") or {}).items()},
            "timing_s": provider.get("timing"), "figures_updated": (props.get("service") or {}).get("updatedAt"),
            "native_gates": (props.get("paradigm") or {}).get("nativeGateSet"), "read_utc": _utc()}


class _LocalTask:
    def __init__(self, task_id: str, counts: dict):
        self.id, self._counts = task_id, counts

    def state(self) -> str:
        return "COMPLETED"

    def result(self):
        from types import SimpleNamespace

        return SimpleNamespace(measurement_counts=self._counts, task_metadata=None,
                               measured_qubits=list(range(len(next(iter(self._counts))))))


class LocalDevice:
    """A stand-in for a device in dry runs. counts(program, shots, index) gives a task's counts in Braket's bit order.

    fail_at: the number of the run() call that fails, to rehearse a job that breaks off; failure: the error it raises
    (Refused: no task exists; any other: not known).
    """

    service, status = "local", "ONLINE"

    def __init__(self, name: str, usd_per_shot: float, counts, min_shots: int = 1, max_shots: int = 100_000,
                 fail_at: int | None = None, failure: type = Refused):
        self.name, self.usd_per_shot, self._counts = name, usd_per_shot, counts
        self.min_shots, self.max_shots, self.fail_at, self.failure = min_shots, max_shots, fail_at, failure
        self.calls, self.tasks = 0, {}

    def published(self) -> dict:
        return {"name": self.name, "status": self.status, "usd_per_shot": self.usd_per_shot, "unit": "shot",
                "min_shots": self.min_shots, "max_shots": self.max_shots, "fidelity": {}, "timing_s": None,
                "figures_updated": None, "native_gates": None, "read_utc": _utc()}

    def run(self, program, shots: int, **options):
        self.calls += 1
        if self.calls == self.fail_at:
            raise self.failure("the stand-in was told to fail here")
        task = _LocalTask(f"local-{len(self.tasks)}", self._counts(program, shots, len(self.tasks)))
        self.tasks[task.id] = task
        return task

    def task(self, task_id: str):
        return self.tasks[task_id]


def exact_probabilities(program) -> np.ndarray:
    """Exact output distribution of a Braket circuit on the SDK's local simulator, indexed as Qiskit does.

    The circuit gets a result type: pass one that is not sent anywhere.
    """
    from braket.devices import LocalSimulator

    program.probability()
    values = np.asarray(LocalSimulator("braket_sv").run(program, shots=0).result().values[0])
    n = int(round(math.log2(len(values))))
    return values.reshape((2,) * n).transpose(range(n - 1, -1, -1)).reshape(-1)


def sampled(probabilities: np.ndarray, shots: int, seed: int) -> dict:
    """shots strings drawn from a distribution indexed as Qiskit does, written in Braket's bit order."""
    n = int(round(math.log2(len(probabilities))))
    drawn = np.random.default_rng(seed).choice(len(probabilities), size=shots, p=probabilities / probabilities.sum())
    values, counts = np.unique(drawn, return_counts=True)
    return {format(int(v), f"0{n}b")[::-1]: int(c) for v, c in zip(values, counts)}


def as_qiskit(counts: dict) -> dict:
    """Counts with qubit 0 as the last character, as Qiskit and every earlier archive write them."""
    return {str(bits)[::-1]: int(c) for bits, c in counts.items()}


# --------------------------------------------------------------------------- ledger and manifest


def jobs_of(manifest: dict) -> list:
    return [job for job in manifest["jobs"] if "tasks" in job]


def spent(key: str, service: str = "braket") -> float:
    """Dollars of every task sent to a device, over the manifests of all experiments."""
    total = 0.0
    for path in sorted(hj.OUT.glob("*_submission.json")):
        for job in jobs_of(json.loads(path.read_text())):
            if job["service"] == service and job["device"] == key:
                total += sum(task["cost_usd"] - task.get("released_usd", 0.0)
                             for task in job["tasks"] if task["state"] not in NO_COST)
    return round(total, 2)


def provider_limit(access, key: str) -> dict | None:
    """The spending limit the account holds at the provider for a device, and what the provider has counted.

    A free call. None: no limit is set, or the call is not open to this key or this version of the software kit.
    """
    from datetime import timezone

    from core import braket_session as bs

    try:
        found = access.session.braket_client.search_spending_limits(
            filters=[{"name": "deviceArn", "operator": "EQUAL", "values": [bs.DEVICES[key].arn]}])["spendingLimits"]
        if not found:
            return None
        period = found[0].get("timePeriod") or {}
        stamp = {name: None if period.get(name) is None else
                 period[name].astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") for name in ("startAt", "endAt")}
        return {"limit_usd": float(found[0]["spendingLimit"]), "spent_usd": float(found[0]["totalSpend"]),
                "queued_usd": float(found[0]["queuedSpend"]), "from_utc": stamp["startAt"], "to_utc": stamp["endAt"],
                "read_utc": _utc()}
    except Exception:  # noqa: BLE001 - bookkeeping only: the provider refuses a task above its limit by itself
        return None


def _handle(access, device, task: dict):
    """The task of a manifest entry. The account number is taken from the session and kept nowhere."""
    if hasattr(device, "task"):
        return device.task(task["task_id"])
    from braket.aws import AwsQuantumTask

    name = f"arn:aws:braket:{access.region}:{access.session.account_id}:quantum-task/{task['task_id']}"
    return AwsQuantumTask(name, aws_session=access.session)


def submit(experiment: str, script: str, key: str, opened: tuple, programs: list, facts: dict,
           again: bool = False, options: dict | None = None) -> dict:
    """Send the tasks of one job, or the rest of a job that broke off, and record each task the moment it exists.

    opened: (access, device) of open_device(), or (None, a LocalDevice). programs: (label, program, shots) in
    the order they are sent. facts: what the script keeps with the job. options: further arguments of run().
    again: allow a further job on a device that already has one.
    """
    from core import braket_session as bs

    access, device = opened
    service = getattr(device, "service", "braket")
    state = published(device)
    if state["status"] != "ONLINE":
        raise SystemExit(f"not submitted: {state['name']} is {state['status']}")
    if state["unit"] != "shot" or state["usd_per_shot"] is None:
        raise SystemExit(f"not submitted: {state['name']} states no price per shot")
    price = float(state["usd_per_shot"])
    for label, _, shots in programs:
        if not state["min_shots"] <= shots <= state["max_shots"]:
            raise SystemExit(f"not submitted: {shots} shots of task {label} are outside the device's range "
                             f"{state['min_shots']} to {state['max_shots']}")
    planned = [{"index": i, "label": label, "shots": int(shots), "cost_usd": bs.submit_cost(1, int(shots), price),
                "state": "PLANNED", "task_id": None} for i, (label, _, shots) in enumerate(programs)]
    manifest = hj.load_manifest(experiment)
    mine = [job for job in jobs_of(manifest) if job["service"] == service and job["device"] == key]
    job = next((j for j in mine if any(task["state"] in NOT_SENT for task in j["tasks"])), None)
    unknown = [task for task in (job or {}).get("tasks", []) if task["state"] == "SENDING"]
    if unknown:
        raise SystemExit(f"not continued: task {unknown[0]['index']} of the job {job['tag']} was being sent when the job "
                         "broke off, and whether it exists is not known. Look it up at the provider, then set its entry "
                         "in the manifest to PLANNED (it does not exist) or to CREATED with its task_id (it exists)")
    if job is None:
        if mine and not again:
            raise SystemExit(f"not submitted: {experiment} has the job {mine[-1]['tag']} on {key}. A further job on "
                             "this device needs --again; every job stays listed in every result")
        job = {"service": service, "device": key, "device_name": state["name"], "tag": f"{key}_{_utc('%Y%m%dT%H%M%SZ')}",
               "planned_utc": _utc(), "state": "PLANNED", "published": state, "task_fee_usd": bs.TASK_FEE_USD,
               "limit_usd": LIMIT_USD, "options": options or {}, "provenance": provenance(),
               "code_sha256": code_hash(script), **facts, "tasks": planned}
        sources = [{"index": i, "label": label, "shots": int(shots), "program": _source(program)}
                   for i, (label, program, shots) in enumerate(programs)]
        json.dumps(job)
    else:
        if job["code_sha256"] != code_hash(script):
            raise SystemExit(f"not continued: the code changed since the job {job['tag']} was planned")
        if [(t["label"], t["shots"]) for t in job["tasks"]] != [(t["label"], t["shots"]) for t in planned]:
            raise SystemExit(f"not continued: the tasks differ from those planned in the job {job['tag']}")
        for task, new in zip(job["tasks"], planned):
            if task["state"] == "PLANNED":
                task["cost_usd"] = new["cost_usd"]
        sources = None
    todo = [task for task in job["tasks"] if task["state"] == "PLANNED"]
    cost = round(sum(task["cost_usd"] for task in todo), 2)
    left = round(LIMIT_USD - spent(key, service), 2)
    try:
        bs.require_within(cost, left)
    except bs.BudgetExceeded:
        raise SystemExit(f"not submitted: {len(todo)} tasks on {state['name']} cost USD {cost:.2f}; USD {left:.2f} of "
                         f"the limit of USD {LIMIT_USD:.2f} are left on this device") from None
    provider = None if access is None else provider_limit(access, key)
    if provider is not None:
        room = round(provider["limit_usd"] - provider["spent_usd"] - provider["queued_usd"], 2)
        print(f"the provider's own limit on {state['name']}: USD {provider['limit_usd']:.2f}, of which it counts USD "
              f"{provider['spent_usd']:.2f} spent and USD {provider['queued_usd']:.2f} queued", flush=True)
        if cost > room + 1e-9:
            raise SystemExit(f"not submitted: {len(todo)} tasks cost USD {cost:.2f}; the provider's own limit on "
                             f"{state['name']} leaves USD {room:.2f}")
    if sources is not None:
        # the job and its programs are on disk before the first task exists
        job["provider_limit_when_planned"] = provider
        manifest["jobs"].append(job)
        hj.store_manifest(manifest)
        hj.write_archive(hj.OUT / "raw" / f"{experiment}_{job['tag']}_programs.json.gz",
                         {"experiment": experiment, "tag": job["tag"], "programs": sources})
    print(f"{experiment} on {state['name']}: tasks to send {len(todo)}, USD {cost:.2f} at USD {price} a shot and USD "
          f"{bs.TASK_FEE_USD:.2f} a task; USD {left:.2f} of USD {LIMIT_USD:.2f} were left", flush=True)
    metered = bs.MeteredDevice(device, usd_per_shot=price, limit_usd=left, s3_folder=getattr(access, "s3_folder", None))
    for task in todo:
        task["state"], job["state"] = "SENDING", "SENDING"
        hj.store_manifest(manifest)
        try:
            sent = metered.run(programs[task["index"]][1], shots=task["shots"], **(options or {}))
        except Exception as exc:  # noqa: BLE001 - the service refuses, or the connection breaks
            exist = sum(t["state"] not in NOT_SENT for t in job["tasks"])
            if _refusal(exc):
                task["state"], job["state"] = "PLANNED", "BROKEN OFF"
                hj.store_manifest(manifest)
                raise SystemExit(f"task {task['index']} was refused ({_reason(exc)}). {exist} of {len(job['tasks'])} "
                                 "tasks exist; --submit sends the rest") from None
            raise SystemExit(f"task {task['index']} ended without an answer ({_reason(exc)}). {exist} of "
                             f"{len(job['tasks'])} tasks exist for certain; this one stays SENDING and counts against "
                             "the limit until a person has looked it up") from None
        task.update(task_id=str(sent.id).rsplit("/", 1)[-1], state="CREATED", created_utc=_utc())
        hj.store_manifest(manifest)
    job["state"] = "SENT"
    hj.store_manifest(manifest)
    print(f"sent: job {job['tag']}, {len(job['tasks'])} tasks; USD {spent(key, service):.2f} of USD {LIMIT_USD:.2f} "
          f"are used on {key}", flush=True)
    return job


def _source(program) -> str:
    """The program as text, for the record."""
    try:
        from braket.circuits.serialization import IRType

        return program.to_ir(ir_type=IRType.OPENQASM).source
    except Exception:  # noqa: BLE001 - a program of another kind
        return str(program)


def refresh(manifest: dict, opened_for) -> None:
    """Read the state of every task that is sent and not finished. opened_for(key) gives (access, device)."""
    for job in jobs_of(manifest):
        waiting = [task for task in job["tasks"] if task["state"] not in FINAL + NOT_SENT]
        if waiting:
            access, device = opened_for(job["device"])
            for task in waiting:
                task["state"] = str(_handle(access, device, task).state())
    if manifest["jobs"]:
        hj.store_manifest(manifest)


def status(experiment: str, opened_for) -> None:
    manifest = hj.load_manifest(experiment)
    refresh(manifest, opened_for)
    for job in jobs_of(manifest):
        states = {}
        for task in job["tasks"]:
            states[task["state"]] = states.get(task["state"], 0) + 1
        sent = round(sum(task["cost_usd"] for task in job["tasks"] if task["state"] not in NO_COST), 2)
        print(f"job {job['tag']} on {job['device_name']}: {job['state']}; tasks {states}; USD {sent:.2f} sent; "
              f"archive {job.get('archive', 'none')}")
        print(f"  ledger of {job['device']}: USD {spent(job['device'], job['service']):.2f} of USD {LIMIT_USD:.2f}")
        access = opened_for(job["device"])[0]
        provider = None if access is None else provider_limit(access, job["device"])
        if provider is not None:
            print(f"  the provider's own record: USD {provider['spent_usd']:.2f} spent and USD "
                  f"{provider['queued_usd']:.2f} queued of its limit of USD {provider['limit_usd']:.2f}")
    if not jobs_of(manifest):
        print(f"no job of {experiment} has been planned or sent")


def _provider_metadata(result) -> dict | None:
    """What the provider returns next to the counts (the program as it received it, the vendor's notes)."""
    try:
        return json.loads(_masked(result.additional_metadata.json()))
    except Exception:  # noqa: BLE001 - bookkeeping only; the stand-in returns none
        return None


def _failure_reason(handle) -> str | None:
    try:
        return _masked(str(handle.metadata().get("failureReason")))[:500]
    except Exception:  # noqa: BLE001 - bookkeeping only; the stand-in has none
        return None


def collect(experiment: str, opened_for, close: bool = False) -> None:
    """Archive the counts of every job whose tasks are all finished. Nothing is analysed here.

    close: the tasks of a job that were never sent are withdrawn, and the job is archived with those that exist.
    """
    manifest = hj.load_manifest(experiment)
    refresh(manifest, opened_for)
    for job in jobs_of(manifest):
        if job.get("archive"):
            continue
        if close and not any(task["state"] == "SENDING" for task in job["tasks"]):
            for task in job["tasks"]:
                if task["state"] == "PLANNED":
                    task["state"] = "WITHDRAWN"
        open_tasks = [task for task in job["tasks"] if task["state"] not in FINAL]
        if open_tasks:
            print(f"job {job['tag']}: {len(open_tasks)} tasks are not finished ({open_tasks[0]['state']}): "
                  "nothing collected", flush=True)
            continue
        access, device = opened_for(job["device"])
        records = []
        for task in job["tasks"]:
            record = {key: task[key] for key in ("index", "label", "shots", "state", "task_id")}
            if task["state"] == "WITHDRAWN":
                records.append(record)
                continue
            handle = _handle(access, device, task)
            if task["state"] == "COMPLETED":
                result = handle.result()
                record["counts"] = as_qiskit(result.measurement_counts)
                record["measured_qubits"] = None if result.measured_qubits is None else list(result.measured_qubits)
                meta = result.task_metadata
                record["times"] = None if meta is None else {name: None if getattr(meta, name, None) is None
                                                             else str(getattr(meta, name))
                                                             for name in ("createdAt", "endedAt")}
                record["provider_metadata"] = _provider_metadata(result)
            else:
                record["failure_reason"] = _failure_reason(handle)
            records.append(record)
        path = hj.write_archive(hj.OUT / "raw" / f"{experiment}_{job['tag']}_tasks.json.gz",
                                {"experiment": experiment, "tag": job["tag"], "device": job["device"],
                                 "device_name": job["device_name"], "bit_order": "qubit 0 is the last character",
                                 "tasks": records})
        job["archive"], job["state"] = path.name, "DONE"
        hj.store_manifest(manifest)
        print(f"archived job {job['tag']} as {path.name}: "
              f"{sum(r['state'] == 'COMPLETED' for r in records)} of {len(records)} tasks completed", flush=True)


def to_analyse(experiment: str, stem: str) -> list:
    """(job, archived record) of every archived job whose result file does not exist."""
    return [(job, hj.read_archive(hj.OUT / "raw" / job["archive"])) for job in jobs_of(hj.load_manifest(experiment))
            if job.get("archive") and not (hj.OUT / f"{stem}_{job['tag']}.json").exists()]


def job_summary(experiment: str, job: dict, script: str) -> dict:
    """What a result says about its job and about every job of the experiment."""
    tasks = job["tasks"]
    return {"job": {"tag": job["tag"], "device": job["device"], "device_name": job["device_name"],
                    "published": job["published"], "archive": job.get("archive"),
                    "tasks": {"planned": len(tasks), "completed": sum(t["state"] == "COMPLETED" for t in tasks)},
                    "cost_usd": round(sum(t["cost_usd"] for t in tasks if t["state"] not in NO_COST), 2),
                    "provenance_at_submission": job["provenance"],
                    "analysis_code_changed_since_submission": job["code_sha256"] != code_hash(script)},
            "jobs": [{key: j.get(key) for key in ("tag", "device", "state")}
                     for j in jobs_of(hj.load_manifest(experiment))]}
