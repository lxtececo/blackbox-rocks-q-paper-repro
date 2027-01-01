"""Survey of the devices in the platform's table: what the cloud provider lists for each on one day.

A read of the provider's device records. It sends no task and costs nothing. For each device of the
platform's table (core/braket_session.py) it stores the kind, the qubits or sites, the connections,
the native gates, the shot limits, the price, the windows in which the device runs tasks, its state
at the read, and the provider's own figures in summary: medians over the listed qubits and
connections, or the vendor's means. The paper's table of devices is built from the stored file
(hardware_device_tables.py). Nothing here is measured by us.

Usage
  braket_device_survey.py --read     read the service and write results/braket_device_survey_<date>.json
  braket_device_survey.py            print the newest stored survey
"""

from __future__ import annotations

import glob
import json
import statistics
import sys
import time
from collections import Counter, defaultdict

import braket_jobs as bj
import hardware_jobs as hj

STEM = "braket_device_survey"


def listed(props: dict) -> dict:
    """The provider's own figures in summary. The fields differ between vendors; a missing one is left out."""
    out: dict = {}
    standard = props.get("standardized") or {}
    one, two = standard.get("oneQubitProperties") or {}, standard.get("twoQubitProperties") or {}
    if one or two:
        by_kind, by_gate = defaultdict(list), defaultdict(list)
        for qubit in one.values():
            for entry in qubit.get("oneQubitFidelity") or []:
                if entry.get("fidelity") is not None:
                    by_kind[str((entry.get("fidelityType") or {}).get("name"))].append(float(entry["fidelity"]))
        for connection in two.values():
            for gate in connection.get("twoQubitGateFidelity") or []:
                if gate.get("fidelity") is not None:
                    by_gate[str(gate.get("gateName"))].append(float(gate["fidelity"]))
        times = {name: [float(qubit[name]["value"]) for qubit in one.values() if (qubit.get(name) or {}).get("value") is not None]
                 for name in ("T1", "T2")}
        median = lambda groups: {name: statistics.median(values) for name, values in sorted(groups.items())}  # noqa: E731
        out["per_qubit_records"] = {
            "qubits": len(one), "connections": len(two), "one_qubit_fidelity_median": median(by_kind),
            "two_qubit_fidelity_median": median(by_gate),
            "t1_median_s": statistics.median(times["T1"]) if times["T1"] else None,
            "t2_median_s": statistics.median(times["T2"]) if times["T2"] else None}
    provider = props.get("provider") or {}
    if provider.get("fidelity"):
        out["vendor_means"] = {name: value.get("mean") for name, value in provider["fidelity"].items()}
    if provider.get("timing"):
        out["vendor_timing_s"] = provider["timing"]
    out["provider_fields"] = sorted(provider)
    return out


def survey(key: str) -> dict:
    """One device of the platform's table as the service lists it now."""
    from core import braket_session as bs

    _, device = bj.open_device(key)
    props = json.loads(device.properties.json())
    paradigm, service, entry = props.get("paradigm") or {}, props.get("service") or {}, bs.DEVICES[key]
    connectivity = paradigm.get("connectivity") or {}
    pairs = {tuple(sorted((int(a), int(b)))) for a, others in (connectivity.get("connectivityGraph") or {}).items()
             for b in others}
    degree = Counter(q for pair in pairs for q in pair)
    cost = service.get("deviceCost") or {}
    out = {"key": key, "name": device.name, "provider": device.provider_name, "region": bs.region_of(entry.arn),
           "kind": entry.kind, "status": str(device.status), "qubits": paradigm.get("qubitCount"),
           "fully_connected": connectivity.get("fullyConnected"), "connections": len(pairs) or None,
           "most_neighbours": max(degree.values()) if degree else None, "native_gates": paradigm.get("nativeGateSet"),
           "usd_per_shot": cost.get("price"), "price_unit": cost.get("unit"), "shots_range": service.get("shotsRange"),
           "windows_utc": [{"day": w.get("executionDay"), "from": w.get("windowStartHour"), "to": w.get("windowEndHour")}
                           for w in service.get("executionWindows") or []],
           "figures_updated": service.get("updatedAt"), "listed": listed(props)}
    if entry.kind == "analog":
        out["analog"] = {name: paradigm.get(name) for name in ("lattice", "rydberg", "performance")}
    return out


def newest() -> dict:
    found = sorted(glob.glob(str(hj.OUT / f"{STEM}_*.json")))
    if not found:
        raise SystemExit("no stored survey; run with --read")
    return json.loads(open(found[-1]).read())


def show(stored: dict) -> None:
    print(f"read {stored['read_utc']}; task fee USD {stored['task_fee_usd']:.2f}")
    for d in stored["devices"]:
        links = "all pairs" if d["fully_connected"] else f"{d['connections']} connections, at most {d['most_neighbours']} a qubit"
        print(f"{d['key']}: {d['provider']} {d['name']} | {d['kind']} | {d['status']} | {d['qubits']} qubits | {links} | "
              f"native {d['native_gates']} | USD {d['usd_per_shot']} per {d['price_unit']} | shots {d['shots_range']} | "
              f"{len(d['windows_utc'])} windows | listed {json.dumps(d['listed'])[:300]}")


def main() -> None:
    if "--read" not in sys.argv:
        show(newest())
        return
    from core import braket_session as bs

    stamp = time.gmtime()
    stored = {"read_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", stamp), "task_fee_usd": bs.TASK_FEE_USD,
              "source": "the provider's device records, through the platform's session; no task was sent",
              "devices": [survey(key) for key in sorted(bs.DEVICES)]}
    hj.save_result(f"{STEM}_{time.strftime('%Y%m%d', stamp)}", stored)
    show(stored)


if __name__ == "__main__":
    main()
