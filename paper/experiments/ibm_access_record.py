"""The access under which the IBM rounds ran, and what IBM lists for paid access.

The eleven IBM rounds of the paper ran without a charge, on an allocation of QPU time. To set their
cost next to that of the devices that bill by task and shot, the paper needs two things: the record
of the account's allocation, and IBM's list prices. ``--read`` stores the first as the service
returns it, without the identifiers of the account. It sends no job. The list prices are typed in
below from IBM's page of access plans, with the day they were read; this script does not read them.
The paper's table of devices takes both from the stored file (hardware_device_tables.py).

Usage
  ibm_access_record.py --read     read the account's usage record and write results/ibm_access_<date>.json
  ibm_access_record.py            print the newest stored record
"""

from __future__ import annotations

import glob
import json
import sys
import time

import hardware_jobs as hj

STEM = "ibm_access"
#: IBM's page of access plans as read on the day named: dollars for a minute of QPU time, each "starts at".
LIST_PRICES = {
    "source": "https://www.ibm.com/quantum/products",
    "read": "2026-12-29",
    "open": {"usd_per_minute": 0, "terms": "up to 10 minutes of runtime per month"},
    "pay_as_you_go": {"usd_per_minute": 96, "terms": "billed per second of usage"},
    "flex": {"usd_per_minute": 72, "terms": "time bought in advance, minimum purchase"},
    "premium": {"usd_per_minute": 48, "terms": "subscription, minimum purchase"},
}
KEPT = ("usage_allocation_seconds", "usage_limit_seconds", "usage_consumed_seconds", "usage_remaining_seconds")


def read() -> dict:
    """The usage record of the account and the plan of its instance; names and identifiers are left out."""
    opened = hj.service()
    usage = opened.usage()
    instances = opened.instances()
    mine = [i for i in instances if i.get("crn") == usage.get("instance_id")] or instances
    if len(mine) != 1:
        raise SystemExit(f"{len(mine)} instances fit the usage record; nothing is written")
    period = usage["usage_period"]
    return {"read_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source": "the usage record of the account, through the IBM service of the experiments; no job was sent",
            "plan": mine[0].get("plan"), "pricing_type": mine[0].get("pricing_type"),
            "usage_period": {"start": period["start_time"][:10], "end": period["end_time"][:10]},
            **{name: usage[name] for name in KEPT}, "list_prices": LIST_PRICES}


def newest() -> dict:
    found = sorted(glob.glob(str(hj.OUT / f"{STEM}_*.json")))
    if not found:
        raise SystemExit("no stored record; run with --read")
    return json.loads(open(found[-1]).read())


def show(stored: dict) -> None:
    period, prices = stored["usage_period"], stored["list_prices"]
    print(f"read {stored['read_utc']}: plan {stored['plan']} ({stored['pricing_type']}), "
          f"{stored['usage_allocation_seconds'] / 60:g} minutes of QPU time from {period['start']} to {period['end']}, "
          f"{stored['usage_consumed_seconds']:,} s used")
    print(f"list prices read {prices['read']} at {prices['source']}: "
          + "; ".join(f"{name} USD {prices[name]['usd_per_minute']} a minute ({prices[name]['terms']})"
                      for name in ("open", "pay_as_you_go", "flex", "premium")))


def main() -> None:
    if "--read" not in sys.argv:
        show(newest())
        return
    stored = read()
    hj.save_result(f"{STEM}_{stored['read_utc'][:10].replace('-', '')}", stored)
    show(stored)


if __name__ == "__main__":
    main()
