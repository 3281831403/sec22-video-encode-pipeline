"""End to end wiring.

``build`` turns a batch of manifest lines into the state every later call works
against; ``plan`` answers one request; ``summarize`` and ``text`` expose the
run summary.

Two meters are kept apart on purpose: the build meter (optionally supplied by
the caller) accounts intake and filing work, while ``state["meter"]`` accounts
request assembly.  A request therefore never inflates the build counters and
the request budget is measured from a clean slate per built state.

Invalid requests are rejected at the door: they return ``{"ok": False, ...}``
without touching counters, the cache, the meter or the index, so a batch of bad
questions cannot perturb the reported summary or the serialized structure.
"""

from __future__ import annotations

from . import Meter
from . import cache as cache_mod
from . import index as index_mod
from . import ingest as ingest_mod
from . import query as query_mod
from . import report as report_mod

DEFAULT_CAPACITY = 8


def build(lines, capacity=DEFAULT_CAPACITY, meter=None):
    """Build the state for a batch of manifest lines."""
    build_meter = meter if meter is not None else Meter()

    records, reasons = ingest_mod.parse_lines(lines, meter=build_meter)
    # Dense acceptance-order ids; rejected lines never occupy an id.
    for position, record in enumerate(records):
        record["id"] = position

    index_obj = index_mod.build(records, meter=build_meter)
    rejected = sum(reasons.values())

    return {
        "capacity": capacity,
        "records": records,
        "index": index_obj,
        "cache": cache_mod.Cache(capacity),
        "meter": Meter(),
        "stats": {
            "accepted": len(records),
            "rejected": rejected,
            "reject_reasons": reasons,
            "total": len(records) + rejected,
            "placed": index_obj["placed"],
            "requests": 0,
            "emitted": 0,
        },
    }


def plan(state, spec):
    """Answer one request; ``{"ok": bool, "hits": [...]}``.

    Malformed or out-of-contract requests yield ``ok=False`` and no state
    change.  Valid requests return the exact ranked hit list.
    """
    ok, reason = query_mod.validate(spec)
    if not ok:
        return {"ok": False, "error": reason, "hits": []}

    hits = query_mod.run(state["index"], state["cache"], spec, meter=state["meter"])
    state["stats"]["requests"] += 1
    state["stats"]["emitted"] += len(hits)
    return {"ok": True, "hits": hits}


def summarize(state):
    """Return the run summary for a state."""
    return report_mod.build(state)


def text(state):
    """Return the rendered run summary for a state."""
    return report_mod.render(report_mod.build(state))
