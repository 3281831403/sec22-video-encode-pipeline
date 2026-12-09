"""Run summary.

The summary is the only thing most operators look at, so it stays small and
flat: counters plus the busiest codecs.  It is fully deterministic -- no wall
clock, no randomness and no dependence on cache eviction order -- so two builds
of the same batch render byte-identical text and the rendered JSON parses back
to the same report mapping.
"""

from __future__ import annotations

import json


def build(state):
    """Collect the counters for a run into the documented report shape."""
    stats = state["stats"]
    cache_stats = state["cache"].stats()

    per_kind = {}
    for record in state["records"]:
        name = record["codec"]
        per_kind[name] = per_kind.get(name, 0) + 1
    top_codecs = [
        [name, count]
        for name, count in sorted(per_kind.items(), key=lambda item: (-item[1], item[0]))[:3]
    ]

    accepted = int(stats.get("accepted", 0))
    rejected = int(stats.get("rejected", 0))
    return {
        "shots": accepted,
        "rejected": rejected,
        "reject_reasons": dict(stats.get("reject_reasons", {})),
        "total": int(stats.get("total", accepted + rejected)),
        "placed": int(stats.get("placed", 0)),
        "requests": int(stats.get("requests", 0)),
        "emitted": int(stats.get("emitted", 0)),
        "cache_hits": int(cache_stats.get("hits", 0)),
        "cache_misses": int(cache_stats.get("misses", 0)),
        "top_codecs": top_codecs,
        "version": "1",
    }


def render(report):
    """Render a summary as deterministic text."""
    return json.dumps(report, indent=1)
