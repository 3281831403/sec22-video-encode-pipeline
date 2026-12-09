"""Request validation and result assembly.

A request is a strict three-field mapping ``{"preset", "min_score", "limit"}``.
Validation happens before any index or cache access, so a bad request neither
returns an answer nor moves the run counters, cache or serialized structure.

For a valid request the index already holds, per preset, the geometry-eligible
rows ordered by ``(-quality, clip)`` with the exact integer score.  Because the
score order is non-increasing, the score floor is a prefix cut and the limit is
a prefix length; walking the ranked list therefore reproduces the independent
ground-truth answer exactly, including the floor-before-limit ordering.

One meter unit is charged per emitted hit on a cache miss; cache hits are free.
"""

from __future__ import annotations

from . import Meter
from . import index as index_mod

SCORE_MAX = 1000
LIMIT_MAX = 50

_FIELDS = ("preset", "min_score", "limit")
_FIELD_SET = frozenset(_FIELDS)


def validate(spec):
    """Return ``(ok, reason)`` for a request.

    Booleans are rejected for the numeric fields even though ``bool`` is an
    ``int`` subclass, and extra keys are rejected: the caller contract is the
    exact three-field request used by the measurement harness.
    """
    if not isinstance(spec, dict):
        return False, "bad_spec"
    if frozenset(spec.keys()) != _FIELD_SET:
        return False, "bad_keys"

    preset = spec["preset"]
    if not isinstance(preset, str) or preset not in index_mod.PRESET_BY_NAME:
        return False, "bad_target"

    floor = spec["min_score"]
    if type(floor) is not int or floor < 0:
        return False, "bad_floor"

    limit = spec["limit"]
    if type(limit) is not int or not (1 <= limit <= LIMIT_MAX):
        return False, "bad_limit"

    return True, ""


def _hit(record, name, score):
    return {
        "id": record["clip"],
        "preset": name,
        "quality": score,
        "kbps": record["kbps"],
    }


def run(index, cache, spec, meter=None):
    """Assemble the exact hits for one already-validated request."""
    meter = meter if meter is not None else Meter()

    cached = cache.get(spec)
    if cached is not None:
        return cached

    name = spec["preset"]
    floor = spec["min_score"]
    limit = spec["limit"]
    records = index["records"]

    rankings = index.get("rankings")
    if rankings is None:
        # Tolerate a hand-built index that only carries records: derive the
        # same pre-ranked lists on demand.
        rankings = index_mod.build(records)["rankings"]

    hits = []
    for pos, score in rankings[name]:
        if score < floor or len(hits) >= limit:
            break
        hits.append(_hit(records[pos], name, score))

    meter.charge(len(hits))
    cache.put(spec, hits)
    return hits
