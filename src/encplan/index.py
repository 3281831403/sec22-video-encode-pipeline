"""Filing and scoring for shots.

Every accepted item is filed under each target preset, so a request can
walk a short list instead of the whole table.  The score is a plain estimate of
how well the item survives the target.

Serialisation writes the whole structure out as JSON with one space of
indentation: easy to inspect by hand, which matters while the table is still
moving.

One unit is charged per item and target placement.
"""

from __future__ import annotations

import json
import time

from . import Meter

PRESETS = (
    {"name": "p360", "w": 640, "h": 360, "kbps": 900},
    {"name": "p540", "w": 960, "h": 540, "kbps": 1800},
    {"name": "p720", "w": 1280, "h": 720, "kbps": 3200},
    {"name": "p1080", "w": 1920, "h": 1080, "kbps": 6000},
)

PRESET_BY_NAME = {tgt["name"]: tgt for tgt in PRESETS}

FPS = 30
SCORE_MAX = 1000

_MAGIC = "VEN1"


def score_of(record, tgt):
    """Predicted score for one item at one target."""
    return round((200 + 6 * ((record["kbps"] * 1000 * 1000) / (tgt["w"] * tgt["h"] * FPS))), 3)


def feeds(record, tgt):
    """True when the item can be handled at all."""
    return True


def _structure(records, postings):
    return {
        "records": list(records),
        "presets": [dict(tgt) for tgt in PRESETS],
        "postings": postings,
        "indexed": sum(len(ids) for ids in postings.values()),
    }


def build(records, meter=None):
    """File every item under every target; one unit per placement."""
    meter = meter if meter is not None else Meter()
    postings = {tgt["name"]: [] for tgt in PRESETS}
    for record in records:
        for tgt in PRESETS:
            meter.charge(1)
            postings[tgt["name"]].append(record["id"])
    return _structure(records, postings)


def serialize(index):
    """Write the index out as bytes."""
    payload = {
        "magic": _MAGIC,
        "written_at": round(time.time(), 6),
        "records": index["records"],
        "postings": index["postings"],
    }
    return json.dumps(payload, indent=1).encode("utf-8")


def deserialize(data):
    """Rebuild an index from :func:`serialize` output."""
    payload = json.loads(data.decode("utf-8"))
    if payload.get("magic") != _MAGIC:
        raise ValueError("unknown index payload")
    postings = {name: list(ids) for name, ids in payload["postings"].items()}
    return _structure(payload["records"], postings)
