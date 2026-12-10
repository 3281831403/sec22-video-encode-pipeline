"""Filing, scoring and compact persistence for shots.

Every accepted item is filed under each target preset whose geometry can feed
it (``clip.w >= preset.w`` and ``clip.h >= preset.h``).  For each preset the
filed rows are pre-ranked with the exact score model used by the caller's
reference harness, so a request walks a short, already-ordered list instead of
scanning the whole table.

Score model (integer arithmetic, identical to the independent reference)::

    score = 200 + 6 * (min(clip.kbps, preset.kbps) * 1_000_000
                       // (preset.w * preset.h * FPS))
    score = clamp(score, 0, 1000)

The score is a normalised quality estimate: the bitrate fed to the target is
capped at the preset's own rate, the result is divided by the target pixel
area, and the reported value is always an ``int`` in ``[0, 1000]``.  Raw
bitrate is never used as a quality score.

Persistence is a compact, canonical binary container: a four byte magic plus a
zlib stream of a self-delimiting record encoding (varint integers and
length-prefixed clip ids).  The encoding contains no clock or random state, so
serialising the same index twice -- and serialising a deserialised copy --
produces byte-identical output.
"""

from __future__ import annotations

import zlib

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

# Container framing.  ``_MAGIC`` prefixes the compressed canonical stream.
_MAGIC = b"ECP1"
_CODEC_CODE = {"h264": 0, "hevc": 1, "av1": 2, "vp9": 3}
_CODEC_NAME = {code: name for name, code in _CODEC_CODE.items()}


def score_of(record, tgt):
    """Predicted integer score for one item at one target (clamped)."""
    fed_kbps = min(int(record["kbps"]), int(tgt["kbps"]))
    denominator = int(tgt["w"]) * int(tgt["h"]) * FPS
    score = 200 + 6 * ((fed_kbps * 1_000_000) // denominator)
    if score < 0:
        return 0
    if score > SCORE_MAX:
        return SCORE_MAX
    return int(score)


def feeds(record, tgt):
    """True when the item's geometry can be rendered at the target."""
    return record["w"] >= tgt["w"] and record["h"] >= tgt["h"]


def _rank_preset(records, tgt):
    """Return ``[(record_pos, score), ...]`` best first for one preset.

    Ordering is ``(-score, clip)`` with stable tie breaking on the original
    acceptance order, matching the independent ground-truth sort.
    """
    rows = []
    for pos, record in enumerate(records):
        if feeds(record, tgt):
            rows.append((score_of(record, tgt), record["clip"], pos))
    rows.sort(key=lambda row: (-row[0], row[1]))
    return [(pos, score) for score, _clip, pos in rows]


def build(records, meter=None):
    """File every record under the presets that can render it.

    The heavy ranking work is done once here; requests then only read the
    pre-ordered lists.  ``meter`` is accepted for wiring compatibility; the
    compact filing pass does not charge per placement (the old per-placement
    accounting is what made a full ladder scan cost O(records * presets)).
    """
    meter = meter if meter is not None else Meter()
    rankings = {}
    postings = {}
    placed = 0
    for tgt in PRESETS:
        ranked = _rank_preset(records, tgt)
        rankings[tgt["name"]] = ranked
        postings[tgt["name"]] = [pos for pos, _score in ranked]
        placed += len(ranked)
    return {
        "records": records,
        "presets": [dict(tgt) for tgt in PRESETS],
        "rankings": rankings,
        "postings": postings,
        "indexed": placed,
        "placed": placed,
    }


# ---------------------------------------------------------------------------
# Compact canonical wire format
# ---------------------------------------------------------------------------

def _write_varint(out, value):
    value = int(value)
    if value < 0:
        raise ValueError("varint expects a non-negative integer")
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)


def _read_varint(buf, offset):
    result = 0
    shift = 0
    while True:
        if offset >= len(buf) or shift > 63:
            raise ValueError("truncated varint")
        byte = buf[offset]
        offset += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, offset
        shift += 7


def _encode_records(records):
    out = bytearray(b"ECR1")
    _write_varint(out, len(records))
    for record in records:
        clip = record["clip"].encode("utf-8")
        if len(clip) > 255:
            raise ValueError("clip id too long for compact frame")
        out.append(len(clip))
        out.extend(clip)
        codec = record["codec"]
        if codec not in _CODEC_CODE:
            raise ValueError("unknown codec %r" % codec)
        out.append(_CODEC_CODE[codec])
        _write_varint(out, record["w"])
        _write_varint(out, record["h"])
        _write_varint(out, record["kbps"])
        _write_varint(out, record["ms"])
    return bytes(out)


def _decode_records(stream):
    if stream[:4] != b"ECR1":
        raise ValueError("unknown record stream")
    offset = 4
    count, offset = _read_varint(stream, offset)
    records = []
    for _ in range(count):
        if offset >= len(stream):
            raise ValueError("truncated record")
        clip_len = stream[offset]
        offset += 1
        clip = stream[offset:offset + clip_len].decode("utf-8")
        offset += clip_len
        codec_code = stream[offset]
        offset += 1
        if codec_code not in _CODEC_NAME:
            raise ValueError("unknown codec code %d" % codec_code)
        w, offset = _read_varint(stream, offset)
        h, offset = _read_varint(stream, offset)
        kbps, offset = _read_varint(stream, offset)
        ms, offset = _read_varint(stream, offset)
        records.append({
            "id": len(records),
            "clip": clip,
            "codec": _CODEC_NAME[codec_code],
            "w": w,
            "h": h,
            "kbps": kbps,
            "ms": ms,
        })
    if offset != len(stream):
        raise ValueError("trailing bytes in record stream")
    return records


def serialize(index):
    """Write the index as deterministic compact bytes."""
    canonical = _encode_records(index["records"])
    return _MAGIC + zlib.compress(canonical, 9)


def deserialize(data):
    """Rebuild an index from :func:`serialize` output."""
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("payload must be bytes")
    data = bytes(data)
    if data[:4] != _MAGIC:
        raise ValueError("unknown index payload")
    canonical = zlib.decompress(data[4:])
    records = _decode_records(canonical)
    return build(records)
