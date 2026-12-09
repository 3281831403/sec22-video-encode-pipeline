"""Intake for raw manifest lines.

A manifest line is six ``|`` separated segments::

    clip|codec|width|height|kbps|duration_ms

Intake is strict: a line that fails any of the documented checks is rejected
whole and never receives a record id.  Accepted records get dense ids in
acceptance order (``0..n-1``), so rejected rows cannot shift the numbering of
the rows that follow.  The validation rules are the contract shared with the
measurement harness and the public tests:

* exactly six segments after stripping;
* clip id matches ``[a-z][a-z0-9_-]{1,15}``;
* codec normalises (lower case) to one of ``h264, hevc, av1, vp9``;
* the four numeric fields are 1..7 digit decimal integers;
* width and height are even and within ``[128, 7680]`` / ``[128, 4320]``;
* kbps is within ``[200, 80000]``;
* duration in milliseconds is within ``[1000, 3600000]``.

Each raw line touched costs one meter unit.
"""

from __future__ import annotations

import re

from . import Meter

CODECS = ('h264', 'hevc', 'av1', 'vp9')
CODEC_SET = frozenset(CODECS)

_CLIP_RE = re.compile(r"[a-z][a-z0-9_-]{1,15}\Z")
_DIGITS_RE = re.compile(r"[0-9]{1,7}\Z")

W_MIN, W_MAX = 128, 7680
H_MIN, H_MAX = 128, 4320
KBPS_MIN, KBPS_MAX = 200, 80000
MS_MIN, MS_MAX = 1000, 3600000

# Stable rejection reason codes.  A malformed line is attributed to the first
# rule it violates, which keeps the counters additive and reproducible.
REASON_FIELDS = "bad_fields"
REASON_CLIP = "bad_clip"
REASON_CODEC = "bad_codec"
REASON_NUMBER = "bad_number"
REASON_DIMENSIONS = "bad_dimensions"
REASON_RATE = "bad_rate"
REASON_DURATION = "bad_duration"


def clean_codec(kind):
    """Normalise a codec spelling for storage (lower case, trimmed)."""
    return kind.strip().lower()


def _bump(reasons, code):
    reasons[code] = reasons.get(code, 0) + 1


def parse_lines(lines, meter=None):
    """Parse raw lines into validated records.

    Returns ``(records, reasons)``.  ``reasons`` maps a short reason code to the
    number of lines dropped for it.  Record ``id`` values are dense positions in
    acceptance order starting at 0.  Every input line is either appended as a
    record or counted in exactly one reason bucket.
    """
    meter = meter if meter is not None else Meter()
    records = []
    reasons = {}
    for line in lines:
        meter.charge(1)
        if not isinstance(line, str):
            _bump(reasons, REASON_FIELDS)
            continue
        parts = line.strip().split("|")
        if len(parts) != 6:
            _bump(reasons, REASON_FIELDS)
            continue

        clip, codec_text, width_text, height_text, kbps_text, ms_text = parts

        if not _CLIP_RE.match(clip):
            _bump(reasons, REASON_CLIP)
            continue

        codec = codec_text.strip().lower()
        if codec not in CODEC_SET:
            _bump(reasons, REASON_CODEC)
            continue

        if not (_DIGITS_RE.match(width_text) and _DIGITS_RE.match(height_text)
                and _DIGITS_RE.match(kbps_text) and _DIGITS_RE.match(ms_text)):
            _bump(reasons, REASON_NUMBER)
            continue

        width = int(width_text)
        height = int(height_text)
        kbps = int(kbps_text)
        ms = int(ms_text)

        if width % 2 or height % 2 or not (W_MIN <= width <= W_MAX and H_MIN <= height <= H_MAX):
            _bump(reasons, REASON_DIMENSIONS)
            continue

        if not (KBPS_MIN <= kbps <= KBPS_MAX):
            _bump(reasons, REASON_RATE)
            continue

        if not (MS_MIN <= ms <= MS_MAX):
            _bump(reasons, REASON_DURATION)
            continue

        records.append({
            "id": len(records),
            "clip": clip,
            "codec": codec,
            "w": width,
            "h": height,
            "kbps": kbps,
            "ms": ms,
        })

    return records, reasons
