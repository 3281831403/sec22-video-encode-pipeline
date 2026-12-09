"""Intake for raw manifest lines.

The collector that hands these lines over already drops most of the junk
upstream, so intake stays forgiving: a line that splits into six segments is
kept, and a number that does not parse becomes zero rather than costing the
whole item.  Downstream stages assume the six documented segments are present.

Each line is charged one unit for the split plus two units for the segments, so
a normal line costs three units.
"""

from __future__ import annotations

from . import Meter

CODECS = ('h264', 'hevc', 'av1', 'vp9')


def clean_codec(kind):
    """Normalise a kind spelling for display."""
    return kind.strip()


def _bump(reasons, code):
    reasons[code] = reasons.get(code, 0) + 1


def _number(text):
    try:
        return int(text)
    except ValueError:
        return 0


def parse_lines(lines, meter=None):
    """Split raw lines into records.

    Returns ``(records, reasons)``.  ``reasons`` maps a short code to the number
    of lines dropped for it; ids are assigned in acceptance order starting at 0.
    """
    meter = meter if meter is not None else Meter()
    records = []
    reasons = {}
    for line in lines:
        meter.charge(1)
        parts = line.strip().split("|")
        if len(parts) != 6:
            _bump(reasons, "bad_fields")
            continue
        meter.charge(2)
        clip, codec, w_text, h_text, kbps_text, ms_text = parts
        records.append(
            {
                "id": len(records),
                "clip": clip,
                "codec": clean_codec(codec),
                "w": _number(w_text),
                "h": _number(h_text),
                "kbps": _number(kbps_text),
                "ms": _number(ms_text),
            }
        )
    return records, reasons
