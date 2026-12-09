"""Public checks for the sec22-video-encode-pipeline pipeline.

The batch below is generated deterministically so a failure is reproducible.
Nothing here measures a budget; it pins the contract the counted targets are
built on: what a batch reports about itself, what a hit looks like, how the
score floor narrows a result, that the payload round-trips and that the summary
carries the documented fields.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from encplan import cache, index, pipeline, query  # noqa: E402

GEOMETRIES = (
    (3840, 2160), (2560, 1440), (1920, 1080), (1280, 720),
    (960, 540), (640, 360), (480, 270), (320, 180),
)
RATES = (400, 600, 900, 1400, 2200, 3500, 5500, 9000, 14000)
DURATIONS = (4000, 8000, 15000, 30000, 60000, 120000)
KINDS = ('h264', 'hevc', 'av1', 'vp9')
CODECS = KINDS
LAYOUTS = KINDS
TIERS = KINDS
LANGS = KINDS
FPS = 30
FLOORS = (250, 400, 550, 700)
TIGHT_FLOORS = (200, 300, 400, 500, 600, 700, 800, 900, 950, 1000)
LIMITS = (3, 5, 8, 12)

PRESETS = index.PRESETS
PRESET_BY_NAME = index.PRESET_BY_NAME

_CLIP = re.compile(r"[a-z][a-z0-9_-]{1,15}\Z")
_DIGITS = re.compile(r"[0-9]{1,7}\Z")


def make_lines(seed, n):
    """Deterministic batch of well formed manifest lines."""
    rng = random.Random(seed)
    lines = []
    for position in range(n):
        width, height = rng.choice(GEOMETRIES)
        codec = rng.choice(KINDS)
        if rng.random() < 0.15:
            codec = codec.upper()
        lines.append(
            "s%04d|%s|%d|%d|%d|%d"
            % (position + 1, codec, width, height, rng.choice(RATES), rng.choice(DURATIONS))
        )
    return lines


def bad_lines():
    """Twenty malformed manifest lines covering the rejection reasons."""
    return ['not-a-manifest-line', 'c0001|h264|1920|1080|8000', 'c0001|h264|1920|1080|8000|120000|extra', '', 'C0001|h264|1920|1080|8000|120000', '0001|h264|1920|1080|8000|120000', 'c|h264|1920|1080|8000|120000', 'c0001|h265|1920|1080|8000|120000', 'c0001||1920|1080|8000|120000', 'c0001|h264x|1920|1080|8000|120000', 'c0001|h264|1921|1080|8000|120000', 'c0001|h264|1920|1081|8000|120000', 'c0001|h264|0|1080|8000|120000', 'c0001|h264|1920|99999|8000|120000', 'c0001|h264|abcdef|1080|8000|120000', 'c0001|h264|1920|1080|100|120000', 'c0001|h264|1920|1080|90000|120000', 'c0001|h264|1920|1080|8000|500', 'c0001|h264|1920|1080|8000|5000000', 'c0001|h264|1920|1080|8000|1s']


def malformed_six():
    """One malformed line per rejection reason."""
    return ['not-a-manifest-line', 'C0002|h264|1920|1080|8000|60000', 'c0002|vc1|1920|1080|8000|60000', 'c0002|h264|1921|1080|8000|60000', 'c0002|h264|1920|1080|50|60000', 'c0002|h264|1920|1080|8000|900']


def boundary_lines():
    """Accepted lines sitting exactly on the range boundaries."""
    return ['e001|h264|128|128|200|1000', 'e002|hevc|7680|4320|80000|3600000']


def edge_lines():
    """Duplicate keys and out of range values around the edges."""
    return ['dupclip|h264|1920|1080|8000|60000', 'dupclip|h264|1920|1080|8000|60000', 'dupclip|hevc|1280|720|200|60000', 'edgeclip|vp9|1920|1080|80000|60000', 'edgeclip01|av1|1920|1080|199|60000', 'edgeclip02|av1|1920|1080|80001|60000', 'edgeclip03|av1|1920|1080|8000|999', 'edgeclip04|av1|1920|1080|8000|3600001']


def batch_with_rejects(seed, total, bad):
    """A batch of ``total`` lines that carries ``bad`` malformed lines."""
    good = make_lines(seed, total - bad)
    half = len(good) // 2
    noisy = bad_lines() * (bad // len(bad_lines()))
    return good[:half] + noisy + good[half:]


def parse_reference(lines):
    """Independent reading of a batch, used as ground truth."""
    clips = []
    for line in lines:
        parts = line.strip().split("|")
        if len(parts) != 6:
            continue
        clip, codec, w_text, h_text, kbps_text, ms_text = parts
        if not _CLIP.match(clip):
            continue
        codec = codec.lower()
        if codec not in CODECS:
            continue
        if not _DIGITS.match(w_text) or not _DIGITS.match(h_text):
            continue
        if not _DIGITS.match(kbps_text) or not _DIGITS.match(ms_text):
            continue
        width, height = int(w_text), int(h_text)
        kbps, ms = int(kbps_text), int(ms_text)
        if width % 2 or height % 2:
            continue
        if not (128 <= width <= 7680 and 128 <= height <= 4320):
            continue
        if not (200 <= kbps <= 80000):
            continue
        if not (1000 <= ms <= 3600000):
            continue
        clips.append(
            {
                "id": len(clips),
                "clip": clip,
                "codec": codec,
                "w": width,
                "h": height,
                "kbps": kbps,
                "ms": ms,
            }
        )
    return clips


def reference_score(clip, tgt):
    """Independent score model, shared with no implementation code."""
    score = (200 + 6 * ((min(clip["kbps"], tgt["kbps"]) * 1000 * 1000)
        // (tgt["w"] * tgt["h"] * FPS)))
    if score < 0:
        return 0
    if score > 1000:
        return 1000
    return int(score)


def reference_hits(clips, spec):
    """Independent answer for one request, used as ground truth."""
    tgt = PRESET_BY_NAME[spec["preset"]]
    rows = []
    for clip in clips:
        if not (clip["w"] >= tgt["w"] and clip["h"] >= tgt["h"]):
            continue
        score = reference_score(clip, tgt)
        if score < spec["min_score"]:
            continue
        rows.append((score, clip))
    rows.sort(key=lambda pair: (-pair[0], pair[1]["clip"]))
    return [
        {
            "id": clip["clip"],
            "preset": tgt["name"],
            "quality": score,
            "kbps": clip["kbps"],
        }
        for score, clip in rows[: spec["limit"]]
    ]


def make_requests(seed, n, limit=None):
    """Deterministic requests: target, score floor and limit."""
    rng = random.Random(seed)
    floors = FLOORS if limit is None else TIGHT_FLOORS
    requests = []
    seen = set()
    attempts = 0
    while len(requests) < n:
        attempts += 1
        if attempts > 20000:
            raise ValueError("cannot build %d distinct requests" % n)
        spec = {
            "preset": rng.choice([tgt["name"] for tgt in PRESETS]),
            "min_score": rng.choice(floors),
            "limit": limit if limit is not None else rng.choice(LIMITS),
        }
        key = (spec["preset"], spec["min_score"], spec["limit"])
        if key in seen:
            continue
        seen.add(key)
        requests.append(spec)
    return requests


def expected_placements(clips):
    """How many item/target placements a correct build files."""
    total = 0
    for clip in clips:
        for tgt in PRESETS:
            if (clip["w"] >= tgt["w"] and clip["h"] >= tgt["h"]):
                total += 1
    return total


def top_kinds(clips, top=3):
    """Busiest kinds, count first and name as the tie breaker."""
    counts = {}
    for clip in clips:
        name = clip["codec"]
        counts[name] = counts.get(name, 0) + 1
    ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:top]
    return [[name, count] for name, count in ranked]


def f1(got, want):
    """Identity level F1 between two answer lists."""
    got_ids = {hit["id"] for hit in got}
    want_ids = {hit["id"] for hit in want}
    if not want_ids:
        return 1.0 if not got_ids else 0.0
    if not got_ids:
        return 0.0
    common = len(got_ids & want_ids)
    if not common:
        return 0.0
    precision = common / len(got_ids)
    recall = common / len(want_ids)
    return 2 * precision * recall / (precision + recall)


def ids(hits):
    return [hit["id"] for hit in hits]


def test_batch_counts_clean_and_malformed():
    lines = make_lines(11, 40) + bad_lines()
    state = pipeline.build(lines)
    report = pipeline.summarize(state)
    assert report["shots"] == 40
    assert report["rejected"] == len(bad_lines())
    assert report["total"] == len(lines)
    assert sum(report["reject_reasons"].values()) == len(bad_lines())


def test_request_shape_and_order():
    lines = make_lines(12, 60)
    state = pipeline.build(lines)
    spec = {"preset": "p1080", "min_score": 0, "limit": 5}
    answer = pipeline.plan(state, spec)
    assert answer["ok"] is True
    hits = answer["hits"]
    assert isinstance(hits, list) and len(hits) == 5
    for hit in hits:
        assert set(hit) == {"id", "preset", "quality", "kbps"}
        assert isinstance(hit["id"], str)
        assert hit["preset"] == "p1080"
        assert isinstance(hit["quality"], int) and not isinstance(hit["quality"], bool)
        assert isinstance(hit["kbps"], int) and not isinstance(hit["kbps"], bool)
    order = [(-hit["quality"], hit["id"]) for hit in hits]
    assert order == sorted(order)


def test_score_floor_narrows_result():
    lines = make_lines(13, 80)
    clips = parse_reference(lines)
    state = pipeline.build(lines)
    for spec in (
        {"preset": "p360", "min_score": 400, "limit": 4},
        {"preset": "p540", "min_score": 550, "limit": 3},
        {"preset": "p720", "min_score": 400, "limit": 6},
    ):
        got = ids(pipeline.plan(state, spec)["hits"])
        want = ids(reference_hits(clips, spec))
        assert got == want, spec


def test_serialized_payload_roundtrips():
    lines = make_lines(14, 60) + bad_lines()
    clips = parse_reference(lines)
    state = pipeline.build(lines)
    data = index.serialize(state["index"])
    assert isinstance(data, bytes) and data
    restored = index.deserialize(data)
    assert index.serialize(restored) == data
    for spec in (
        {"preset": "p540", "min_score": 400, "limit": 4},
        {"preset": "p720", "min_score": 550, "limit": 2},
    ):
        from_copy = query.run(restored, cache.Cache(8), spec)
        assert ids(from_copy) == ids(reference_hits(clips, spec)), spec


def test_summary_schema_and_rendered_text():
    lines = make_lines(15, 50)
    state = pipeline.build(lines)
    assert pipeline.plan(state, {"preset": "p360", "min_score": 400, "limit": 3})["ok"] is True
    report = pipeline.summarize(state)
    expected = {
        "shots",
        "rejected",
        "reject_reasons",
        "total",
        "placed",
        "requests",
        "emitted",
        "cache_hits",
        "cache_misses",
        "top_codecs",
        "version",
    }
    assert set(report) == expected
    assert report["version"] == "1"
    assert report["requests"] == 1
    assert report["shots"] == 50
    rendered = pipeline.text(state)
    parsed = json.loads(rendered)
    assert parsed == report
    assert parsed["top_codecs"]
    for entry in parsed["top_codecs"]:
        assert isinstance(entry, list) and len(entry) == 2
        assert isinstance(entry[0], str) and isinstance(entry[1], int)
