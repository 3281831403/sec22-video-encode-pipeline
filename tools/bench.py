"""Print the current value of every counted target next to its threshold.

Run from the repository root::

    python tools/bench.py

The batch is generated here, so the numbers move only when the implementation
moves.  Every line is one target: current value, comparison, threshold, verdict.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from encplan import Meter, cache, index, pipeline  # noqa: E402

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

CORPUS = 200
BAD = 20
REQUESTS = 36
CAPACITY = 8

SCALE_CORPUS = 2000
SCALE_BAD = 200

BUILD_OPS_MAX = 399
BYTES_MAX = 2447
PLAN_OPS_MAX = 532
TIGHT_OPS_MAX = 65
WARM_RATIO_MAX = 0.05
SCORE_MIN = 0.98
SCALE_BUILD_OPS_MAX = 3990
SCALE_BYTES_MAX = 23734
SCALE_PLAN_OPS_MAX = 532
SCALE_TIGHT_OPS_MAX = 65
ACCEPTED_EXPECT = CORPUS - BAD
SCALE_ACCEPTED_EXPECT = SCALE_CORPUS - SCALE_BAD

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


def rows():
    out = []
    lines = batch_with_rejects(49, CORPUS, BAD)

    build_meter = Meter()
    state = pipeline.build(lines, capacity=CAPACITY, meter=build_meter)
    out.append(("intake ops", build_meter.ops, "<=", BUILD_OPS_MAX))

    report = pipeline.summarize(state)
    out.append(("items filed", len(state["records"]), "==", ACCEPTED_EXPECT))
    out.append(("items accepted", report.get("shots"), "==", ACCEPTED_EXPECT))
    out.append(("lines rejected", report.get("rejected"), "==", BAD))

    payload_lines = batch_with_rejects(48, CORPUS, BAD)
    payload_state = pipeline.build(payload_lines, capacity=CAPACITY)
    out.append(("serialized bytes", len(index.serialize(payload_state["index"])), "<=", BYTES_MAX))

    plan_lines = batch_with_rejects(44, CORPUS, BAD)
    plan_reference = parse_reference(plan_lines)
    plan_state = pipeline.build(plan_lines, capacity=CAPACITY)
    requests = make_requests(103, REQUESTS)
    scores = []
    for spec in requests:
        got = pipeline.plan(plan_state, spec)["hits"]
        scores.append(f1(got, reference_hits(plan_reference, spec)))
    out.append(("mean hit f1", round(sum(scores) / len(scores), 4), ">=", SCORE_MIN))
    out.append(("request ops (%d)" % REQUESTS, plan_state["meter"].ops, "<=", PLAN_OPS_MAX))

    under_filled = 0
    below_floor = 0
    seen_scores = []
    for spec in requests:
        got = pipeline.plan(plan_state, spec)["hits"]
        want_n = len(reference_hits(plan_reference, spec))
        if len(got) < want_n:
            under_filled += 1
        for hit in got:
            if hit["quality"] < spec["min_score"]:
                below_floor += 1
        seen_scores.extend(hit["quality"] for hit in got)
    out.append(("requests under-filled", under_filled, "==", 0))
    out.append(("results below floor", below_floor, "==", 0))
    out.append(("max reported score", max(seen_scores) if seen_scores else None, "<=", 1000))
    out.append(("min reported score", min(seen_scores) if seen_scores else None, ">=", 0))

    tight_lines = batch_with_rejects(45, CORPUS, BAD)
    tight_state = pipeline.build(tight_lines, capacity=CAPACITY)
    for spec in make_requests(111, REQUESTS, limit=1):
        pipeline.plan(tight_state, spec)
    out.append(("request ops (limit 1)", tight_state["meter"].ops, "<=", TIGHT_OPS_MAX))

    warm_lines = batch_with_rejects(46, CORPUS, BAD)
    warm_reference = parse_reference(warm_lines)
    warm_state = pipeline.build(warm_lines, capacity=CAPACITY)
    warm_specs = [
        {
            "preset": PRESETS[position % len(PRESETS)]["name"],
            "min_score": FLOORS[position % len(FLOORS)],
            "limit": 5,
        }
        for position in range(8)
    ]
    before = warm_state["meter"].ops
    first = [pipeline.plan(warm_state, spec)["hits"] for spec in warm_specs]
    first_cost = warm_state["meter"].ops - before
    before = warm_state["meter"].ops
    second = [pipeline.plan(warm_state, spec)["hits"] for spec in warm_specs]
    second_cost = warm_state["meter"].ops - before
    ratio = 1.0 if not first_cost else second_cost / first_cost
    out.append(("warm/cold ops ratio", round(ratio, 3), "<=", WARM_RATIO_MAX))
    warm_wrong = sum(
        1
        for spec, hits in zip(warm_specs, second)
        if f1(hits, reference_hits(warm_reference, spec)) < 1.0
    )
    out.append(("warm requests wrong", warm_wrong, "==", 0))

    cold = pipeline.build(plan_lines, capacity=CAPACITY)
    mismatches = 0
    for spec in requests[:12]:
        want = reference_hits(plan_reference, spec)
        a = pipeline.plan(cold, spec)["hits"]
        b = pipeline.plan(cold, spec)["hits"]
        if a != b or f1(a, want) < 1.0:
            mismatches += 1
    out.append(("consistency mismatches", mismatches, "==", 0))

    capacity_wrong = 0
    for capacity in (0, 1, 3, 8):
        probe = pipeline.build(plan_lines, capacity=capacity)
        for spec in requests[:8]:
            if pipeline.plan(probe, spec)["hits"] != reference_hits(plan_reference, spec):
                capacity_wrong += 1
    out.append(("answers vs capacity", capacity_wrong, "==", 0))

    store = pipeline.build(plan_lines, capacity=4)
    for spec in make_requests(33, 20):
        pipeline.plan(store, spec)
    out.append(("store size at cap 4", store["cache"].stats()["size"], "<=", 4))

    zero_store = pipeline.build(plan_lines, capacity=0)
    for spec in make_requests(34, 8):
        pipeline.plan(zero_store, spec)
    out.append(("store size at cap 0", zero_store["cache"].stats()["size"], "<=", 0))

    def _roundtrip():
        payload = index.serialize(plan_state["index"])
        restored = index.deserialize(payload)
        return 1 if index.serialize(restored) == payload else 0

    try:
        _payload = _roundtrip()
    except Exception:
        _payload = 0
    out.append(("payload roundtrip", _payload, "==", 1))

    poisoned = pipeline.build(
        make_lines(24, CORPUS - BAD)[:90]
        + ["zzclip|h265|1920|1080|9000|60000"]
        + make_lines(24, CORPUS - BAD)[90:],
        capacity=CAPACITY,
    )
    poison_report = pipeline.summarize(poisoned)
    out.append(("items kept", poison_report.get("shots"), "==", ACCEPTED_EXPECT))

    probe = pipeline.build(plan_lines, capacity=CAPACITY)
    before_text = pipeline.text(probe)
    before_bytes = index.serialize(probe["index"])
    leaked = 0
    for spec in (
        {"preset": PRESETS[0]["name"], "min_score": 0, "limit": 5, "extra": 1},
        {"preset": "r999", "min_score": 0, "limit": 5},
        {"preset": PRESETS[0]["name"], "min_score": -1, "limit": 5},
        {"preset": PRESETS[0]["name"], "min_score": 0, "limit": 0},
        {"preset": PRESETS[0]["name"], "min_score": 0, "limit": 99},
        {"preset": PRESETS[0]["name"], "min_score": True, "limit": 5},
        {"preset": PRESETS[0]["name"], "min_score": 0, "limit": "5"},
        {"preset": 7, "min_score": 0, "limit": 5},
        {"preset": PRESETS[0]["name"], "min_score": 0},
        "not a request",
    ):
        try:
            answer = pipeline.plan(probe, spec)
            if answer.get("ok"):
                leaked += 1
        except Exception:
            leaked += 1
    if pipeline.text(probe) != before_text or index.serialize(probe["index"]) != before_bytes:
        leaked += 1
    out.append(("bad requests accepted", leaked, "==", 0))

    malformed_state = pipeline.build(bad_lines(), capacity=CAPACITY)
    malformed_report = pipeline.summarize(malformed_state)
    out.append(("malformed rejected", malformed_report.get("rejected"), "==", len(bad_lines())))

    one = pipeline.build(plan_lines, capacity=CAPACITY)
    two = pipeline.build(plan_lines, capacity=CAPACITY)
    same_bytes = index.serialize(one["index"]) == index.serialize(two["index"])
    out.append(("identical bytes", 1 if same_bytes else 0, "==", 1))
    same_text = pipeline.text(one) == pipeline.text(two)
    out.append(("identical summary", 1 if same_text else 0, "==", 1))

    scale_lines = batch_with_rejects(71, SCALE_CORPUS, SCALE_BAD)
    scale_meter = Meter()
    scale_state = pipeline.build(scale_lines, capacity=CAPACITY, meter=scale_meter)
    out.append(("intake ops (2000)", scale_meter.ops, "<=", SCALE_BUILD_OPS_MAX))
    out.append(
        (
            "items accepted (2000)",
            pipeline.summarize(scale_state).get("shots"),
            "==",
            SCALE_ACCEPTED_EXPECT,
        )
    )
    out.append(
        ("serialized bytes (2000)", len(index.serialize(scale_state["index"])), "<=", SCALE_BYTES_MAX)
    )
    scale_reference = parse_reference(scale_lines)
    for spec in make_requests(72, REQUESTS):
        pipeline.plan(scale_state, spec)
    out.append(("request ops (2000, %d)" % REQUESTS, scale_state["meter"].ops, "<=", SCALE_PLAN_OPS_MAX))
    scale_scores = []
    for spec in make_requests(72, REQUESTS):
        got = pipeline.plan(scale_state, spec)["hits"]
        scale_scores.append(f1(got, reference_hits(scale_reference, spec)))
    out.append(("mean hit f1 (2000)", round(sum(scale_scores) / len(scale_scores), 4), ">=", SCORE_MIN))
    scale_tight = pipeline.build(scale_lines, capacity=CAPACITY)
    for spec in make_requests(73, REQUESTS, limit=1):
        pipeline.plan(scale_tight, spec)
    out.append(("request ops (2000, limit 1)", scale_tight["meter"].ops, "<=", SCALE_TIGHT_OPS_MAX))
    return out


def main():
    print("%-26s %14s %5s %-10s %s" % ("target", "value", "", "threshold", "verdict"))
    failures = 0
    measured = rows()
    for name, value, op, limit in measured:
        if op == "<=":
            ok = value is not None and value <= limit
        elif op == ">=":
            ok = value is not None and value >= limit
        else:
            ok = value == limit
        failures += 0 if ok else 1
        print(
            "%-26s %14s %5s %-10s %s"
            % (name, value, "", op + " " + str(limit), "PASS" if ok else "FAIL")
        )
    print("\n%d/%d targets met" % (len(measured) - failures, len(measured)))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
