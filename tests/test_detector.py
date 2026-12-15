"""
Unit tests for the fall-detection engine using synthetic COCO skeletons.

Run:  python -m pytest tests -q
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from guardian.detector import (  # noqa: E402
    DetectorConfig, FallDetector, PRIORITY_HIGH, PRIORITY_NORMAL,
    STATUS_ALARM, STATUS_IGNORED, STATUS_OK, STATUS_POTENTIAL,
)

FPS = 10
W, H = 1280, 720


# ---------------------------------------------------------------------------
# Synthetic skeletons
# ---------------------------------------------------------------------------

def standing(cx, foot_y, height=300.0):
    """Upright person: feet at foot_y, head at foot_y - height."""
    top = foot_y - height
    k = np.zeros((17, 2))
    k[0] = [cx, top + 0.06 * height]                 # nose
    k[1:5] = [cx, top + 0.05 * height]               # eyes/ears
    k[5] = [cx - 0.12 * height, top + 0.20 * height]  # shoulders
    k[6] = [cx + 0.12 * height, top + 0.20 * height]
    k[7] = [cx - 0.15 * height, top + 0.35 * height]  # elbows
    k[8] = [cx + 0.15 * height, top + 0.35 * height]
    k[9] = [cx - 0.16 * height, top + 0.48 * height]  # wrists
    k[10] = [cx + 0.16 * height, top + 0.48 * height]
    k[11] = [cx - 0.08 * height, top + 0.52 * height]  # hips
    k[12] = [cx + 0.08 * height, top + 0.52 * height]
    k[13] = [cx - 0.08 * height, top + 0.75 * height]  # knees
    k[14] = [cx + 0.08 * height, top + 0.75 * height]
    k[15] = [cx - 0.08 * height, foot_y]              # ankles
    k[16] = [cx + 0.08 * height, foot_y]
    return k


def lying(cx, floor_y, length=300.0):
    """Person lying horizontally, head on the left."""
    left = cx - length / 2
    k = np.zeros((17, 2))
    y = floor_y - 25
    k[0] = [left + 0.06 * length, y]
    k[1:5] = [left + 0.05 * length, y - 5]
    k[5] = [left + 0.20 * length, y - 20]
    k[6] = [left + 0.20 * length, y + 15]
    k[7] = [left + 0.35 * length, y - 25]
    k[8] = [left + 0.35 * length, y + 20]
    k[9] = [left + 0.48 * length, y - 25]
    k[10] = [left + 0.48 * length, y + 20]
    k[11] = [left + 0.52 * length, y - 12]
    k[12] = [left + 0.52 * length, y + 12]
    k[13] = [left + 0.75 * length, y - 12]
    k[14] = [left + 0.75 * length, y + 12]
    k[15] = [left + length, y - 12]
    k[16] = [left + length, y + 12]
    return k


def det(track_id, kpts, conf=None):
    x1, y1 = kpts.min(axis=0) - 10
    x2, y2 = kpts.max(axis=0) + 10
    return {"track_id": track_id, "box": [x1, y1, x2, y2], "kpts": kpts,
            "conf": np.ones(17) if conf is None else conf}


def run(detector, frames, t0=0.0):
    """frames: list of detection lists, one per frame at FPS. Returns all events."""
    events = []
    for i, dets in enumerate(frames):
        events += detector.update(dets, t0 + i / FPS, W, H)
    return events


def interpolate(a, b, n):
    return [a + (b - a) * (i / (n - 1)) for i in range(n)]


def fall_sequence(cx=640, floor_y=600, stand_sec=2, fall_frames=6, lie_sec=8, jitter=0.0):
    rng = np.random.default_rng(0)
    up, down = standing(cx, floor_y), lying(cx, floor_y)
    seq = [up + rng.normal(0, 2, up.shape) for _ in range(stand_sec * FPS)]
    seq += interpolate(up, down, fall_frames)
    seq += [down + rng.normal(0, jitter, down.shape) for _ in range(lie_sec * FPS)]
    return seq


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_standing_person_never_alarms():
    d = FallDetector(DetectorConfig())
    up = standing(640, 600)
    events = run(d, [[det(1, up)] for _ in range(30 * FPS)])
    assert events == []
    assert d.visible_people()[0].status == STATUS_OK


def test_fast_fall_alarms_after_short_confirmation():
    cfg = DetectorConfig()
    d = FallDetector(cfg)
    seq = fall_sequence(lie_sec=8)
    events = run(d, [[det(1, k)] for k in seq])
    falls = [e for e in events if e["type"] == "FALL_DETECTED"]
    assert len(falls) == 1
    assert falls[0]["drop_detected"] is True
    assert falls[0]["priority"] == PRIORITY_HIGH
    # Alarm time ≈ fall end + motion warm-up + 5 s, well before the 15 s path
    fall_end = 2 + 6 / FPS
    assert falls[0]["t"] - fall_end < cfg.confirm_with_drop_sec + 2.0


def test_already_lying_needs_longer_confirmation():
    cfg = DetectorConfig()
    d = FallDetector(cfg)
    down = lying(640, 600)
    events = run(d, [[det(1, down)] for _ in range(20 * FPS)])
    falls = [e for e in events if e["type"] == "FALL_DETECTED"]
    assert len(falls) == 1
    assert falls[0]["drop_detected"] is False
    assert falls[0]["priority"] == PRIORITY_NORMAL
    assert falls[0]["t"] >= cfg.confirm_without_drop_sec


def test_moving_person_on_floor_does_not_alarm():
    d = FallDetector(DetectorConfig())
    seq = fall_sequence(lie_sec=20, jitter=25.0)   # thrashing / exercising
    events = run(d, [[det(1, k)] for k in seq])
    assert not [e for e in events if e["type"] == "FALL_DETECTED"]


def test_ignore_zone_suppresses_alarm():
    zone = [(0.3, 0.6), (0.7, 0.6), (0.7, 1.0), (0.3, 1.0)]   # covers the floor spot
    d = FallDetector(DetectorConfig(), ignore_zones=[zone])
    seq = fall_sequence(lie_sec=20)
    events = run(d, [[det(1, k)] for k in seq])
    assert not [e for e in events if e["type"] == "FALL_DETECTED"]
    assert d.visible_people()[0].status == STATUS_IGNORED


def test_recovery_clears_alarm():
    d = FallDetector(DetectorConfig())
    seq = fall_sequence(lie_sec=10)
    up = standing(640, 600)
    seq += [up] * (3 * FPS)
    events = run(d, [[det(1, k)] for k in seq])
    kinds = [e["type"] for e in events]
    assert kinds == ["FALL_DETECTED", "RECOVERED"]


def test_bystander_corroborates_slow_lying():
    """Person found already on the floor with someone standing next to them:
    bystander counts as corroboration -> short confirmation, high priority."""
    cfg = DetectorConfig()
    d = FallDetector(cfg)
    down = lying(640, 600)
    helper = standing(900, 600)
    events = run(d, [[det(1, down), det(2, helper)] for _ in range(10 * FPS)])
    falls = [e for e in events if e["type"] == "FALL_DETECTED"]
    assert len(falls) == 1
    assert falls[0]["bystanders"] >= 1
    assert falls[0]["priority"] == PRIORITY_HIGH
    assert falls[0]["t"] < cfg.confirm_without_drop_sec


def test_id_switch_keeps_timer():
    """Tracker gives the lying person a new ID mid-way: state must carry over."""
    cfg = DetectorConfig()
    d = FallDetector(cfg)
    seq = fall_sequence(lie_sec=8)
    frames = []
    for i, k in enumerate(seq):
        tid = 1 if i < len(seq) - 5 * FPS else 7      # switch 5 s before the end
        frames.append([det(tid, k)])
    events = run(d, frames)
    falls = [e for e in events if e["type"] == "FALL_DETECTED"]
    assert len(falls) == 1
    assert falls[0]["person_uid"] == 1


def test_getting_up_with_new_track_id_recovers_same_person():
    """Tracker assigns a new ID when the person stands up: should be RECOVERED,
    not an orphaned alarm plus a 'new' person."""
    d = FallDetector(DetectorConfig())
    seq = fall_sequence(lie_sec=10)
    up = standing(640, 600)
    frames = [[det(1, k)] for k in seq] + [[det(9, up)] for _ in range(3 * FPS)]
    events = run(d, frames)
    assert [e["type"] for e in events] == ["FALL_DETECTED", "RECOVERED"]
    assert {e["person_uid"] for e in events} == {1}


def test_unrelated_person_elsewhere_does_not_inherit_alarm():
    d = FallDetector(DetectorConfig())
    seq = fall_sequence(cx=300, lie_sec=10)
    stranger = standing(1100, 600)
    frames = [[det(1, k)] for k in seq] + [[det(9, stranger)] for _ in range(3 * FPS)]
    events = run(d, frames)
    assert [e["type"] for e in events] == ["FALL_DETECTED"]
    assert d.people[1].alarm is True


def test_alarm_survives_detection_dropout():
    cfg = DetectorConfig()
    d = FallDetector(cfg)
    seq = fall_sequence(lie_sec=8)
    events = run(d, [[det(1, k)] for k in seq])
    assert any(e["type"] == "FALL_DETECTED" for e in events)
    # Person disappears (detector loses them) for 20 s
    t_end = len(seq) / FPS
    more = run(d, [[] for _ in range(20 * FPS)], t0=t_end)
    assert not any(e["type"] == "ALARM_TRACK_LOST" for e in more)
    assert d.people[1].alarm is True


def test_two_people_independent():
    d = FallDetector(DetectorConfig())
    seq = fall_sequence(cx=300, lie_sec=8)
    walker = [standing(1000 + 3 * i, 600) for i in range(len(seq))]
    events = run(d, [[det(1, a), det(2, b)] for a, b in zip(seq, walker)])
    falls = [e for e in events if e["type"] == "FALL_DETECTED"]
    assert [e["person_uid"] for e in falls] == [1]
    statuses = {p.uid: p.status for p in d.visible_people()}
    assert statuses[1] == STATUS_ALARM and statuses[2] == STATUS_OK


def test_potential_status_while_counting():
    d = FallDetector(DetectorConfig())
    down = lying(640, 600)
    run(d, [[det(1, down)] for _ in range(3 * FPS)])
    assert d.visible_people()[0].status == STATUS_POTENTIAL


def test_hidden_hips_uses_head_shoulder_fallback():
    """Lower body hidden (e.g. behind a counter): still detected via head→shoulders."""
    conf = np.ones(17)
    conf[11:17] = 0.1                      # hips, knees, ankles not visible
    d = FallDetector(DetectorConfig())
    down = lying(640, 600)
    events = run(d, [[det(1, down, conf)] for _ in range(20 * FPS)])
    assert any(e["type"] == "FALL_DETECTED" for e in events)

    d2 = FallDetector(DetectorConfig())   # same occlusion while standing: no alarm
    up = standing(640, 600)
    events = run(d2, [[det(1, up, conf)] for _ in range(20 * FPS)])
    assert events == []


def test_config_rejects_typos():
    try:
        DetectorConfig.from_dict({"torso_angel_deg": 50})
    except ValueError:
        return
    raise AssertionError("typo in config should raise")
