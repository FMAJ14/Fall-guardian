"""Tests for the decision rules. Run:  python -m pytest tests -q"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from guardian.detector import DetectorConfig, FallMonitor  # noqa: E402

FPS = 10


def feed(m, prob, seconds, t0):
    events = []
    for i in range(int(seconds * FPS)):
        events += [e["type"] for e in m.update(prob, t0 + i / FPS)]
    return events


def test_no_fall_no_alarm():
    assert feed(FallMonitor(DetectorConfig()), 0.1, 30, 0) == []


def test_alarm_only_after_confirmation_time():
    m = FallMonitor(DetectorConfig())
    assert feed(m, 1.0, 4, 0) == []
    assert feed(m, 1.0, 3, 4) == ["FALL_DETECTED"]


def test_one_bad_frame_is_ignored():
    m = FallMonitor(DetectorConfig())
    m.update(1.0, 0)
    assert m.status == "OK"


def test_recovery():
    m = FallMonitor(DetectorConfig())
    feed(m, 1.0, 8, 0)
    assert feed(m, 0.0, 5, 8) == ["RECOVERED"]
