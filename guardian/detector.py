"""
Turns noisy per-frame probabilities into a stable OK / POTENTIAL / ALARM.

Same rules and default numbers as FallMonitor in FallGuardian3.0.py. The only
differences: settings come from config.yaml, and it returns events to the
dashboard instead of writing a CSV file.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Optional

STATUS_OK = "OK"
STATUS_POTENTIAL = "POTENTIAL"
STATUS_ALARM = "ALARM"


@dataclass
class DetectorConfig:
    fall_threshold: float = 0.60     # smoothed P(fall) above this = fallen state
    recover_threshold: float = 0.40  # smoothed P(fall) below this = upright again
    smoothing: float = 0.30          # EMA weight of the newest frame
    confirm_sec: float = 5.0         # fallen this long raises the alarm
    recovery_sec: float = 2.0        # upright this long clears the alarm

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "DetectorConfig":
        d = d or {}
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown detection setting(s): {sorted(unknown)}")
        return cls(**d)


class FallMonitor:
    def __init__(self, cfg: DetectorConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.prob = 0.0
        self.fallen_since = None
        self.upright_since = None
        self.fallen_seconds = 0.0
        self.alarm = False

    @property
    def status(self) -> str:
        if self.alarm:
            return STATUS_ALARM
        return STATUS_POTENTIAL if self.fallen_since is not None else STATUS_OK

    def update(self, raw_prob: float, now: float) -> list:
        """Feed one frame's P(fall). Returns a list of events (usually empty)."""
        cfg = self.cfg
        events = []
        self.prob = cfg.smoothing * raw_prob + (1 - cfg.smoothing) * self.prob

        if self.fallen_since is None and self.prob >= cfg.fall_threshold:
            self.fallen_since = now
        elif self.fallen_since is not None and self.prob < cfg.recover_threshold:
            self.fallen_since = None
        self.fallen_seconds = 0.0 if self.fallen_since is None else now - self.fallen_since

        if self.fallen_since is not None:
            self.upright_since = None
            if not self.alarm and self.fallen_seconds >= cfg.confirm_sec:
                self.alarm = True
                events.append(self._event("FALL_DETECTED"))
        elif self.alarm:
            if self.upright_since is None:
                self.upright_since = now
            if now - self.upright_since >= cfg.recovery_sec:
                self.alarm, self.upright_since = False, None
                events.append(self._event("RECOVERED"))
        return events

    def _event(self, kind: str) -> dict:
        return {"type": kind, "probability": round(self.prob, 3),
                "fallen_seconds": round(self.fallen_seconds, 2)}
