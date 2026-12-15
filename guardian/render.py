"""Drawing: privacy pixelation, status border, probability bar."""

from __future__ import annotations

import cv2
import numpy as np

from .detector import STATUS_ALARM, STATUS_OK, STATUS_POTENTIAL

COLORS = {STATUS_OK: (0, 255, 0), STATUS_POTENTIAL: (0, 165, 255), STATUS_ALARM: (0, 0, 255)}
PRIVACY_PIXELS = 24      # width of the pixelated image in privacy mode


def pixelate(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (PRIVACY_PIXELS, max(1, PRIVACY_PIXELS * h // w)),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def render(frame, monitor, privacy: bool):
    """Return the image to display. privacy=True → heavily pixelated."""
    canvas = pixelate(frame) if privacy else frame.copy()
    h, w = canvas.shape[:2]
    status = monitor.status
    color = COLORS[status]
    if status != STATUS_OK:
        cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), color, 12)

    x, y, bw, bh = 16, h - 60, 220, 16
    cv2.rectangle(canvas, (x, y), (x + bw, y + bh), (60, 60, 60), -1)
    cv2.rectangle(canvas, (x, y), (x + int(bw * monitor.prob), y + bh), color, -1)
    for thr in (monitor.cfg.recover_threshold, monitor.cfg.fall_threshold):
        tx = x + int(bw * thr)
        cv2.line(canvas, (tx, y - 3), (tx, y + bh + 3), (255, 255, 255), 1)

    if status == STATUS_ALARM:
        text = "FALL DETECTED"
    elif status == STATUS_POTENTIAL:
        text = f"POSSIBLE FALL {monitor.fallen_seconds:0.1f}s / {monitor.cfg.confirm_sec:.0f}s"
    else:
        text = "MONITORING"
    cv2.putText(canvas, f"{text}   P(fall) {monitor.prob:.2f}", (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return canvas


def stamp(canvas, text: str):
    """Small caption bottom-left (camera name + time) for clips/snapshots."""
    h = canvas.shape[0]
    cv2.putText(canvas, text, (16, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (230, 230, 230), 1, cv2.LINE_AA)
    return canvas
