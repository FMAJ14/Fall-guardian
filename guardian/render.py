"""Drawing: skeletons, status boxes, ignore zones, HUD."""

from __future__ import annotations

import cv2
import numpy as np

from .detector import (COCO_SKELETON, PRIORITY_HIGH, STATUS_ALARM,
                       STATUS_IGNORED, STATUS_POTENTIAL)

COLOR_OK = (90, 200, 90)
COLOR_POTENTIAL = (0, 165, 255)
COLOR_ALARM = (40, 40, 235)
COLOR_IGNORED = (160, 160, 160)
BONE = (0, 220, 255)
JOINT = (80, 255, 120)


def status_color(status: str):
    return {STATUS_ALARM: COLOR_ALARM, STATUS_POTENTIAL: COLOR_POTENTIAL,
            STATUS_IGNORED: COLOR_IGNORED}.get(status, COLOR_OK)


def draw_zones(canvas, zones):
    if not zones:
        return
    h, w = canvas.shape[:2]
    overlay = canvas.copy()
    for z in zones:
        pts = np.array([[int(x * w), int(y * h)] for x, y in z], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], (120, 120, 120))
        cv2.polylines(canvas, [pts], True, (180, 180, 180), 1)
    cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0, canvas)


def draw_skeleton(canvas, kpts, conf, min_conf):
    for a, b in COCO_SKELETON:
        if conf[a] >= min_conf and conf[b] >= min_conf:
            cv2.line(canvas, tuple(map(int, kpts[a])), tuple(map(int, kpts[b])),
                     BONE, 2, cv2.LINE_AA)
    for (x, y), c in zip(kpts, conf):
        if c >= min_conf:
            cv2.circle(canvas, (int(x), int(y)), 3, JOINT, -1, cv2.LINE_AA)


def person_label(p, visible: bool) -> str:
    if p.status == STATUS_ALARM:
        txt = f"#{p.uid} FALL" + (" !" if p.priority == PRIORITY_HIGH else "")
    elif p.status == STATUS_POTENTIAL:
        txt = f"#{p.uid} {p.stasis_seconds:0.1f}/{p.confirm_needed:0.0f}s"
    elif p.status == STATUS_IGNORED:
        txt = f"#{p.uid} zone"
    else:
        txt = f"#{p.uid}"
    return txt if visible else txt + " (hidden)"


def draw_person(canvas, p, visible: bool, min_conf: float):
    if p.box is None:
        return
    color = status_color(p.status)
    draw_skeleton(canvas, p.kpts, p.conf, min_conf)
    x1, y1, x2, y2 = map(int, p.box)
    thick = 3 if p.status == STATUS_ALARM else 2
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick)
    label = person_label(p, visible)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    ty = max(y1, th + 8)
    cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
    cv2.putText(canvas, label, (x1 + 4, ty - 5), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 0, 0), 1, cv2.LINE_AA)


def render(frame, detector, privacy: bool, zones=None, show_hidden_alarms=True):
    """Return the image to display. privacy=True → skeletons on black only."""
    canvas = np.zeros_like(frame) if privacy else frame.copy()
    draw_zones(canvas, zones)
    min_conf = detector.cfg.keypoint_conf
    visible = detector.visible_uids
    for p in detector.people.values():
        is_vis = p.uid in visible
        if is_vis or (show_hidden_alarms and p.alarm):
            draw_person(canvas, p, is_vis, min_conf)
    return canvas


def stamp(canvas, text: str):
    """Small caption bottom-left (camera name + time) for clips/snapshots."""
    h = canvas.shape[0]
    cv2.putText(canvas, text, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (230, 230, 230), 1, cv2.LINE_AA)
    return canvas
