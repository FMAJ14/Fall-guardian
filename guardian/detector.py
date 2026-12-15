"""
Fall-detection engine (pure NumPy — no camera, model or UI code here).

Keeping this module free of OpenCV / YOLO means it can be unit-tested with
synthetic skeletons and reused unchanged by the live system, the evaluation
tool, and (later) a trained classifier.

Per person, the engine combines four cues:

1. POSTURE   – torso tilt, bounding-box shape, head height above hips,
               all measured relative to the person's own body size.
2. DROP      – the hips moved sharply DOWN within about one second.
               This is the signature of the fall itself, as opposed to
               someone who lay down slowly on purpose.
3. STILLNESS – joint speed (in body-sizes per second) stays low.
4. CONTEXT   – people standing close to the person on the floor
               (bystanders) and ignore-zones drawn by the operator.

An alarm fires when POSTURE + STILLNESS hold continuously for:
    confirm_with_drop_sec      if a drop or bystanders corroborate it
    confirm_without_drop_sec   otherwise (e.g. the fall itself was off-camera)
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, fields
from typing import Optional

import numpy as np

# COCO-17 keypoint indices (YOLO-Pose)
KP_NOSE = 0
KP_L_SHOULDER, KP_R_SHOULDER = 5, 6
KP_L_HIP, KP_R_HIP = 11, 12

COCO_SKELETON = [
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12),
    (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8, 10),
    (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
]

STATUS_OK = "OK"
STATUS_POTENTIAL = "POTENTIAL"
STATUS_ALARM = "ALARM"
STATUS_IGNORED = "IGNORED"   # fallen posture, but inside an ignore zone

PRIORITY_NORMAL = "NORMAL"
PRIORITY_HIGH = "HIGH"


# =============================================================================
# CONFIG
# =============================================================================

@dataclass
class DetectorConfig:
    keypoint_conf: float = 0.50
    # posture
    torso_angle_deg: float = 60.0       # tilt from vertical; 0 upright, 90 flat
    box_aspect_ratio: float = 1.0       # bbox w/h above this = wider than tall
    head_hip_ratio: float = 0.20        # (hip_y - head_y)/size below this = head low
    # stillness
    motion_window_sec: float = 1.5
    stasis_motion_threshold: float = 0.30   # body-sizes per second
    min_samples_for_motion: int = 5
    # drop (the fall event itself)
    drop_window_sec: float = 1.0
    drop_distance: float = 0.30         # hips fall >= 30% of body size in the window
    drop_memory_sec: float = 20.0       # a drop counts as evidence for this long
    # confirmation
    confirm_with_drop_sec: float = 5.0
    confirm_without_drop_sec: float = 15.0
    recovery_sec: float = 1.5           # upright this long clears an alarm
    # context
    bystander_radius: float = 1.5       # in multiples of the fallen person's size
    # tracking
    track_grace_sec: float = 3.0
    track_forget_sec: float = 60.0
    reassociate_iou: float = 0.30
    trace_sec: float = 12.0             # keypoint history kept for clips / training

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "DetectorConfig":
        d = d or {}
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"Unknown detection setting(s): {sorted(unknown)}")
        return cls(**{k: v for k, v in d.items() if k in known})


# =============================================================================
# GEOMETRY HELPERS
# =============================================================================

def body_size(box) -> float:
    x1, y1, x2, y2 = box
    return float(max(x2 - x1, y2 - y1, 1.0))


def box_center(box) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _stands_on(new_box, old_box, margin: float = 0.25) -> bool:
    """True if new_box's ground point (bottom-centre) lies inside old_box,
    expanded by `margin` of old_box's size — 'standing where they lay'."""
    gx = (new_box[0] + new_box[2]) / 2.0
    gy = new_box[3]
    m = margin * body_size(old_box)
    return (old_box[0] - m <= gx <= old_box[2] + m and
            old_box[1] - m <= gy <= old_box[3] + m)


def point_in_polygon(x: float, y: float, poly) -> bool:
    """Ray-casting test. poly is a list of (x, y) points."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def _midpoint(kpts, conf, a, b, min_conf):
    ok_a, ok_b = conf[a] >= min_conf, conf[b] >= min_conf
    if ok_a and ok_b:
        return (kpts[a] + kpts[b]) / 2.0
    if ok_a:
        return kpts[a]
    if ok_b:
        return kpts[b]
    return None


# =============================================================================
# FEATURES
# =============================================================================

def compute_posture(kpts, conf, box, min_conf: float) -> dict:
    x1, y1, x2, y2 = box
    aspect = float((x2 - x1) / max(y2 - y1, 1.0))
    size = body_size(box)

    shoulder = _midpoint(kpts, conf, KP_L_SHOULDER, KP_R_SHOULDER, min_conf)
    hip = _midpoint(kpts, conf, KP_L_HIP, KP_R_HIP, min_conf)

    nose_ok = conf[KP_NOSE] >= min_conf

    torso_angle = None
    if shoulder is not None and hip is not None:
        dx, dy = hip - shoulder
        torso_angle = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))

    # Fallback when the hips are hidden (counters, shelves, tables, other
    # people): the head→shoulders direction is also vertical when upright and
    # horizontal when lying, just noisier, so it is used only with backup.
    neck_angle = None
    if torso_angle is None and shoulder is not None and nose_ok:
        dx, dy = shoulder - kpts[KP_NOSE]
        if math.hypot(dx, dy) > 0.05 * size:      # too short to be meaningful otherwise
            neck_angle = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))

    head_hip = None
    if nose_ok and hip is not None:
        head_hip = float((hip[1] - kpts[KP_NOSE][1]) / size)

    # Vertical reference point for the drop cue: hips if visible, else box centre
    hip_y = float(hip[1]) if hip is not None else float((y1 + y2) / 2.0)

    return {"torso_angle": torso_angle, "neck_angle": neck_angle, "aspect": aspect,
            "head_hip": head_hip, "hip_y": hip_y, "size": size}


def is_fallen_posture(f: dict, cfg: DetectorConfig) -> bool:
    wide_box = f["aspect"] > cfg.box_aspect_ratio
    head_low = f["head_hip"] is not None and f["head_hip"] < cfg.head_hip_ratio
    if f["torso_angle"] is not None:
        return f["torso_angle"] > cfg.torso_angle_deg and (wide_box or head_low)
    if f.get("neck_angle") is not None:
        return f["neck_angle"] > cfg.torso_angle_deg and wide_box
    return wide_box and head_low


# =============================================================================
# PER-PERSON STATE
# =============================================================================

@dataclass
class Person:
    uid: int                                  # stable display ID (survives re-association)
    track_id: int
    motion: deque = field(default_factory=deque)   # (t, kpts, conf, size)
    hips: deque = field(default_factory=deque)     # (t, hip_y, size)
    trace: deque = field(default_factory=deque)    # (t, kpts, conf, box) for clips/training
    last_seen: float = 0.0
    box: Optional[np.ndarray] = None
    kpts: Optional[np.ndarray] = None
    conf: Optional[np.ndarray] = None
    features: dict = field(default_factory=dict)
    status: str = STATUS_OK
    fallen: bool = False
    stasis_start: Optional[float] = None
    stasis_seconds: float = 0.0
    confirm_needed: float = 0.0
    last_drop_time: Optional[float] = None
    bystanders: int = 0
    alarm: bool = False
    alarm_time: Optional[float] = None
    priority: str = PRIORITY_NORMAL
    upright_since: Optional[float] = None
    in_ignore_zone: bool = False

    @property
    def drop_recent(self) -> bool:
        return self.last_drop_time is not None


# =============================================================================
# ENGINE
# =============================================================================

class FallDetector:
    """
    Feed it one frame of detections at a time:

        events = detector.update(detections, t, frame_w, frame_h)

    detections: list of dicts with keys
        track_id (int), box (x1,y1,x2,y2 px), kpts (17,2 px), conf (17,)
    Returns a list of event dicts (FALL_DETECTED, RECOVERED, ALARM_TRACK_LOST).
    Current per-person state is available in detector.people / visible_people().
    """

    def __init__(self, cfg: DetectorConfig, ignore_zones=None):
        self.cfg = cfg
        self.ignore_zones = [list(map(tuple, z)) for z in (ignore_zones or [])]
        self.people: dict[int, Person] = {}      # uid -> Person
        self._track_to_uid: dict[int, int] = {}
        self._next_uid = 1
        self.visible_uids: set[int] = set()

    # ------------------------------------------------------------------
    def reset(self):
        """Forget everyone (e.g. camera changed or stream restarted)."""
        self.people.clear()
        self._track_to_uid.clear()
        self.visible_uids.clear()

    def visible_people(self):
        return [self.people[u] for u in self.visible_uids if u in self.people]

    # ------------------------------------------------------------------
    def update(self, detections: list, t: float, frame_w: int, frame_h: int) -> list:
        events = []
        cfg = self.cfg
        seen = set()

        # 1) Assign detections to people (with re-association on ID switches)
        for det in detections:
            person = self._resolve_person(det, t, seen)
            seen.add(person.uid)
            self._ingest(person, det, t, frame_w, frame_h)

        self.visible_uids = seen

        # 2) Context: bystanders around anyone in a fallen posture
        visible = [self.people[u] for u in seen]
        for p in visible:
            p.bystanders = 0
            if p.fallen:
                c = box_center(p.box)
                radius = cfg.bystander_radius * p.features["size"]
                for q in visible:
                    if q is p or q.fallen:
                        continue
                    if np.linalg.norm(box_center(q.box) - c) <= radius:
                        p.bystanders += 1

        # 3) Temporal logic per visible person
        for p in visible:
            events.extend(self._step(p, t))

        # 4) People not seen this frame
        events.extend(self._handle_missing(seen, t))
        return events

    # ------------------------------------------------------------------
    def _resolve_person(self, det, t, seen) -> Person:
        tid = int(det["track_id"])
        uid = self._track_to_uid.get(tid)
        if uid is not None and uid in self.people:
            return self.people[uid]

        # New tracker ID. Trackers often switch IDs when someone's pose changes
        # sharply — lying still (hard to detect) or getting up from the floor.
        # Continue the state of a recently lost person on the floor when:
        #   (a) the new box almost matches theirs (still lying), or
        #   (b) they are in ALARM, vanished within the grace period, and the
        #       new person stands where they lay (getting up). The event stays
        #       open for staff either way, so a wrong match only adds "got up".
        best, best_score = None, 0.0
        new_box = det["box"]
        for p in self.people.values():
            if p.uid in seen or p.box is None or not (p.fallen or p.alarm):
                continue
            missing = t - p.last_seen
            if missing > self.cfg.track_grace_sec and not p.alarm:
                continue
            score = iou(new_box, p.box)
            if score < self.cfg.reassociate_iou:
                score = 0.0
                if p.alarm and missing <= self.cfg.track_grace_sec and _stands_on(new_box, p.box):
                    score = self.cfg.reassociate_iou   # weakest valid match
            if score > best_score:
                best, best_score = p, score
        if best is not None:
            self._track_to_uid.pop(best.track_id, None)
            best.track_id = tid
            self._track_to_uid[tid] = best.uid
            return best

        p = Person(uid=self._next_uid, track_id=tid, last_seen=t)
        self._next_uid += 1
        self.people[p.uid] = p
        self._track_to_uid[tid] = p.uid
        return p

    def _ingest(self, p: Person, det, t, frame_w, frame_h):
        cfg = self.cfg
        box = np.asarray(det["box"], dtype=float)
        kpts = np.asarray(det["kpts"], dtype=float)
        conf = np.asarray(det["conf"], dtype=float)

        p.last_seen, p.box, p.kpts, p.conf = t, box, kpts, conf
        f = compute_posture(kpts, conf, box, cfg.keypoint_conf)
        p.features = f
        p.fallen = is_fallen_posture(f, cfg)

        # Rolling histories (time-based so they work at any frame rate)
        p.motion.append((t, kpts, conf, f["size"]))
        while p.motion and t - p.motion[0][0] > cfg.motion_window_sec:
            p.motion.popleft()
        p.hips.append((t, f["hip_y"], f["size"]))
        while p.hips and t - p.hips[0][0] > cfg.drop_window_sec:
            p.hips.popleft()
        p.trace.append((t, kpts, conf, box))
        while p.trace and t - p.trace[0][0] > cfg.trace_sec:
            p.trace.popleft()

        # Drop cue: hips now lower than at some point in the last window
        # by >= drop_distance of the body size measured back then.
        for (t0, y0, s0) in p.hips:
            if (f["hip_y"] - y0) / max(s0, 1.0) >= cfg.drop_distance:
                p.last_drop_time = t
                break
        if p.last_drop_time is not None and t - p.last_drop_time > cfg.drop_memory_sec:
            p.last_drop_time = None

        # Ignore zones use the person's ground point (bottom-centre of box), normalized
        gx = (box[0] + box[2]) / 2.0 / max(frame_w, 1)
        gy = box[3] / max(frame_h, 1)
        p.in_ignore_zone = any(point_in_polygon(gx, gy, z) for z in self.ignore_zones)

    def _motion(self, p: Person) -> float:
        cfg = self.cfg
        if len(p.motion) < cfg.min_samples_for_motion:
            return float("inf")
        items = list(p.motion)
        speeds = []
        for (t0, k0, c0, s0), (t1, k1, c1, s1) in zip(items[:-1], items[1:]):
            dt = t1 - t0
            if dt <= 0:
                continue
            mask = (c0 >= cfg.keypoint_conf) & (c1 >= cfg.keypoint_conf)
            if mask.sum() < 3:
                continue
            disp = np.linalg.norm(k1[mask] - k0[mask], axis=1).mean()
            speeds.append(disp / ((s0 + s1) / 2.0) / dt)
        return float(np.mean(speeds)) if speeds else float("inf")

    def _step(self, p: Person, t: float) -> list:
        cfg = self.cfg
        events = []
        still = self._motion(p) < cfg.stasis_motion_threshold
        corroborated = p.drop_recent or p.bystanders > 0
        p.confirm_needed = (cfg.confirm_with_drop_sec if corroborated
                            else cfg.confirm_without_drop_sec)

        if p.fallen and p.in_ignore_zone and not p.alarm:
            p.stasis_start, p.stasis_seconds = None, 0.0
            p.status = STATUS_IGNORED
            return events

        if p.fallen and still:
            p.upright_since = None
            if p.stasis_start is None:
                p.stasis_start = t
            p.stasis_seconds = t - p.stasis_start
            if not p.alarm and p.stasis_seconds >= p.confirm_needed:
                p.alarm = True
                p.alarm_time = t
                p.priority = PRIORITY_HIGH if corroborated else PRIORITY_NORMAL
                events.append(self._event("FALL_DETECTED", p, t))
        else:
            p.stasis_start, p.stasis_seconds = None, 0.0
            if p.alarm:
                if p.fallen:
                    p.upright_since = None       # still on the floor, just moving
                elif p.upright_since is None:
                    p.upright_since = t
                elif t - p.upright_since >= cfg.recovery_sec:
                    p.alarm = False
                    p.upright_since = None
                    events.append(self._event("RECOVERED", p, t))

        # Bystanders arriving after the alarm raise its priority
        if p.alarm and p.bystanders > 0 and p.priority != PRIORITY_HIGH:
            p.priority = PRIORITY_HIGH
            events.append(self._event("PRIORITY_RAISED", p, t))

        if p.alarm:
            p.status = STATUS_ALARM
        elif p.stasis_start is not None:
            p.status = STATUS_POTENTIAL
        else:
            p.status = STATUS_OK
        return events

    def _handle_missing(self, seen: set, t: float) -> list:
        events = []
        for uid in list(self.people):
            if uid in seen:
                continue
            p = self.people[uid]
            missing = t - p.last_seen
            if missing <= self.cfg.track_grace_sec:
                continue
            if p.alarm and missing <= self.cfg.track_forget_sec:
                continue   # keep a fallen person's alarm alive while hidden
            if p.alarm:
                events.append(self._event("ALARM_TRACK_LOST", p, t))
            self._track_to_uid.pop(p.track_id, None)
            del self.people[uid]
        return events

    @staticmethod
    def _event(kind: str, p: Person, t: float) -> dict:
        f = p.features
        return {
            "type": kind,
            "t": t,
            "person_uid": p.uid,
            "priority": p.priority,
            "drop_detected": p.drop_recent,
            "bystanders": p.bystanders,
            "stasis_seconds": round(p.stasis_seconds, 2),
            "torso_angle": None if f.get("torso_angle") is None else round(f["torso_angle"], 1),
            "aspect": None if f.get("aspect") is None else round(f["aspect"], 3),
            "head_hip": None if f.get("head_hip") is None else round(f["head_hip"], 3),
            "box": None if p.box is None else [round(float(v), 1) for v in p.box],
        }
