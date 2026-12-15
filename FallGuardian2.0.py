"""
Fall Guardian — Multi-Person Fall Detection
===============================================
Senior IT Project (v2)

Real-time fall / unconscious-person detection for EVERY person visible
to a single camera.

What changed from v1
--------------------
* Pose model: MediaPipe Pose (1 person) -> YOLO11-Pose (many people).
  YOLO-Pose returns the 17-keypoint COCO skeleton for every person it
  detects in one forward pass.
* Tracking: ByteTrack (built into Ultralytics) gives every person a
  stable ID across frames, so each person gets their OWN history buffer,
  stasis timer and alarm state.
* Scale-invariant features: in a mall, people far from the camera are
  small and high in the frame, so v1's "head Y > 55% of the frame" rule
  breaks. v2 measures posture relative to each person's own body:
    - torso angle from vertical (shoulders -> hips)
    - bounding-box aspect ratio (wider than tall = lying)
    - head height above hips, divided by body size
  Motion is measured in body-heights per SECOND, so it is independent of
  distance from the camera and of the frame rate (which drops when many
  people are in view).
* Occlusion handling: keypoints with low confidence are ignored, and
  hips stand in for ankles (ankles are often hidden in crowds).
* Track loss: detectors often miss a person lying on the floor. A short
  grace period keeps their state alive, and an active alarm stays on
  screen even if the person is no longer detected.

Install:
    pip install ultralytics opencv-python numpy
    (the model weights download automatically on first run)

Run:
    python digital_guardian_multi.py            # starts on the first camera found
    python digital_guardian_multi.py 0          # camera index
    python digital_guardian_multi.py rtsp://... # IP / CCTV stream
    python digital_guardian_multi.py video.mp4  # recorded footage

Hotkeys:
    c   — switch to the next camera (live, no restart)
    1–9 — jump directly to camera #1–#9 in the list printed at startup
    p   — toggle privacy mode
    q   — quit
"""

import csv
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO


# =============================================================================
# CONFIGURATION
# =============================================================================

# --- Model / tracker ---------------------------------------------------------
# n = fastest (CPU / laptop). s or m = more accurate, needs a GPU for real time.
MODEL_PATH       = "yolo11n-pose.pt"
TRACKER_CFG      = "bytetrack.yaml"   # or "botsort.yaml" (better re-ID, slower)
DETECTION_CONF   = 0.40               # min person-detection confidence
KEYPOINT_CONF    = 0.50               # ignore keypoints below this confidence
INFER_IMGSZ      = 640                # larger (e.g. 960) helps with far-away people
DEVICE           = None               # None = auto, "0" = first GPU, "cpu", "mps"

# --- Fall-detection thresholds (all relative to each person's body) ---------
TORSO_ANGLE_DEG          = 60.0  # torso tilt from vertical; 0 = upright, 90 = flat
BOX_ASPECT_RATIO         = 1.0   # bbox width / height; > 1 means wider than tall
HEAD_HIP_RATIO           = 0.20  # (hip_y - head_y) / body size; standing ≈ 0.4–0.5
STASIS_MOTION_THRESHOLD  = 0.30  # mean joint speed, in body-sizes per second
STASIS_DURATION_SEC      = 10.0  # required immobility duration
HISTORY_BUFFER_SIZE      = 30    # frames of keypoint history per person
MIN_HISTORY_FOR_MOTION   = 10    # don't judge stillness on fewer frames
RECOVERY_FRAMES          = 15    # consecutive upright frames to clear an alarm

# --- Track lifetime ----------------------------------------------------------
TRACK_GRACE_SEC   = 3.0    # person missing < this: keep state untouched
TRACK_FORGET_SEC  = 30.0   # alarmed person missing > this: drop from memory

# --- Output ------------------------------------------------------------------
LOG_FILE              = "fall_detection_log_multi.csv"
PRIVACY_MODE_DEFAULT  = True
MIRROR_FRAME          = False   # True for a selfie-style webcam; False for CCTV

# --- Camera source -----------------------------------------------------------
CAMERA_SOURCE = None   # optional extra source (e.g. an RTSP URL) added to the camera list

# --- COCO-17 keypoint indices (YOLO-Pose) ------------------------------------
KP_NOSE        = 0
KP_L_SHOULDER  = 5
KP_R_SHOULDER  = 6
KP_L_HIP       = 11
KP_R_HIP       = 12
KP_L_ANKLE     = 15
KP_R_ANKLE     = 16

COCO_SKELETON = [
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12),
    (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8, 10),
    (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
]

# BGR colors per status
COLOR_OK        = (0, 255, 0)
COLOR_POTENTIAL = (0, 165, 255)
COLOR_ALARM     = (0, 0, 255)


# =============================================================================
# PER-PERSON STATE
# =============================================================================

@dataclass
class PersonState:
    """Everything we remember about one tracked person."""
    # Each entry: (timestamp, keypoints (17,2) px, confidences (17,), body_size px)
    history: deque = field(default_factory=lambda: deque(maxlen=HISTORY_BUFFER_SIZE))
    stasis_start: Optional[float] = None
    alarm: bool = False
    upright_frames: int = 0
    last_seen: float = 0.0
    last_box: Optional[np.ndarray] = None
    last_kpts: Optional[np.ndarray] = None
    last_conf: Optional[np.ndarray] = None
    stasis_seconds: float = 0.0


# =============================================================================
# CSV LOGGING
# =============================================================================

def init_log_file(path: str) -> None:
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow([
                "timestamp", "person_id", "event",
                "torso_angle_deg", "box_aspect", "head_hip_ratio",
                "stasis_seconds",
            ])


def _fmt(v: Optional[float], digits: int = 3) -> str:
    return "" if v is None else f"{v:.{digits}f}"


def log_event(path: str, person_id: int, event: str, feats: dict,
              stasis_sec: float) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow([
            timestamp, person_id, event,
            _fmt(feats.get("torso_angle"), 1),
            _fmt(feats.get("aspect")),
            _fmt(feats.get("head_hip")),
            f"{stasis_sec:.2f}",
        ])
    print(f"[{timestamp}] person {person_id}: {event}")


# =============================================================================
# FEATURE EXTRACTION
# =============================================================================

def _midpoint(kpts: np.ndarray, conf: np.ndarray, a: int, b: int):
    """Midpoint of two keypoints, falling back to whichever one is visible."""
    ok_a, ok_b = conf[a] >= KEYPOINT_CONF, conf[b] >= KEYPOINT_CONF
    if ok_a and ok_b:
        return (kpts[a] + kpts[b]) / 2.0
    if ok_a:
        return kpts[a]
    if ok_b:
        return kpts[b]
    return None


def body_size(box: np.ndarray) -> float:
    """Characteristic size of a person in pixels (longest bbox side).
    Using the longest side keeps it stable whether standing or lying."""
    x1, y1, x2, y2 = box
    return float(max(x2 - x1, y2 - y1, 1.0))


def compute_posture(kpts: np.ndarray, conf: np.ndarray, box: np.ndarray) -> dict:
    """
    Scale-invariant posture features for one person.

    torso_angle : degrees between the shoulder->hip axis and vertical.
                  ~0–20 standing/sitting, ~70–90 lying. None if not visible.
    aspect      : bbox width / height. Standing ≈ 0.3–0.6, lying > 1.
    head_hip    : (hip_y - head_y) / body_size. Positive = head above hips.
                  Standing ≈ 0.4–0.5, lying ≈ 0 or negative. None if hidden.
    """
    x1, y1, x2, y2 = box
    aspect = float((x2 - x1) / max(y2 - y1, 1.0))
    size = body_size(box)

    shoulder = _midpoint(kpts, conf, KP_L_SHOULDER, KP_R_SHOULDER)
    hip      = _midpoint(kpts, conf, KP_L_HIP, KP_R_HIP)

    torso_angle = None
    if shoulder is not None and hip is not None:
        dx, dy = hip - shoulder
        torso_angle = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))

    head_hip = None
    if conf[KP_NOSE] >= KEYPOINT_CONF and hip is not None:
        head_hip = float((hip[1] - kpts[KP_NOSE][1]) / size)

    return {"torso_angle": torso_angle, "aspect": aspect, "head_hip": head_hip}


def is_fallen_posture(f: dict) -> bool:
    """
    Combine the three cues. Torso angle is the strongest signal; it must be
    backed up by at least one other cue. If the torso is hidden (occlusion),
    both remaining cues must agree.
    """
    wide_box = f["aspect"] > BOX_ASPECT_RATIO
    head_low = f["head_hip"] is not None and f["head_hip"] < HEAD_HIP_RATIO

    if f["torso_angle"] is not None:
        horizontal = f["torso_angle"] > TORSO_ANGLE_DEG
        return horizontal and (wide_box or head_low)
    return wide_box and head_low


def compute_motion(history: deque) -> float:
    """
    Mean joint speed in body-sizes per second over the history window.
    Only joints confidently detected in both frames are compared, so a
    keypoint flickering in and out doesn't look like movement.
    """
    if len(history) < MIN_HISTORY_FOR_MOTION:
        return float("inf")  # not enough evidence -> treat as moving

    items = list(history)
    speeds = []
    for (t0, k0, c0, s0), (t1, k1, c1, s1) in zip(items[:-1], items[1:]):
        dt = t1 - t0
        if dt <= 0:
            continue
        mask = (c0 >= KEYPOINT_CONF) & (c1 >= KEYPOINT_CONF)
        if mask.sum() < 3:
            continue
        disp = np.linalg.norm(k1[mask] - k0[mask], axis=1).mean()
        speeds.append(disp / ((s0 + s1) / 2.0) / dt)
    return float(np.mean(speeds)) if speeds else float("inf")


# =============================================================================
# PER-PERSON UPDATE
# =============================================================================

def update_person(pid: int, st: PersonState, kpts, conf, box, now: float) -> str:
    """Run the fall logic for one person. Returns 'OK', 'POTENTIAL' or 'ALARM'."""
    st.last_seen, st.last_box, st.last_kpts, st.last_conf = now, box, kpts, conf
    st.history.append((now, kpts, conf, body_size(box)))

    feats  = compute_posture(kpts, conf, box)
    fallen = is_fallen_posture(feats)
    still  = compute_motion(st.history) < STASIS_MOTION_THRESHOLD

    if fallen and still:
        st.upright_frames = 0
        if st.stasis_start is None:
            st.stasis_start = now
        st.stasis_seconds = now - st.stasis_start
        if st.stasis_seconds >= STASIS_DURATION_SEC and not st.alarm:
            st.alarm = True
            log_event(LOG_FILE, pid, "FALL_DETECTED", feats, st.stasis_seconds)
    else:
        st.stasis_start = None
        st.stasis_seconds = 0.0
        if st.alarm:
            # Require several upright frames in a row so a single noisy
            # frame can't silently clear a real alarm.
            st.upright_frames = st.upright_frames + 1 if not fallen else 0
            if st.upright_frames >= RECOVERY_FRAMES:
                st.alarm = False
                st.upright_frames = 0
                log_event(LOG_FILE, pid, "RECOVERED", feats, 0.0)

    if st.alarm:
        return "ALARM"
    if st.stasis_start is not None:
        return "POTENTIAL"
    return "OK"


def prune_missing(people: dict, seen: set, now: float) -> None:
    """Handle people the tracker didn't report this frame."""
    for pid in list(people.keys()):
        if pid in seen:
            continue
        st = people[pid]
        missing = now - st.last_seen
        if missing <= TRACK_GRACE_SEC:
            continue                      # brief dropout: keep everything
        if st.alarm and missing <= TRACK_FORGET_SEC:
            continue                      # keep alarm visible until someone responds
        if st.alarm:
            log_event(LOG_FILE, pid, "ALARM_TRACK_LOST", {}, 0.0)
        del people[pid]


# =============================================================================
# RENDERING
# =============================================================================

def draw_person(canvas, kpts, conf, box, label: str, color) -> None:
    for a, b in COCO_SKELETON:
        if conf[a] >= KEYPOINT_CONF and conf[b] >= KEYPOINT_CONF:
            cv2.line(canvas, tuple(map(int, kpts[a])), tuple(map(int, kpts[b])),
                     (0, 255, 255), 2)
    for (x, y), c in zip(kpts, conf):
        if c >= KEYPOINT_CONF:
            cv2.circle(canvas, (int(x), int(y)), 4, (0, 255, 0), -1)

    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    ty = max(y1, th + 50)  # keep label below the HUD bar
    cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
    cv2.putText(canvas, label, (x1 + 4, ty - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)


def person_label(pid: int, status: str, st: PersonState, visible: bool) -> tuple:
    if status == "ALARM":
        text, color = f"ID {pid}: FALL", COLOR_ALARM
    elif status == "POTENTIAL":
        text, color = f"ID {pid}: still {st.stasis_seconds:0.1f}s", COLOR_POTENTIAL
    else:
        text, color = f"ID {pid}", COLOR_OK
    if not visible:
        text += " (not visible)"
    return text, color


# =============================================================================
# CAMERA MANAGEMENT (live switching)
# =============================================================================

def scan_cameras(max_index: int = 6) -> list:
    """Return [(source, label), ...] for every local camera OpenCV can open."""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            label = f"Camera {i}" + (" (built-in)" if i == 0 else " (external)")
            found.append((i, label))
        cap.release()
    return found


def open_camera(source):
    """Open a source and confirm it actually delivers frames.
    Some backends report 'opened' for a camera that is busy or unplugged."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        return None
    ok, _ = cap.read()
    if not ok:
        cap.release()
        return None
    return cap


def reset_tracking(model, people: dict) -> None:
    """
    Forget everyone when the camera changes. Track IDs, motion history and
    stillness timers from one camera mean nothing in another camera's view,
    and the tracker would otherwise try to match people across two
    unrelated scenes.
    """
    for pid, st in people.items():
        if st.alarm:
            log_event(LOG_FILE, pid, "ALARM_CLEARED_CAMERA_SWITCH", {}, 0.0)
    people.clear()

    predictor = getattr(model, "predictor", None)
    trackers = getattr(predictor, "trackers", None) if predictor else None
    try:
        for t in trackers or []:
            t.reset()
    except Exception:
        # Fallback: drop the predictor; Ultralytics rebuilds it (with fresh
        # trackers) on the next .track() call. Model weights stay loaded.
        model.predictor = None


class CameraManager:
    """Holds the list of available sources and the currently open one."""

    def __init__(self, cameras: list, start_pos: int = 0):
        self.cameras = cameras
        self.pos = start_pos
        self.cap = None

    @property
    def source(self):
        return self.cameras[self.pos][0]

    @property
    def label(self) -> str:
        return f"[{self.pos + 1}] {self.cameras[self.pos][1]}"

    def open_current(self) -> bool:
        self.cap = open_camera(self.source)
        return self.cap is not None

    def switch_to(self, new_pos: int) -> tuple:
        """
        Try to open cameras[new_pos]. On success the old camera is released;
        on failure the current camera keeps running.
        Returns (switched: bool, message: str).
        """
        if not (0 <= new_pos < len(self.cameras)):
            return False, f"No camera #{new_pos + 1}"
        if new_pos == self.pos and self.cap is not None:
            return False, f"Already on {self.label}"

        new_source, new_label = self.cameras[new_pos]
        new_cap = open_camera(new_source)
        if new_cap is None:
            return False, f"Could not open {new_label}"

        if self.cap is not None:
            self.cap.release()
        self.cap, self.pos = new_cap, new_pos
        return True, f"Switched to {self.label}"

    def switch_next(self, skip_current: bool = True) -> tuple:
        """Cycle forward to the next camera that actually opens."""
        n = len(self.cameras)
        if n < 2:
            return False, "Only one camera available"
        for step in range(1, n):
            ok, msg = self.switch_to((self.pos + step) % n)
            if ok:
                return ok, msg
        return False, "No other camera could be opened"

    def release(self):
        if self.cap is not None:
            self.cap.release()


def build_camera_list() -> tuple:
    """Scan local cameras and merge in a CLI source if one was given.
    Returns (cameras, start_pos)."""
    print("[INFO] Scanning for cameras …")
    cameras = scan_cameras()

    start_pos = 0
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        src = int(arg) if arg.isdigit() else arg
        idx = next((i for i, (s, _) in enumerate(cameras) if s == src), None)
        if idx is None:
            cameras.insert(0, (src, str(src) if isinstance(src, str) else f"Camera {src}"))
            start_pos = 0
        else:
            start_pos = idx
    elif CAMERA_SOURCE is not None:
        cameras.insert(0, (CAMERA_SOURCE, str(CAMERA_SOURCE)))

    if not cameras:
        print("[ERROR] No cameras found.")
        sys.exit(1)

    print("[INFO] Available cameras (press the number key to switch, 'c' to cycle):")
    for i, (_, label) in enumerate(cameras):
        print(f"  [{i + 1}] {label}")
    return cameras, start_pos


# =============================================================================
# MAIN LOOP
# =============================================================================

MESSAGE_SHOW_SEC = 2.5   # how long on-screen notices (e.g. camera switched) stay


def main():
    init_log_file(LOG_FILE)
    print(f"[INFO] Digital Guardian (multi-person) started. Logs → {LOG_FILE}")
    print("[INFO] Keys: 'c' next camera, '1'-'9' pick camera, "
          "'p' privacy mode, 'q' quit.")

    cameras, start_pos = build_camera_list()
    cams = CameraManager(cameras, start_pos)
    if not cams.open_current():
        print(f"[WARN] Could not open {cams.label}, trying the others …")
        ok, msg = cams.switch_next()
        if not ok:
            print("[ERROR] No camera could be opened.")
            return
    print(f"[INFO] Using {cams.label}")

    print(f"[INFO] Loading model {MODEL_PATH} …")
    model = YOLO(MODEL_PATH)
    track_kwargs = dict(persist=True, tracker=TRACKER_CFG, conf=DETECTION_CONF,
                        imgsz=INFER_IMGSZ, verbose=False)
    if DEVICE is not None:
        track_kwargs["device"] = DEVICE

    people: dict[int, PersonState] = {}
    privacy_mode = PRIVACY_MODE_DEFAULT
    fps_t, fps = time.time(), 0.0
    notice, notice_until = "", 0.0

    def show_notice(text: str):
        nonlocal notice, notice_until
        notice, notice_until = text, time.time() + MESSAGE_SHOW_SEC
        print(f"[INFO] {text}")

    try:
        while True:
            ok, frame = cams.cap.read()
            if not ok:
                # A video file ended → stop. A live camera died (e.g. the
                # external one was unplugged) → fall back to another camera.
                if isinstance(cams.source, str) and not cams.source.startswith(("rtsp", "http")):
                    break
                lost = cams.label
                switched, _ = cams.switch_next()
                if not switched:
                    print(f"[ERROR] Lost {lost} and no other camera is available.")
                    break
                reset_tracking(model, people)
                show_notice(f"Lost {lost} — now on {cams.label}")
                continue

            if MIRROR_FRAME:
                frame = cv2.flip(frame, 1)

            now = time.time()
            r = model.track(frame, **track_kwargs)[0]

            seen, statuses = set(), {}
            if r.boxes is not None and r.boxes.id is not None and r.keypoints is not None:
                ids   = r.boxes.id.int().cpu().tolist()
                boxes = r.boxes.xyxy.cpu().numpy()
                kxy   = r.keypoints.xy.cpu().numpy()
                kconf = (r.keypoints.conf.cpu().numpy()
                         if r.keypoints.conf is not None
                         else np.ones(kxy.shape[:2], dtype=np.float32))

                for pid, box, kpts, conf in zip(ids, boxes, kxy, kconf):
                    st = people.setdefault(pid, PersonState())
                    statuses[pid] = update_person(pid, st, kpts, conf, box, now)
                    seen.add(pid)

            prune_missing(people, seen, now)

            # ─── RENDER ─────────────────────────────────────────────
            display = (np.zeros_like(frame) if privacy_mode else frame.copy())
            n_alarm = 0
            for pid, st in people.items():
                visible = pid in seen
                if not visible and not st.alarm:
                    continue  # brief dropout of a normal person: don't draw stale box
                status = statuses.get(pid, "ALARM" if st.alarm else "OK")
                n_alarm += status == "ALARM"
                text, color = person_label(pid, status, st, visible)
                draw_person(display, st.last_kpts, st.last_conf, st.last_box,
                            text, color)

            # FPS (smoothed)
            dt = now - fps_t
            fps_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            # HUD (top bar)
            w = display.shape[1]
            cv2.rectangle(display, (0, 0), (w, 40), (0, 0, 0), -1)
            if n_alarm:
                hud, hud_color = f"ALARM: {n_alarm} FALL(S) DETECTED", COLOR_ALARM
            else:
                hud, hud_color = f"MONITORING - {len(seen)} people", COLOR_OK
            cv2.putText(display, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, hud_color, 2)
            mode = "PRIVACY" if privacy_mode else "CAMERA"
            right = f"{cams.label} | {mode} | {fps:4.1f} FPS"
            (rw, _), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.putText(display, right, (w - rw - 10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 2)

            # Temporary notice (bottom bar)
            if notice and time.time() < notice_until:
                h = display.shape[0]
                cv2.rectangle(display, (0, h - 36), (w, h), (40, 40, 40), -1)
                cv2.putText(display, notice, (10, h - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("Digital Guardian", display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("p"):
                privacy_mode = not privacy_mode
                show_notice(f"Privacy mode {'ON' if privacy_mode else 'OFF'}")
            elif key == ord("c"):
                switched, msg = cams.switch_next()
                if switched:
                    reset_tracking(model, people)
                show_notice(msg)
            elif ord("1") <= key <= ord("9"):
                switched, msg = cams.switch_to(key - ord("1"))
                if switched:
                    reset_tracking(model, people)
                show_notice(msg)

    finally:
        cams.release()
        cv2.destroyAllWindows()
        print("[INFO] Shutdown complete.")


if __name__ == "__main__":
    main()