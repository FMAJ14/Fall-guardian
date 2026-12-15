"""
Digital Guardian — Fall Detection with a Self-Trained Model
============================================================
Senior IT Project (v3)

Real-time fall detection from a single camera using a CNN we designed and
trained ourselves (FallGuardian_train_model.ipynb). No YOLO and no
pretrained weights are used anywhere.

What changed from v2
--------------------
* Model: YOLO11-Pose (pretrained, third-party) -> FallCNN, our own 5-block
  convolutional network trained from scratch on our fall dataset.
  It looks at the whole frame and outputs P(fall).
* Runtime: the trained model is exported to ONNX and run with OpenCV's DNN
  module, so the app needs only OpenCV + NumPy (no PyTorch, no Ultralytics).
* Decision logic: per-frame probabilities are smoothed (EMA) and the alarm
  needs the fall state to persist for FALL_CONFIRM_SEC, so one bad frame
  can't trigger it. Hysteresis (separate enter / exit thresholds) and a
  recovery timer stop the alarm from flickering.
* Privacy mode: v2 drew skeletons on a black screen; v3 has no skeleton,
  so the video is heavily pixelated instead.
* Limitation vs v2: the model judges the scene as a whole, so it reports
  "a fall in view" rather than which person fell, and has no per-person IDs.
* This model is less accurate and has a much higher error rate

Install:
    pip install opencv-python numpy

Files needed next to this script (download them from the training notebook):
    fall_cnn.onnx   the trained model
    fall_cnn.json   its input size and normalisation settings

Run:
    python FallGuardian3.0.py            # starts on the first camera found
    python FallGuardian3.0.py 0          # camera index
    python FallGuardian3.0.py rtsp://... # IP / CCTV stream
    python FallGuardian3.0.py video.mp4  # recorded footage

Hotkeys:
    c   — switch to the next camera (live, no restart)
    1–9 — jump directly to camera #1–#9 in the list printed at startup
    p   — toggle privacy mode
    q   — quit
"""

import csv
import json
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np


# =============================================================================
# CONFIGURATION
# =============================================================================

# --- Model -------------------------------------------------------------------
HERE        = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(HERE, "fall_cnn.onnx")
META_PATH   = os.path.join(HERE, "fall_cnn.json")
USE_CUDA    = False      # True only if your OpenCV build has CUDA support

# --- Fall-decision thresholds ------------------------------------------------
FALL_THRESHOLD     = 0.60   # smoothed P(fall) above this = fallen state
RECOVER_THRESHOLD  = 0.40   # smoothed P(fall) below this = upright again
SMOOTHING          = 0.30   # EMA weight of the newest frame (0..1; lower = smoother)
FALL_CONFIRM_SEC   = 5.0    # fallen state must last this long to raise the alarm
RECOVERY_SEC       = 2.0    # upright state must last this long to clear the alarm

# --- Output ------------------------------------------------------------------
LOG_FILE              = "fall_detection_log_v3.csv"
PRIVACY_MODE_DEFAULT  = True
PRIVACY_PIXELS        = 24      # width of the pixelated image in privacy mode
MIRROR_FRAME          = False   # True for a selfie-style webcam; False for CCTV

# --- Camera source -----------------------------------------------------------
CAMERA_SOURCE = None   # optional extra source (e.g. an RTSP URL) added to the camera list

# BGR colors per status
COLOR_OK        = (0, 255, 0)
COLOR_POTENTIAL = (0, 165, 255)
COLOR_ALARM     = (0, 0, 255)


# =============================================================================
# OUR MODEL
# =============================================================================

class FallModel:
    """Wraps the self-trained FallCNN (ONNX) and returns P(fall) for a frame."""

    def __init__(self, model_path: str, meta_path: str):
        for p in (model_path, meta_path):
            if not os.path.exists(p):
                print(f"[ERROR] Missing {os.path.basename(p)}. Train the model with "
                      "FallGuardian_train_model.ipynb and put fall_cnn.onnx and "
                      "fall_cnn.json next to this script.")
                sys.exit(1)
        meta = json.load(open(meta_path))
        self.size = int(meta["img_size"])
        self.mean = np.array(meta["mean"], dtype=np.float32)
        self.std  = np.array(meta["std"], dtype=np.float32)
        self.fall_index = meta.get("classes", ["not_fall", "fall"]).index("fall")
        self.net = cv2.dnn.readNetFromONNX(model_path)
        if USE_CUDA:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        if "test_metrics" in meta:
            m = meta["test_metrics"]
            print(f"[INFO] Model test results: accuracy {m['acc']:.3f}, "
                  f"recall {m['recall']:.3f}, precision {m['precision']:.3f}")

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Same steps as eval_tf in the notebook: resize, RGB, /255, normalise, CHW."""
        img = cv2.resize(frame, (self.size, self.size), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        return img.transpose(2, 0, 1)[None]          # (1, 3, H, W)

    def predict(self, frame: np.ndarray) -> float:
        self.net.setInput(self.preprocess(frame))
        logits = self.net.forward()[0].astype(np.float64)
        e = np.exp(logits - logits.max())
        return float(e[self.fall_index] / e.sum())


# =============================================================================
# FALL STATE (smoothing + timers)
# =============================================================================

class FallMonitor:
    """Turns noisy per-frame probabilities into a stable OK / POTENTIAL / ALARM."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prob = 0.0              # smoothed P(fall)
        self.fallen = False          # inside the fallen state (with hysteresis)
        self.fallen_since = None
        self.upright_since = None
        self.alarm = False

    @property
    def fallen_seconds(self) -> float:
        return 0.0 if self.fallen_since is None else time.time() - self.fallen_since

    def update(self, raw_prob: float, now: float) -> str:
        self.prob = SMOOTHING * raw_prob + (1 - SMOOTHING) * self.prob

        if not self.fallen and self.prob >= FALL_THRESHOLD:
            self.fallen, self.fallen_since = True, now
        elif self.fallen and self.prob < RECOVER_THRESHOLD:
            self.fallen, self.fallen_since = False, None

        if self.fallen:
            self.upright_since = None
            if not self.alarm and now - self.fallen_since >= FALL_CONFIRM_SEC:
                self.alarm = True
                log_event(LOG_FILE, "FALL_DETECTED", self.prob, now - self.fallen_since)
        elif self.alarm:
            if self.upright_since is None:
                self.upright_since = now
            if now - self.upright_since >= RECOVERY_SEC:
                self.alarm, self.upright_since = False, None
                log_event(LOG_FILE, "RECOVERED", self.prob, 0.0)

        if self.alarm:
            return "ALARM"
        return "POTENTIAL" if self.fallen else "OK"


# =============================================================================
# CSV LOGGING
# =============================================================================

def init_log_file(path: str) -> None:
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(["timestamp", "event", "fall_probability", "fallen_seconds"])


def log_event(path: str, event: str, prob: float, seconds: float) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow([timestamp, event, f"{prob:.3f}", f"{seconds:.2f}"])
    print(f"[{timestamp}] {event} (P(fall)={prob:.2f})")


# =============================================================================
# RENDERING
# =============================================================================

def pixelate(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (PRIVACY_PIXELS, max(1, PRIVACY_PIXELS * h // w)),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def draw_probability_bar(canvas, prob: float, color) -> None:
    """Bar at the bottom-left showing the smoothed P(fall) and both thresholds."""
    h = canvas.shape[0]
    x, y, bw, bh = 10, h - 70, 220, 16
    cv2.rectangle(canvas, (x, y), (x + bw, y + bh), (60, 60, 60), -1)
    cv2.rectangle(canvas, (x, y), (x + int(bw * prob), y + bh), color, -1)
    for thr in (RECOVER_THRESHOLD, FALL_THRESHOLD):
        tx = x + int(bw * thr)
        cv2.line(canvas, (tx, y - 3), (tx, y + bh + 3), (255, 255, 255), 1)
    cv2.putText(canvas, f"P(fall) {prob:.2f}", (x, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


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


def reset_state(monitor: FallMonitor) -> None:
    """Forget the fall state when the camera changes: it belongs to the old scene."""
    if monitor.alarm:
        log_event(LOG_FILE, "ALARM_CLEARED_CAMERA_SWITCH", monitor.prob, 0.0)
    monitor.reset()


def main():
    init_log_file(LOG_FILE)
    print(f"[INFO] Digital Guardian v3 (self-trained model) started. Logs → {LOG_FILE}")
    print("[INFO] Keys: 'c' next camera, '1'-'9' pick camera, "
          "'p' privacy mode, 'q' quit.")

    print(f"[INFO] Loading model {os.path.basename(MODEL_PATH)} …")
    model = FallModel(MODEL_PATH, META_PATH)

    cameras, start_pos = build_camera_list()
    cams = CameraManager(cameras, start_pos)
    if not cams.open_current():
        print(f"[WARN] Could not open {cams.label}, trying the others …")
        ok, msg = cams.switch_next()
        if not ok:
            print("[ERROR] No camera could be opened.")
            return
    print(f"[INFO] Using {cams.label}")

    monitor = FallMonitor()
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
                reset_state(monitor)
                show_notice(f"Lost {lost} — now on {cams.label}")
                continue

            if MIRROR_FRAME:
                frame = cv2.flip(frame, 1)

            now = time.time()
            status = monitor.update(model.predict(frame), now)

            # ─── RENDER ─────────────────────────────────────────────
            display = pixelate(frame) if privacy_mode else frame.copy()
            h, w = display.shape[:2]
            color = {"OK": COLOR_OK, "POTENTIAL": COLOR_POTENTIAL, "ALARM": COLOR_ALARM}[status]

            if status != "OK":   # colored frame border while a fall is suspected / confirmed
                cv2.rectangle(display, (0, 0), (w - 1, h - 1), color, 12)
            draw_probability_bar(display, monitor.prob, color)

            # FPS (smoothed)
            dt = now - fps_t
            fps_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            # HUD (top bar)
            cv2.rectangle(display, (0, 0), (w, 40), (0, 0, 0), -1)
            if status == "ALARM":
                hud = "ALARM: FALL DETECTED"
            elif status == "POTENTIAL":
                hud = f"POSSIBLE FALL - {monitor.fallen_seconds:0.1f}s / {FALL_CONFIRM_SEC:.0f}s"
            else:
                hud = "MONITORING"
            cv2.putText(display, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            mode = "PRIVACY" if privacy_mode else "CAMERA"
            right = f"{cams.label} | {mode} | {fps:4.1f} FPS"
            (rw, _), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.putText(display, right, (w - rw - 10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 2)

            # Temporary notice (bottom bar)
            if notice and time.time() < notice_until:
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
                    reset_state(monitor)
                show_notice(msg)
            elif ord("1") <= key <= ord("9"):
                switched, msg = cams.switch_to(key - ord("1"))
                if switched:
                    reset_state(monitor)
                show_notice(msg)

    finally:
        cams.release()
        cv2.destroyAllWindows()
        print("[INFO] Shutdown complete.")


if __name__ == "__main__":
    main()
