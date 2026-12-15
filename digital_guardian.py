"""
Fall Guardian — Fall Detection System
=========================================
Senior IT Project

Real-time fall / unconscious-person detection from a single camera feed.

Pipeline
--------
1. Capture a frame from the webcam (OpenCV).
2. Run MediaPipe Pose to obtain a 33-landmark skeleton.
   (Note: MediaPipe Pose uses 33 landmarks; the classic 17-point figure
   comes from the OpenPose / COCO model. The relevant joints for fall
   detection — nose, shoulders, hips, ankles — are a subset of these 33.)
3. Decide whether the posture looks like a fall (head near floor + body
   horizontal) and whether the body has been motionless long enough.
4. If both conditions hold continuously for >= STASIS_DURATION_SEC,
   raise "ALARM: FALL DETECTED" and append a timestamped row to the
   CSV log.
5. Display either the raw camera + overlay, or, in privacy mode,
   the skeleton-only view on a black background.

Run:
    ›
    python digital_guardian.py

Hotkeys:
    p — toggle privacy mode
    q — quit
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import csv
import os
import sys
from datetime import datetime
from collections import deque


# =============================================================================
# CONFIGURATION
# =============================================================================

# --- Fall-detection thresholds ----------------------------------------------
# All coordinates from MediaPipe are normalized to [0, 1], with the origin
# at the TOP-LEFT of the frame. So a larger Y means lower on screen.

HEAD_FLOOR_THRESHOLD     = 0.55   # Head Y must be > 55% down the frame
HORIZONTAL_BODY_RATIO    = 1.30   # |Δx| / |Δy| of shoulder→ankle axis
STASIS_MOTION_THRESHOLD  = 0.008  # Mean per-joint motion per frame
STASIS_DURATION_SEC      = 10.0   # Required immobility duration
HISTORY_BUFFER_SIZE      = 30     # ~1 s window at 30 FPS

# --- Output ------------------------------------------------------------------
LOG_FILE                 = "fall_detection_log.csv"
PRIVACY_MODE_DEFAULT     = True   # Start in skeleton-only mode

# --- Camera source -----------------------------------------------------------
# Pass an integer index or an RTSP/HTTP URL as the first CLI argument.
# If omitted, the script will scan and let you pick interactively.
CAMERA_SOURCE            = None   # overridden by CLI arg or interactive scan

# --- MediaPipe Pose landmark indices ----------------------------------------
# Full reference: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
LM_NOSE           = 0
LM_LEFT_SHOULDER  = 11
LM_RIGHT_SHOULDER = 12
LM_LEFT_HIP       = 23
LM_RIGHT_HIP      = 24
LM_LEFT_ANKLE     = 27
LM_RIGHT_ANKLE    = 28


# MediaPipe handles
mp_pose           = mp.solutions.pose
mp_drawing        = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


# =============================================================================
# CSV LOGGING
# =============================================================================

def init_log_file(path: str) -> None:
    """Create the CSV with a header row if it does not yet exist."""
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "event",
                "head_y_normalized",
                "body_horizontal_ratio",
                "stasis_seconds",
            ])


def log_event(path: str, event: str, head_y: float,
              ratio: float, stasis_sec: float) -> None:
    """Append one timestamped record describing the event."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            timestamp,
            event,
            f"{head_y:.3f}",
            f"{ratio:.3f}",
            f"{stasis_sec:.2f}",
        ])


# =============================================================================
# PRIVACY-PRESERVING SKELETON RENDERING
# =============================================================================

def render_skeleton_anonymous(frame_shape, pose_landmarks, connections):
    """
    Draw ONLY the skeleton on a pure-black background.

    No facial features, clothing, or environmental context are preserved
    — only the abstract joint structure. This makes the system suitable
    for deployments where privacy compliance is required (e.g., eldercare
    monitoring, HIPAA-sensitive contexts, shared living spaces).
    """
    h, w = frame_shape[:2]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)  # Pure-black frame

    if pose_landmarks is None:
        return canvas

    # Draw bones (connections between joints)
    for start_idx, end_idx in connections:
        start = pose_landmarks.landmark[start_idx]
        end   = pose_landmarks.landmark[end_idx]
        if start.visibility > 0.5 and end.visibility > 0.5:
            x1, y1 = int(start.x * w), int(start.y * h)
            x2, y2 = int(end.x   * w), int(end.y   * h)
            cv2.line(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)

    # Draw joints
    for lm in pose_landmarks.landmark:
        if lm.visibility > 0.5:
            x, y = int(lm.x * w), int(lm.y * h)
            cv2.circle(canvas, (x, y), 4, (0, 255, 0), -1)

    return canvas


# =============================================================================
# FALL-DETECTION ALGORITHM
# =============================================================================
#
# Detecting a fall from a single camera reduces to three sub-problems:
#
#   (a) Is the body in a horizontal/lying-down orientation right now?
#   (b) Is the head close to the floor in image space?
#   (c) Has the body stopped moving and stayed that way long enough?
#
# Each one alone produces false positives:
#   - (a) alone fires when somebody is doing yoga or push-ups.
#   - (b) alone fires when somebody crouches to pick something up.
#   - (c) alone fires when somebody is standing still.
#
# Requiring all three in conjunction, with (c) sustained for ≥ 10 s, gives
# a robust signal for "person collapsed and is not getting up".
# =============================================================================

def extract_keypoints(landmarks) -> np.ndarray:
    """Convert MediaPipe's landmark proto into a (33, 2) NumPy array."""
    return np.array([[lm.x, lm.y] for lm in landmarks.landmark])


def compute_body_geometry(keypoints: np.ndarray):
    """
    Derive the two posture features used by the algorithm.

    Returns
    -------
    head_y : float
        Normalized vertical position of the nose, where 0 = top of frame
        and 1 = bottom. Used to test condition (b): "head near floor".

    horizontal_ratio : float
        Ratio of horizontal span to vertical span of the body's main
        axis (shoulders → ankles). Standing → small (~0.1–0.3). Lying
        down → large (> 1.0) because the body axis is now nearly
        parallel to the X-axis.
    """
    nose         = keypoints[LM_NOSE]
    shoulder_mid = (keypoints[LM_LEFT_SHOULDER] +
                    keypoints[LM_RIGHT_SHOULDER]) / 2.0
    ankle_mid    = (keypoints[LM_LEFT_ANKLE] +
                    keypoints[LM_RIGHT_ANKLE]) / 2.0

    head_y = float(nose[1])

    vertical_span   = abs(shoulder_mid[1] - ankle_mid[1])
    horizontal_span = abs(shoulder_mid[0] - ankle_mid[0])

    # +1e-6 guards against divide-by-zero when the body is exactly horizontal
    horizontal_ratio = horizontal_span / (vertical_span + 1e-6)

    return head_y, float(horizontal_ratio)


def compute_motion(history: deque) -> float:
    """
    Mean per-frame motion magnitude across all 33 joints.

    For each consecutive pair of frames in the history buffer we compute
    the per-joint Euclidean displacement, average across joints, then
    average those values across the buffer. Output is in normalized
    coordinate units (0–1 across the frame).
    """
    if len(history) < 2:
        return float("inf")  # Not enough samples → treat as "moving"

    deltas = []
    for i in range(1, len(history)):
        per_joint = np.linalg.norm(history[i] - history[i - 1], axis=1)
        deltas.append(per_joint.mean())
    return float(np.mean(deltas))


# =============================================================================
# MAIN LOOP
# =============================================================================

def scan_cameras(max_index: int = 6) -> list:
    """Return a list of (index, label) for every camera OpenCV can open."""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            # On macOS AVFoundation names are buried; use a generic label
            label = f"Camera {i}" + (" (built-in)" if i == 0 else " (external / iPhone)")
            found.append((i, label))
            cap.release()
    return found


def pick_camera() -> int:
    """Scan cameras and let the user choose one interactively."""
    print("[INFO] Scanning for cameras …")
    cameras = scan_cameras()
    if not cameras:
        print("[ERROR] No cameras found.")
        sys.exit(1)
    if len(cameras) == 1:
        idx, label = cameras[0]
        print(f"[INFO] Only one camera found: {label}")
        return idx
    print("[INFO] Available cameras:")
    for i, (idx, label) in enumerate(cameras):
        print(f"  [{i}] {label}")
    while True:
        choice = input(f"Select camera [0–{len(cameras)-1}]: ").strip()
        if choice.isdigit() and 0 <= int(choice) < len(cameras):
            return cameras[int(choice)][0]
        print("    Invalid choice, try again.")


def main():
    init_log_file(LOG_FILE)
    print(f"[INFO] Digital Guardian started. Logs → {LOG_FILE}")
    print("[INFO] Press 'p' to toggle privacy mode, 'q' to quit.")

    # Resolve camera source: CLI arg → config → interactive scan
    source = CAMERA_SOURCE
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        source = int(arg) if arg.isdigit() else arg
    if source is None:
        source = pick_camera()

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera: {source}")
        return

    pose = mp_pose.Pose(
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    keypoint_history  = deque(maxlen=HISTORY_BUFFER_SIZE)
    stasis_start_time = None   # When fallen+still first became true
    alarm_triggered   = False
    privacy_mode      = PRIVACY_MODE_DEFAULT

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # Mirror for selfie-style display

            # MediaPipe wants RGB; OpenCV gives BGR
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = pose.process(rgb)

            # --- Default status banner ---
            status_text     = "MONITORING"
            status_color    = (0, 255, 0)
            head_y          = 0.0
            horizontal_ratio = 0.0
            stasis_seconds   = 0.0

            if results.pose_landmarks:
                keypoints = extract_keypoints(results.pose_landmarks)
                keypoint_history.append(keypoints)

                # ─── ALGORITHM STEP 1: POSTURE ────────────────────────
                # (a) Is the body axis more horizontal than vertical?
                # (b) Is the head in the lower portion of the frame?
                head_y, horizontal_ratio = compute_body_geometry(keypoints)
                is_horizontal  = horizontal_ratio > HORIZONTAL_BODY_RATIO
                head_on_floor  = head_y         > HEAD_FLOOR_THRESHOLD
                fallen_posture = is_horizontal and head_on_floor

                # ─── ALGORITHM STEP 2: STASIS ─────────────────────────
                # Average per-joint motion across the last ~1 s. After
                # a real fall this drops near zero; somebody who lay
                # down on purpose continues to fidget.
                motion   = compute_motion(keypoint_history)
                is_still = motion < STASIS_MOTION_THRESHOLD

                # ─── ALGORITHM STEP 3: TEMPORAL CONFIRMATION ──────────
                # Both posture and stasis must hold *continuously* for
                # ≥ STASIS_DURATION_SEC. Any frame where either fails
                # resets the timer — this is what suppresses false
                # positives from yoga, stretching, momentary stillness.
                if fallen_posture and is_still:
                    if stasis_start_time is None:
                        stasis_start_time = time.time()
                    stasis_seconds = time.time() - stasis_start_time

                    if (stasis_seconds >= STASIS_DURATION_SEC
                            and not alarm_triggered):
                        print("ALARM: FALL DETECTED")
                        log_event(LOG_FILE, "FALL_DETECTED",
                                  head_y, horizontal_ratio, stasis_seconds)
                        alarm_triggered = True

                    if alarm_triggered:
                        status_text  = "ALARM: FALL DETECTED"
                        status_color = (0, 0, 255)
                    else:
                        status_text  = f"POTENTIAL FALL — {stasis_seconds:0.1f}s"
                        status_color = (0, 165, 255)
                else:
                    # Either condition failed → reset the timer.
                    stasis_start_time = None
                    if alarm_triggered and not fallen_posture:
                        # Person is upright again → clear the alarm and log it.
                        alarm_triggered = False
                        log_event(LOG_FILE, "RECOVERED",
                                  head_y, horizontal_ratio, 0.0)

            # ─── RENDER ───────────────────────────────────────────────
            if privacy_mode:
                display = render_skeleton_anonymous(
                    frame.shape,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                )
            else:
                display = frame.copy()
                if results.pose_landmarks:
                    mp_drawing.draw_landmarks(
                        display,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_drawing_styles
                            .get_default_pose_landmarks_style(),
                    )

            # HUD overlay (top bar)
            cv2.rectangle(display, (0, 0), (display.shape[1], 40),
                          (0, 0, 0), -1)
            cv2.putText(display, status_text, (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            mode_label = "PRIVACY MODE" if privacy_mode else "CAMERA MODE"
            cv2.putText(display, mode_label,
                        (display.shape[1] - 230, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (200, 200, 200), 2)

            cv2.imshow("Digital Guardian", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("p"):
                privacy_mode = not privacy_mode
                print(f"[INFO] Privacy mode: "
                      f"{'ON' if privacy_mode else 'OFF'}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose.close()
        print("[INFO] Shutdown complete.")


if __name__ == "__main__":
    main()
