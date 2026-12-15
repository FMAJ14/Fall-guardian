"""
One worker per camera: capture → pose → detector → render → stream / events.

Handles reconnects with backoff, looping demo videos, real-time pacing of
video files, mirroring, and rate-limiting inference to `process_fps`.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime

import cv2

from .clips import ClipRecorder
from .detector import DetectorConfig, FallDetector
from .pose import PoseEstimator
from .render import render, stamp

log = logging.getLogger("guardian.camera")

# OpenCV prints several lines on every failed reconnect attempt; we report
# camera state ourselves, so only show its real errors.
try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except AttributeError:
    pass

STREAM_MAX_WIDTH = 960


def _parse_source(src):
    if isinstance(src, int):
        return src
    s = str(src).strip()
    return int(s) if s.isdigit() else s


class CameraWorker(threading.Thread):
    def __init__(self, cam: dict, cfg: dict, hub):
        super().__init__(name=f"cam-{cam['id']}", daemon=True)
        self.cam, self.cfg, self.hub = cam, cfg, hub
        self.source = _parse_source(cam["source"])
        self.is_file = isinstance(self.source, str) and os.path.isfile(self.source)
        self.loop_file = bool(cam.get("loop", True))
        sys = cfg["system"]
        self.interval = 1.0 / max(float(sys["process_fps"]), 0.5)
        self.jpeg_q = int(sys["stream_jpeg_quality"])
        self.detector = FallDetector(DetectorConfig.from_dict(cam["detection"]),
                                     ignore_zones=cam["ignore_zones"])
        c = cfg["clips"]
        self.recorder = ClipRecorder(sys["data_dir"], c["pre_sec"], c["post_sec"],
                                     c["fps"], c["enabled"], c.get("mode", "skeleton"))
        self.open_events: dict[int, int] = {}   # person uid -> event id
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    # ------------------------------------------------------------------
    def run(self):
        cid = self.cam["id"]
        sys = self.cfg["system"]
        try:
            pose = PoseEstimator(sys["model"], sys["tracker"], sys["detection_conf"],
                                 sys["imgsz"], sys["device"])
        except Exception as e:
            log.exception("[%s] model load failed", cid)
            self.hub.set_status(cid, state="error", error=f"Model load failed: {e}")
            return

        backoff = 1.0
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                cap.release()
                self.hub.set_status(cid, state="offline",
                                    error=f"Cannot open source {self.source!r}")
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 15.0)
                continue

            backoff = 1.0
            pose.reset()   # tracker IDs are meaningless across reconnects
            # Counts as a sign of life, so the first (slow) inference after
            # connecting isn't mistaken for the camera being offline.
            self.hub.set_status(cid, state="online", error="", last_frame=time.time())
            log.info("[%s] connected to %r", cid, self.source)
            try:
                ended = self._stream(cap, pose)
            except Exception as e:
                log.exception("[%s] processing error", cid)
                self.hub.set_status(cid, state="error", error=str(e))
                ended = False
            finally:
                cap.release()

            if ended and not self.loop_file:
                self.hub.set_status(cid, state="ended", error="Video finished")
                break
            if not ended:
                self.hub.set_status(cid, state="reconnecting", error="Stream lost")
                self._stop.wait(1.0)

        self.recorder.flush()

    # ------------------------------------------------------------------
    def _stream(self, cap, pose) -> bool:
        """Process frames until the stream fails (False) or a file ends (True)."""
        cid = self.cam["id"]
        file_fps = cap.get(cv2.CAP_PROP_FPS) if self.is_file else 0
        file_fps = file_fps if file_fps and file_fps > 1 else 25.0
        start_wall, frame_idx = time.time(), 0
        last_proc, fps_ema, last_fps_t = 0.0, 0.0, time.time()
        fails = 0

        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                if self.is_file:
                    return True
                fails += 1
                if fails > 30:
                    return False
                time.sleep(0.05)
                continue
            fails = 0

            if self.is_file:   # play files in real time, like a live camera
                frame_idx += 1
                due = start_wall + frame_idx / file_fps
                delay = due - time.time()
                if delay > 0:
                    time.sleep(delay)

            now = time.time()
            if now - last_proc < self.interval:
                continue           # keep reading (drains the buffer) but don't infer
            last_proc = now

            if self.cam.get("mirror"):
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            detections = pose(frame)
            events = self.detector.update(detections, now, w, h)

            zones = self.cam["ignore_zones"]
            skeleton = render(frame, self.detector, privacy=True, zones=zones)
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            stamp(skeleton, f"{self.cam['name']}  {ts}")

            # Camera image with the overlay — only drawn when something uses it
            privacy = self.hub.privacy.get(cid, True)
            camera_view = None
            if self.recorder.wants_video or not privacy:
                camera_view = stamp(render(frame, self.detector, privacy=False, zones=zones),
                                    f"{self.cam['name']}  {ts}")

            self.recorder.push(now, skeleton, self.detector, camera_view)
            for ev in events:
                self._handle_event(ev, now, skeleton, (w, h), camera_view)

            # Live view
            view = skeleton if privacy else camera_view
            if w > STREAM_MAX_WIDTH:
                view = cv2.resize(view, (STREAM_MAX_WIDTH, int(h * STREAM_MAX_WIDTH / w)))
            ok, jpg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_q])
            if ok:
                self.hub.set_frame(cid, jpg.tobytes())

            dt = now - last_fps_t
            last_fps_t = now
            if dt > 0:
                fps_ema = 0.8 * fps_ema + 0.2 * (1.0 / dt) if fps_ema else 1.0 / dt
            vis = self.detector.visible_people()
            self.hub.set_status(
                cid, state="online", fps=round(fps_ema, 1), people=len(vis),
                alarms=sum(p.alarm for p in self.detector.people.values()),
                last_frame=now, resolution=[w, h])
        return False

    # ------------------------------------------------------------------
    def _handle_event(self, ev: dict, now: float, skeleton, frame_size, camera_view=None):
        uid = ev["person_uid"]
        kind = ev["type"]
        if kind == "FALL_DETECTED":
            event_id = self.hub.on_fall(self.cam["id"], ev)
            self.open_events[uid] = event_id
            snap = self.recorder.start(event_id, uid, now, self.detector,
                                       skeleton, frame_size, camera_view)
            self.hub.fall_media_ready(event_id, self.recorder.media_dir(event_id), snap)
            return

        event_id = self.open_events.get(uid)
        if event_id is None:
            return
        if kind == "PRIORITY_RAISED":
            self.hub.on_priority_raised(event_id, ev)
        elif kind == "RECOVERED":
            self.hub.on_recovered(event_id)
            self.open_events.pop(uid, None)
        elif kind == "ALARM_TRACK_LOST":
            self.hub.on_track_lost(event_id)
            self.open_events.pop(uid, None)
