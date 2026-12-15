"""
One worker per camera: capture → model → decision → render → stream / events.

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
from .detector import DetectorConfig, FallMonitor
from .model import FallModel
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
        self.monitor = FallMonitor(DetectorConfig.from_dict(cam["detection"]))
        c = cfg["clips"]
        self.recorder = ClipRecorder(sys["data_dir"], c["pre_sec"], c["post_sec"],
                                     c["fps"], c["enabled"], c["mode"])
        self.open_event: int | None = None
        self._halt = threading.Event()

    def stop(self):
        self._halt.set()

    # ------------------------------------------------------------------
    def run(self):
        cid = self.cam["id"]
        sys = self.cfg["system"]
        try:
            model = FallModel(sys["model"], sys["model_meta"])
        except Exception as e:
            log.exception("[%s] model load failed", cid)
            self.hub.set_status(cid, state="error", error=f"Model load failed: {e}")
            return

        backoff = 1.0
        while not self._halt.is_set():
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                cap.release()
                self.hub.set_status(cid, state="offline",
                                    error=f"Cannot open source {self.source!r}")
                self._halt.wait(backoff)
                backoff = min(backoff * 2, 15.0)
                continue

            backoff = 1.0
            self.monitor.reset()      # old fall state belongs to the old scene
            self.open_event = None
            # Counts as a sign of life, so the first (slow) inference after
            # connecting isn't mistaken for the camera being offline.
            self.hub.set_status(cid, state="online", error="", last_frame=time.time())
            log.info("[%s] connected to %r", cid, self.source)
            try:
                ended = self._stream(cap, model)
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
                self._halt.wait(1.0)

        self.recorder.flush()

    # ------------------------------------------------------------------
    def _stream(self, cap, model) -> bool:
        """Process frames until the stream fails (False) or a file ends (True)."""
        cid = self.cam["id"]
        file_fps = cap.get(cv2.CAP_PROP_FPS) if self.is_file else 0
        file_fps = file_fps if file_fps and file_fps > 1 else 25.0
        start_wall, frame_idx = time.time(), 0
        last_proc, fps_ema, last_fps_t = 0.0, 0.0, time.time()
        fails = 0

        while not self._halt.is_set():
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

            mon = self.monitor
            events = mon.update(model.predict(frame), now)

            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            caption = f"{self.cam['name']}  {ts}"
            hidden = stamp(render(frame, mon, privacy=True), caption)

            # Camera image with the overlay — only drawn when something uses it
            privacy = self.hub.privacy.get(cid, True)
            camera_view = None
            if self.recorder.wants_video or not privacy:
                camera_view = stamp(render(frame, mon, privacy=False), caption)

            self.recorder.push(now, hidden, camera_view)
            for ev in events:
                self._handle_event(ev, now, hidden, camera_view)

            # Live view
            view = hidden if privacy else camera_view
            if w > STREAM_MAX_WIDTH:
                view = cv2.resize(view, (STREAM_MAX_WIDTH, int(h * STREAM_MAX_WIDTH / w)))
            ok, jpg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_q])
            if ok:
                self.hub.set_frame(cid, jpg.tobytes())

            dt = now - last_fps_t
            last_fps_t = now
            if dt > 0:
                fps_ema = 0.8 * fps_ema + 0.2 * (1.0 / dt) if fps_ema else 1.0 / dt
            self.hub.set_status(
                cid, state="online", fps=round(fps_ema, 1),
                probability=round(mon.prob, 3), alarms=int(mon.alarm),
                last_frame=now, resolution=[w, h])
        return False

    # ------------------------------------------------------------------
    def _handle_event(self, ev: dict, now: float, hidden, camera_view=None):
        if ev["type"] == "FALL_DETECTED":
            event_id = self.hub.on_fall(self.cam["id"], ev)
            self.open_event = event_id
            snap = self.recorder.start(event_id, now, hidden, camera_view)
            self.hub.fall_media_ready(event_id, self.recorder.media_dir(event_id), snap)
        elif ev["type"] == "RECOVERED" and self.open_event is not None:
            self.hub.on_recovered(self.open_event)
            self.open_event = None
