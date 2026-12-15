"""
Event recording.

Every camera keeps a short rolling buffer of frames. When an alarm fires, the
buffer is saved together with the following `post_sec` seconds.

clips.mode (config.yaml):
    privacy - pixelated footage only
    video   - real camera footage with the overlay
    both    - store both; the dashboard player can switch between them

Layout per event:  data/events/<event_id>/
    snapshot.jpg             pixelated image at the moment of the alarm
    snapshot_video.jpg       camera image at the moment (video/both)
    frames/000001.jpg        pixelated clip          (privacy/both)
    frames_video/000001.jpg  camera clip             (video/both)
    done                     written when the clip is complete
"""

from __future__ import annotations

import os
from collections import deque

import cv2

MODES = ("privacy", "video", "both")
VIDEO_MAX_WIDTH = 960      # keeps camera clips at a reasonable size on disk


def _jpg(img, quality):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None


class ClipRecorder:
    def __init__(self, data_dir: str, pre_sec=10, post_sec=10, fps=10, enabled=True,
                 mode="privacy"):
        if mode not in MODES:
            raise ValueError(f"clips.mode must be one of {MODES}, got {mode!r}")
        self.data_dir = data_dir
        self.pre_sec, self.post_sec = pre_sec, post_sec
        self.interval = 1.0 / max(fps, 1)
        self.enabled = enabled
        self.mode = mode
        self.buffer: deque = deque()          # (t, hidden_jpg | None, video_jpg | None)
        self._last_t = -1e9
        self.active: list[dict] = []          # recordings in progress

    @property
    def wants_video(self) -> bool:
        return self.mode in ("video", "both")

    @property
    def wants_hidden(self) -> bool:
        return self.mode in ("privacy", "both")

    def media_dir(self, event_id: int) -> str:
        return os.path.join("events", str(event_id))

    def _encode_video(self, frame):
        h, w = frame.shape[:2]
        if w > VIDEO_MAX_WIDTH:
            frame = cv2.resize(frame, (VIDEO_MAX_WIDTH, int(h * VIDEO_MAX_WIDTH / w)))
        return _jpg(frame, 80)

    def push(self, t: float, hidden_frame, video_frame=None):
        """Call once per processed frame. video_frame is the camera image with
        the overlay drawn (only needed when mode is video/both)."""
        if not self.enabled:
            return
        if t - self._last_t >= self.interval:
            self._last_t = t
            hid = _jpg(hidden_frame, 75) if self.wants_hidden else None
            vid = (self._encode_video(video_frame)
                   if self.wants_video and video_frame is not None else None)
            entry = (t, hid, vid)
            self.buffer.append(entry)
            while self.buffer and t - self.buffer[0][0] > self.pre_sec:
                self.buffer.popleft()
            for rec in self.active:
                rec["frames"].append(entry)

        done = [r for r in self.active if t - r["t0"] >= self.post_sec]
        for rec in done:
            self._finish(rec)
            self.active.remove(rec)

    def start(self, event_id: int, t: float, snapshot, video_snapshot=None) -> str:
        """Begin recording an event. Writes the snapshot(s) immediately (for
        alerts) and returns the path of the snapshot to send in alerts."""
        out = os.path.join(self.data_dir, self.media_dir(event_id))
        os.makedirs(out, exist_ok=True)
        snap_path = os.path.join(out, "snapshot.jpg")
        cv2.imwrite(snap_path, snapshot)
        alert_snap = snap_path
        if self.wants_video and video_snapshot is not None:
            vpath = os.path.join(out, "snapshot_video.jpg")
            cv2.imwrite(vpath, video_snapshot)
            if self.mode == "video":
                alert_snap = vpath

        if self.enabled:
            self.active.append({"t0": t, "dir": out, "frames": list(self.buffer)})
        return alert_snap

    def flush(self):
        """Write whatever is in progress (on shutdown / camera loss)."""
        for rec in self.active:
            self._finish(rec)
        self.active.clear()

    def _finish(self, rec):
        for idx, sub in ((1, "frames"), (2, "frames_video")):
            frames = [f[idx] for f in rec["frames"] if f[idx] is not None]
            if not frames:
                continue
            fdir = os.path.join(rec["dir"], sub)
            os.makedirs(fdir, exist_ok=True)
            for i, jpg in enumerate(frames, 1):
                with open(os.path.join(fdir, f"{i:06d}.jpg"), "wb") as f:
                    f.write(jpg)
        open(os.path.join(rec["dir"], "done"), "w").close()
