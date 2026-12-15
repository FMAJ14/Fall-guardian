"""
Hub: the shared state between camera workers, the web server and alerting.

  camera workers ──frames/status──▶ Hub ◀──reads── web dashboard
                 ──events────────▶ Hub ──▶ SQLite + AlertManager

A monitor thread also watches for cameras going offline and for alarms that
nobody has acknowledged (escalation).

Prototype note: everything lives in one process (threads). To scale to many
cameras, run each worker as its own process or edge device and replace the
in-memory calls here with a message queue (MQTT / Redis). The worker never
touches the database or alerts directly, so that swap stays contained here.
"""

from __future__ import annotations

import json
import logging
import threading
import time

from .storage import now_iso

log = logging.getLogger("guardian.hub")


class Hub:
    def __init__(self, cfg: dict, store, alerts):
        self.cfg = cfg
        self.store = store
        self.alerts = alerts
        self.cameras = {c["id"]: c for c in cfg["cameras"]}
        self._lock = threading.Lock()
        self._frames: dict[str, tuple[int, bytes]] = {}
        self._frame_cv = threading.Condition()
        self.status: dict[str, dict] = {
            cid: {"state": "starting", "fps": 0.0, "people": 0, "alarms": 0,
                  "last_frame": 0.0, "error": "", "resolution": None}
            for cid in self.cameras}
        self.privacy: dict[str, bool] = {cid: bool(c["privacy"]) for cid, c in self.cameras.items()}
        self._stop = threading.Event()

    # ── frames ────────────────────────────────────────────────────────
    def set_frame(self, cam_id: str, jpeg: bytes):
        with self._frame_cv:
            seq = self._frames.get(cam_id, (0, b""))[0] + 1
            self._frames[cam_id] = (seq, jpeg)
            self._frame_cv.notify_all()

    def wait_frame(self, cam_id: str, last_seq: int, timeout: float = 1.0):
        with self._frame_cv:
            self._frame_cv.wait_for(
                lambda: self._frames.get(cam_id, (0, b""))[0] != last_seq, timeout=timeout)
            return self._frames.get(cam_id, (0, b""))

    # ── status ────────────────────────────────────────────────────────
    def set_status(self, cam_id: str, **kw):
        with self._lock:
            self.status[cam_id].update(kw)

    def camera_list(self) -> list:
        now = time.time()
        out = []
        with self._lock:
            for cid, c in self.cameras.items():
                st = dict(self.status[cid])
                age = now - st["last_frame"] if st["last_frame"] else None
                if st["state"] == "online" and age is not None and age > 5:
                    st["state"] = "stalled"
                out.append({"id": cid, "name": c["name"], "location": c["location"],
                            "privacy": self.privacy[cid], "frame_age": age, **st})
        return out

    # ── detection events from workers ─────────────────────────────────
    def on_fall(self, cam_id: str, ev: dict) -> int:
        cam = self.cameras[cam_id]
        details = {k: ev[k] for k in ("drop_detected", "bystanders", "stasis_seconds",
                                      "torso_angle", "aspect", "head_hip", "box")}
        return self.store.create("FALL", cam, person_uid=ev["person_uid"],
                                 priority=ev["priority"], details=details)

    def fall_media_ready(self, event_id: int, media_dir: str, snapshot_path: str):
        self.store.update(event_id, media_dir=media_dir)
        self.alerts.fall(self.store.get(event_id), snapshot_path)

    def on_priority_raised(self, event_id: int, ev: dict):
        row = self.store.get(event_id)
        if row is None:
            return
        details = row["details"]
        details["bystanders"] = ev["bystanders"]
        self.store.update(event_id, priority=ev["priority"],
                          details=json.dumps(details))
        self.alerts.notify("FALL", f"Priority raised — event #{event_id}",
                           [f"{row['camera_name']}: people are now gathering around "
                            f"person #{row['person_uid']}"])

    def on_recovered(self, event_id: int):
        row = self.store.get(event_id)
        if row is None:
            return
        self.store.update(event_id, recovered_at=now_iso())
        self.alerts.notify("RECOVERED", f"Person got up — event #{event_id}",
                           [f"{row['camera_name']}: person #{row['person_uid']} is upright again.",
                            "The event stays open until staff close it."])

    def on_track_lost(self, event_id: int):
        row = self.store.get(event_id)
        if row is None:
            return
        details = row["details"]
        details["track_lost"] = True
        self.store.update(event_id, details=json.dumps(details))

    # ── monitor: camera health + escalation ───────────────────────────
    def start_monitor(self):
        threading.Thread(target=self._monitor, name="monitor", daemon=True).start()

    def stop(self):
        self._stop.set()

    def _monitor(self):
        acfg = self.cfg["alerts"]
        offline_after = float(acfg["camera_offline_after_sec"])
        boot = time.time()
        while not self._stop.wait(2.0):
            now = time.time()
            # Camera health
            if acfg["camera_offline_alert"]:
                for cid, cam in self.cameras.items():
                    st = self.status[cid]
                    if st["state"] in ("starting", "ended"):
                        continue      # model still loading / demo video finished
                    ref = st["last_frame"] or boot
                    down = now - ref > offline_after
                    open_ev = self.store.open_camera_offline(cid)
                    if down and open_ev is None:
                        self.store.create("CAMERA_OFFLINE", cam,
                                          details={"error": st.get("error", "")})
                        self.alerts.notify("CAMERA_OFFLINE", "Camera offline",
                                           [f"{cam['name']} ({cam['location']})",
                                            st.get("error") or "No frames received"])
                    elif not down and open_ev is not None:
                        self.store.update(open_ev["id"], status="resolved",
                                          closed_at=now_iso(), note="Camera back online")
                        self.alerts.notify("CAMERA_ONLINE", "Camera back online",
                                           [f"{cam['name']} ({cam['location']})"])
            # Escalation of unacknowledged falls
            esc = float(acfg.get("escalate_after_sec") or 0)
            if esc > 0:
                for row in self.store.unacknowledged_falls_older_than(esc):
                    self.store.update(row["id"], escalated=1)
                    self.alerts.notify("ESCALATION", f"UNACKNOWLEDGED FALL — event #{row['id']}",
                                       [f"{row['camera_name']} — {row['location']}",
                                        f"Open for over {int(esc)} s with no response."])
