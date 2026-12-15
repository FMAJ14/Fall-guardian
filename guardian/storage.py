"""
SQLite event store.

Swappable later: everything outside this module talks to EventStore's
methods, never to SQL, so moving to PostgreSQL means rewriting this file only.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    kind          TEXT NOT NULL,          -- FALL | CAMERA_OFFLINE
    camera_id     TEXT NOT NULL,
    camera_name   TEXT,
    location      TEXT,
    person_uid    INTEGER,
    priority      TEXT,
    details       TEXT,                   -- JSON
    status        TEXT NOT NULL DEFAULT 'open',
                  -- open | acknowledged | resolved | false_alarm
    recovered_at  TEXT,                   -- person got up by themselves
    acknowledged_at TEXT,
    closed_at     TEXT,
    note          TEXT,
    label         TEXT,                   -- fall | not_fall  (training feedback)
    escalated     INTEGER NOT NULL DEFAULT 0,
    media_dir     TEXT                    -- relative to data_dir
);
CREATE INDEX IF NOT EXISTS idx_events_status ON events(status);
CREATE INDEX IF NOT EXISTS idx_events_created ON events(created_at);
"""

OPEN_STATES = ("open", "acknowledged")


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class EventStore:
    def __init__(self, data_dir: str):
        os.makedirs(data_dir, exist_ok=True)
        self.path = os.path.join(data_dir, "guardian.db")
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._db.commit()

    # -- writes ---------------------------------------------------------
    def create(self, kind, camera, person_uid=None, priority=None, details=None,
               status="open") -> int:
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO events (created_at, kind, camera_id, camera_name, location,"
                " person_uid, priority, details, status) VALUES (?,?,?,?,?,?,?,?,?)",
                (now_iso(), kind, camera["id"], camera["name"], camera.get("location", ""),
                 person_uid, priority, json.dumps(details or {}), status))
            self._db.commit()
            return cur.lastrowid

    def update(self, event_id: int, **fields):
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        with self._lock:
            self._db.execute(f"UPDATE events SET {cols} WHERE id=?",
                             (*fields.values(), event_id))
            self._db.commit()

    def handle(self, event_id: int, action: str, note: str = "") -> dict | None:
        """Staff action from the dashboard."""
        ev = self.get(event_id)
        if ev is None:
            return None
        ts = now_iso()
        if action == "acknowledge":
            self.update(event_id, status="acknowledged", acknowledged_at=ts)
        elif action == "resolve":            # real incident, handled
            fields = dict(status="resolved", closed_at=ts)
            if ev["kind"] == "FALL":
                fields["label"] = "fall"
            if not ev["acknowledged_at"]:
                fields["acknowledged_at"] = ts
            self.update(event_id, **fields)
        elif action == "false_alarm":
            self.update(event_id, status="false_alarm", closed_at=ts,
                        label="not_fall" if ev["kind"] == "FALL" else None,
                        acknowledged_at=ev["acknowledged_at"] or ts)
        else:
            raise ValueError(f"unknown action {action}")
        if note:
            self.update(event_id, note=note)
        return self.get(event_id)

    # -- reads ----------------------------------------------------------
    def get(self, event_id: int) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM events WHERE id=?", (event_id,)).fetchone()
        return _row(row)

    def list(self, status=None, kind=None, limit=100) -> list:
        q, args = "SELECT * FROM events WHERE 1=1", []
        if status == "active":
            q += f" AND status IN ({','.join('?' * len(OPEN_STATES))})"
            args += OPEN_STATES
        elif status:
            q += " AND status=?"
            args.append(status)
        if kind:
            q += " AND kind=?"
            args.append(kind)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(int(limit))
        with self._lock:
            rows = self._db.execute(q, args).fetchall()
        return [_row(r) for r in rows]

    def open_camera_offline(self, camera_id: str) -> dict | None:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM events WHERE kind='CAMERA_OFFLINE' AND camera_id=?"
                " AND status IN ('open','acknowledged') ORDER BY id DESC LIMIT 1",
                (camera_id,)).fetchone()
        return _row(row)

    def unacknowledged_falls_older_than(self, seconds: float) -> list:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM events WHERE kind='FALL' AND status='open' AND escalated=0"
                " AND (julianday('now','localtime') - julianday(created_at)) * 86400 > ?",
                (seconds,)).fetchall()
        return [_row(r) for r in rows]

    def stats(self) -> dict:
        with self._lock:
            rows = self._db.execute(
                "SELECT kind, status, COUNT(*) n FROM events GROUP BY kind, status").fetchall()
            today = self._db.execute(
                "SELECT COUNT(*) FROM events WHERE kind='FALL' AND date(created_at)=date('now','localtime')"
            ).fetchone()[0]
        out = {"falls_today": today, "by_status": {}}
        for r in rows:
            out["by_status"].setdefault(r["kind"], {})[r["status"]] = r["n"]
        return out

    def labeled_falls(self) -> list:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM events WHERE kind='FALL' AND label IS NOT NULL ORDER BY id"
            ).fetchall()
        return [_row(r) for r in rows]


def _row(row) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    try:
        d["details"] = json.loads(d.get("details") or "{}")
    except json.JSONDecodeError:
        d["details"] = {}
    return d
