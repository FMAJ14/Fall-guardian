"""
Alert delivery. Runs on its own thread so a slow network never stalls a camera.

Channels:
  * console  – always useful during a demo
  * telegram – free, instant phone notifications with the skeleton snapshot
New channels (SMS, WhatsApp Business, e-mail, a pager system) only need a
new `_send_<name>` method.
"""

from __future__ import annotations

import logging
import queue
import threading

log = logging.getLogger("guardian.alerts")

ICONS = {"FALL": "🚨", "ESCALATION": "⏰", "CAMERA_OFFLINE": "📷", "CAMERA_ONLINE": "✅",
         "RECOVERED": "🟢"}


class AlertManager:
    def __init__(self, cfg: dict, dashboard_url: str = ""):
        self.cfg = cfg
        self.dashboard_url = dashboard_url
        self.q: queue.Queue = queue.Queue()
        tg = cfg.get("telegram") or {}
        self.telegram = (tg.get("enabled") and tg.get("bot_token") and tg.get("chat_id")) and tg
        if tg.get("enabled") and not self.telegram:
            log.warning("Telegram enabled but bot_token/chat_id missing — skipping it")
        self._thread = threading.Thread(target=self._loop, name="alerts", daemon=True)
        self._thread.start()

    # Public API ---------------------------------------------------------
    def notify(self, kind: str, title: str, lines: list[str], image_path: str | None = None):
        self.q.put((kind, title, lines, image_path))

    def fall(self, event_row: dict, image_path: str | None):
        d = event_row["details"]
        lines = [
            f"Camera: {event_row['camera_name']}"
            + (f" — {event_row['location']}" if event_row.get("location") else ""),
            f"Person #{event_row['person_uid']}  |  priority {event_row['priority']}",
            f"Fall movement seen: {'yes' if d.get('drop_detected') else 'no'}"
            f"  |  people nearby: {d.get('bystanders', 0)}",
            f"Event #{event_row['id']} at {event_row['created_at'].replace('T', ' ')}",
        ]
        if self.dashboard_url:
            lines.append(self.dashboard_url)
        self.notify("FALL", "FALL DETECTED", lines, image_path)

    # Delivery -----------------------------------------------------------
    def _loop(self):
        while True:
            kind, title, lines, image = self.q.get()
            text = f"{ICONS.get(kind, '•')} {title}\n" + "\n".join(lines)
            if self.cfg.get("console", True):
                block = "\n" + "=" * 60 + "\n" + text + "\n" + "=" * 60
                try:
                    print(block, flush=True)
                except UnicodeEncodeError:   # e.g. Windows console without UTF-8
                    print(block.encode("ascii", "replace").decode(), flush=True)
            if self.telegram:
                try:
                    self._send_telegram(text, image)
                except Exception as e:   # never let alerting crash the system
                    log.error("Telegram alert failed: %s", e)

    def _send_telegram(self, text: str, image: str | None):
        import requests
        base = f"https://api.telegram.org/bot{self.telegram['bot_token']}"
        chat = self.telegram["chat_id"]
        if image:
            with open(image, "rb") as f:
                r = requests.post(f"{base}/sendPhoto", timeout=15,
                                  data={"chat_id": chat, "caption": text[:1000]},
                                  files={"photo": f})
        else:
            r = requests.post(f"{base}/sendMessage", timeout=15,
                              data={"chat_id": chat, "text": text})
        if not r.ok:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
