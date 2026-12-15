"""Load config.yaml, expand ${ENV_VARS}, fill defaults, validate."""

from __future__ import annotations

import os
import re

import yaml

from .detector import DetectorConfig

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

DEFAULT_SYSTEM = {
    "model": "yolo11n-pose.pt",
    "tracker": "bytetrack.yaml",
    "device": None,
    "imgsz": 640,
    "detection_conf": 0.40,
    "process_fps": 10,
    "data_dir": "data",
    "stream_jpeg_quality": 70,
}
DEFAULT_WEB = {"host": "0.0.0.0", "port": 8000}
DEFAULT_CLIPS = {"enabled": True, "mode": "skeleton", "pre_sec": 10, "post_sec": 10, "fps": 10}
DEFAULT_ALERTS = {
    "console": True,
    "telegram": {"enabled": False, "bot_token": "", "chat_id": ""},
    "escalate_after_sec": 120,
    "camera_offline_alert": True,
    "camera_offline_after_sec": 10,
}
DEFAULT_CAMERA = {
    "name": None,
    "location": "",
    "mirror": False,
    "privacy": True,
    "ignore_zones": [],
    "detection": {},
}


def _expand_env(obj):
    if isinstance(obj, str):
        return _ENV.sub(lambda m: os.environ.get(m.group(1), ""), obj)
    if isinstance(obj, list):
        return [_expand_env(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _expand_env(v) for k, v in obj.items()}
    return obj


def _merge(defaults: dict, given: dict | None) -> dict:
    out = dict(defaults)
    for k, v in (given or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        raw = _expand_env(yaml.safe_load(f) or {})

    cfg = {
        "system": _merge(DEFAULT_SYSTEM, raw.get("system")),
        "web": _merge(DEFAULT_WEB, raw.get("web")),
        "clips": _merge(DEFAULT_CLIPS, raw.get("clips")),
        "alerts": _merge(DEFAULT_ALERTS, raw.get("alerts")),
        "detection": raw.get("detection") or {},
        "cameras": [],
    }
    DetectorConfig.from_dict(cfg["detection"])  # validate early
    if cfg["clips"]["mode"] not in ("skeleton", "video", "both"):
        raise ValueError("clips.mode must be skeleton, video or both")

    cams = raw.get("cameras") or []
    if not cams:
        raise ValueError("config.yaml has no cameras")
    ids = set()
    for i, c in enumerate(cams):
        c = _merge(DEFAULT_CAMERA, c)
        if "source" not in c:
            raise ValueError(f"camera #{i + 1} has no 'source'")
        c.setdefault("id", f"cam{i + 1}")
        c["id"] = str(c["id"])
        if c["id"] in ids:
            raise ValueError(f"duplicate camera id: {c['id']}")
        ids.add(c["id"])
        c["name"] = c["name"] or c["id"]
        # Per-camera thresholds override global ones
        c["detection"] = {**cfg["detection"], **(c.get("detection") or {})}
        DetectorConfig.from_dict(c["detection"])
        for z in c["ignore_zones"]:
            if len(z) < 3:
                raise ValueError(f"{c['id']}: an ignore zone needs >= 3 points")
        cfg["cameras"].append(c)

    cfg["system"]["data_dir"] = os.path.abspath(cfg["system"]["data_dir"])
    return cfg
