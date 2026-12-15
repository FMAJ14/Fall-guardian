"""Flask web server: dashboard page, live MJPEG streams, JSON API."""

from __future__ import annotations

import os

from flask import Flask, Response, abort, jsonify, request, send_from_directory

from . import __version__

WEB_DIR = os.path.join(os.path.dirname(__file__), "web")


def create_app(hub, cfg) -> Flask:
    app = Flask(__name__, static_folder=None)
    data_dir = cfg["system"]["data_dir"]
    store = hub.store

    # ── pages ─────────────────────────────────────────────────────────
    @app.get("/")
    def dashboard():
        return send_from_directory(WEB_DIR, "dashboard.html")

    @app.get("/static/<path:name>")
    def static_files(name):
        return send_from_directory(WEB_DIR, name)

    # ── live video ────────────────────────────────────────────────────
    @app.get("/stream/<cam_id>")
    def stream(cam_id):
        if cam_id not in hub.cameras:
            abort(404)

        def gen():
            seq = -1
            while True:
                seq_new, jpg = hub.wait_frame(cam_id, seq, timeout=2.0)
                if not jpg or seq_new == seq:
                    continue
                seq = seq_new
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n"
                       b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n"
                       + jpg + b"\r\n")

        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-store"})

    @app.get("/frame/<cam_id>.jpg")
    def single_frame(cam_id):
        if cam_id not in hub.cameras:
            abort(404)
        _, jpg = hub.wait_frame(cam_id, -2, timeout=0)
        if not jpg:
            abort(404)
        return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    # ── API ───────────────────────────────────────────────────────────
    @app.get("/api/info")
    def info():
        return jsonify({"version": __version__,
                        "clips": cfg["clips"],
                        "escalate_after_sec": cfg["alerts"]["escalate_after_sec"]})

    @app.get("/api/cameras")
    def cameras():
        return jsonify(hub.camera_list())

    @app.post("/api/cameras/<cam_id>/privacy")
    def set_privacy(cam_id):
        if cam_id not in hub.cameras:
            abort(404)
        body = request.get_json(silent=True) or {}
        hub.privacy[cam_id] = bool(body.get("privacy", not hub.privacy[cam_id]))
        return jsonify({"id": cam_id, "privacy": hub.privacy[cam_id]})

    @app.get("/api/events")
    def events():
        status = request.args.get("status") or None
        kind = request.args.get("kind") or None
        limit = min(int(request.args.get("limit", 100)), 1000)
        return jsonify(store.list(status=status, kind=kind, limit=limit))

    @app.get("/api/events/<int:event_id>")
    def event(event_id):
        ev = store.get(event_id)
        if ev is None:
            abort(404)
        return jsonify(ev)

    @app.post("/api/events/<int:event_id>/<action>")
    def event_action(event_id, action):
        if action not in ("acknowledge", "resolve", "false_alarm"):
            abort(400)
        note = ((request.get_json(silent=True) or {}).get("note") or "")[:500]
        ev = store.handle(event_id, action, note)
        if ev is None:
            abort(404)
        return jsonify(ev)

    @app.get("/api/events/<int:event_id>/clip")
    def clip(event_id):
        ev = store.get(event_id)
        if ev is None or not ev.get("media_dir"):
            abort(404)
        root = os.path.join(data_dir, ev["media_dir"])
        base = f"/media/{ev['media_dir']}"

        def listing(sub):
            d = os.path.join(root, sub)
            return [f"{base}/{sub}/{f}" for f in sorted(os.listdir(d))] if os.path.isdir(d) else []

        def maybe(name):
            return f"{base}/{name}" if os.path.exists(os.path.join(root, name)) else None

        return jsonify({
            "fps": cfg["clips"]["fps"],
            "pre_sec": cfg["clips"]["pre_sec"],
            "snapshot": maybe("snapshot.jpg"),
            "snapshot_video": maybe("snapshot_video.jpg"),
            "frames": listing("frames"),
            "video_frames": listing("frames_video"),
            "complete": os.path.exists(os.path.join(data_dir, ev["media_dir"], "keypoints.npz")),
        })

    @app.get("/media/<path:path>")
    def media(path):
        full = os.path.abspath(os.path.join(data_dir, path))
        if not full.startswith(os.path.join(data_dir, "events") + os.sep):
            abort(404)
        return send_from_directory(data_dir, path, max_age=3600)

    @app.get("/api/stats")
    def stats():
        return jsonify(store.stats())

    return app
