"""
Digital Guardian v3 — start the whole system.

    python run.py                      # uses config.yaml
    python run.py --config demo.yaml

Then open http://localhost:8001 in a browser.
"""

import argparse
import logging
import os
import signal
import socket
import sys

from guardian import __version__
from guardian.alerts import AlertManager
from guardian.camera_worker import CameraWorker
from guardian.config import load_config
from guardian.hub import Hub
from guardian.server import create_app
from guardian.storage import EventStore


def lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


def main():
    ap = argparse.ArgumentParser(description="Digital Guardian v3")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml"))
    ap.add_argument("--port", type=int, help="override web port")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    log = logging.getLogger("guardian")

    cfg = load_config(args.config)
    if args.port:
        cfg["web"]["port"] = args.port
    port = cfg["web"]["port"]
    url = f"http://{lan_ip()}:{port}"

    log.info("Digital Guardian v%s — %d camera(s)", __version__, len(cfg["cameras"]))
    os.makedirs(cfg["system"]["data_dir"], exist_ok=True)

    store = EventStore(cfg["system"]["data_dir"])
    alerts = AlertManager(cfg["alerts"], dashboard_url=url)
    hub = Hub(cfg, store, alerts)

    log.info("Checking model %s …", cfg["system"]["model"])
    from guardian.model import FallModel
    FallModel(cfg["system"]["model"], cfg["system"]["model_meta"])   # fail early

    workers = [CameraWorker(cam, cfg, hub) for cam in cfg["cameras"]]
    for w in workers:
        w.start()
    hub.start_monitor()

    def shutdown(*_):
        log.info("Shutting down …")
        hub.stop()
        for w in workers:
            w.stop()
        for w in workers:
            w.join(timeout=5)
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    log.info("Dashboard: http://localhost:%d   (on your network: %s)", port, url)
    app = create_app(hub, cfg)
    app.run(host=cfg["web"]["host"], port=port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
