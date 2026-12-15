"""
Turn staff feedback into a training dataset.

Every fall alarm saves the person's keypoint sequence (data/events/<id>/keypoints.npz).
When staff close an alarm as "Real fall" or "False alarm" on the dashboard,
that becomes a label. This script gathers all labeled sequences into one file
for training a learned fall classifier (e.g. an LSTM / 1D-CNN / ST-GCN on
keypoint sequences) — the planned replacement for the hand-tuned thresholds.

    python tools/export_training_data.py               # → training_data.npz
    python tools/export_training_data.py --config config.yaml --out my.npz

Output arrays (one row per labeled event):
    X       (N, T, 17, 3)  x, y normalized by the person's box size + confidence,
                           resampled to T frames covering [-window, +window] s
    y       (N,)           1 = real fall, 0 = false alarm
    ids     (N,)           event ids (to trace back to the dashboard)
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from guardian.config import load_config  # noqa: E402
from guardian.storage import EventStore  # noqa: E402


def normalize_sequence(d, window, T):
    t, k, c, b = d["t"], d["kpts"], d["conf"], d["box"]
    # Body-relative coordinates: centre on the box, scale by its longest side,
    # so the classifier sees posture, not where/how big the person was on screen.
    cx = (b[:, 0] + b[:, 2]) / 2
    cy = (b[:, 1] + b[:, 3]) / 2
    size = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]).clip(min=1)
    xy = (k - np.stack([cx, cy], -1)[:, None, :]) / size[:, None, None]
    feat = np.concatenate([xy, c[..., None]], -1)          # (n, 17, 3)

    grid = np.linspace(-window, window, T)
    out = np.zeros((T, 17, 3), dtype=np.float32)
    for j in range(17):
        for ch in range(3):
            out[:, j, ch] = np.interp(grid, t, feat[:, j, ch])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="training_data.npz")
    ap.add_argument("--window", type=float, default=8.0, help="seconds either side of the alarm")
    ap.add_argument("--frames", type=int, default=64, help="frames per sequence after resampling")
    args = ap.parse_args()

    cfg = load_config(args.config)
    data_dir = cfg["system"]["data_dir"]
    store = EventStore(data_dir)

    X, y, ids, skipped = [], [], [], 0
    for ev in store.labeled_falls():
        path = os.path.join(data_dir, ev["media_dir"] or "", "keypoints.npz")
        if not ev["media_dir"] or not os.path.exists(path):
            skipped += 1
            continue
        d = np.load(path)
        if len(d["t"]) < 5:
            skipped += 1
            continue
        X.append(normalize_sequence(d, args.window, args.frames))
        y.append(1 if ev["label"] == "fall" else 0)
        ids.append(ev["id"])

    if not X:
        sys.exit("No labeled events with keypoints yet. Close some alarms on the dashboard "
                 "as 'Real fall' or 'False alarm' first.")
    np.savez_compressed(args.out, X=np.stack(X), y=np.array(y), ids=np.array(ids))
    print(f"Saved {len(X)} sequences → {args.out}  "
          f"(real falls: {sum(y)}, false alarms: {len(y) - sum(y)}, skipped: {skipped})")


if __name__ == "__main__":
    main()
