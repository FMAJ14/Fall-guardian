"""
Measure how well the detector works on labeled videos.

    python tools/evaluate.py --videos path/to/videos
    python tools/evaluate.py --videos urfall/ --labels labels.csv --set confirm_with_drop_sec=2

Labels
------
Either a CSV with columns   video,label[,fall_time]
    video      file name (relative to --videos)
    label      fall | adl        (adl = "activities of daily living", no fall)
    fall_time  optional, seconds into the video when the person hits the floor
or, without --labels, the label is taken from the file name: names containing
"fall" are falls, everything else is ADL. That matches the UR Fall Detection
dataset (fall-01-cam0.mp4, adl-01-cam0.mp4) out of the box.

Output
------
* per-video results  → eval_results.csv
* summary            → printed + eval_summary.json
  precision, recall, F1, specificity, false alarms per hour of ADL footage,
  and detection latency (alarm time − fall_time).

Notes
-----
* Frames are sampled at the same rate as the live system (system.process_fps)
  and timestamps come from the video, so results match live behaviour.
* Public fall clips are short and often end a few seconds after the fall,
  sooner than the live confirmation time. Either lower the confirmation time
  with --set, or use --pad-end-sec to hold the last frame (this assumes the
  person stays down, which is true for most dataset fall clips — say so in
  your report if you use it).
"""

import argparse
import csv
import json
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from guardian.config import load_config  # noqa: E402
from guardian.detector import DetectorConfig, FallDetector  # noqa: E402
from guardian.pose import PoseEstimator  # noqa: E402

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".webm"}


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def load_labels(videos_dir, labels_path):
    items = []
    if labels_path:
        with open(labels_path, newline="") as f:
            for row in csv.DictReader(f):
                ft = row.get("fall_time")
                items.append({"video": row["video"], "label": row["label"].strip().lower(),
                              "fall_time": float(ft) if ft not in (None, "") else None})
    else:
        for name in sorted(os.listdir(videos_dir)):
            if os.path.splitext(name)[1].lower() in VIDEO_EXT:
                items.append({"video": name,
                              "label": "fall" if "fall" in name.lower() else "adl",
                              "fall_time": None})
    if not items:
        sys.exit("No videos found / no labels.")
    return items


def run_video(path, pose, det_cfg, process_fps, pad_end_sec):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps / process_fps))
    det = FallDetector(det_cfg)
    pose.reset()
    events, idx, last_frame, t = [], 0, None, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            t = idx / fps
            h, w = frame.shape[:2]
            events += det.update(pose(frame), t, w, h)
            last_frame = frame
        idx += 1
    cap.release()
    duration = idx / fps

    if pad_end_sec > 0 and last_frame is not None:
        h, w = last_frame.shape[:2]
        dets = pose(last_frame)
        n = int(pad_end_sec * process_fps)
        for i in range(1, n + 1):
            events += det.update(dets, duration + i / process_fps, w, h)

    falls = [e for e in events if e["type"] == "FALL_DETECTED"]
    return {"duration": duration, "falls": falls}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, help="folder with the videos")
    ap.add_argument("--labels", help="labels CSV (optional)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a detection setting, e.g. --set confirm_with_drop_sec=2")
    ap.add_argument("--pad-end-sec", type=float, default=0.0,
                    help="hold the last frame this many extra seconds")
    ap.add_argument("--out", default="eval_results.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    det_dict = dict(cfg["detection"])
    for kv in args.set:
        k, v = kv.split("=", 1)
        det_dict[k.strip()] = parse_value(v.strip())
    det_cfg = DetectorConfig.from_dict(det_dict)
    sysc = cfg["system"]
    pose = PoseEstimator(sysc["model"], sysc["tracker"], sysc["detection_conf"],
                         sysc["imgsz"], sysc["device"])

    items = load_labels(args.videos, args.labels)
    rows = []
    tp = fp = fn = tn = 0
    adl_seconds, adl_false_alarms, latencies = 0.0, 0, []
    t_start = time.time()

    for i, it in enumerate(items, 1):
        path = os.path.join(args.videos, it["video"])
        res = run_video(path, pose, det_cfg, sysc["process_fps"], args.pad_end_sec)
        if res is None:
            print(f"[{i}/{len(items)}] SKIP (cannot open) {it['video']}")
            continue
        detected = len(res["falls"]) > 0
        first = res["falls"][0]["t"] if detected else None
        latency = None
        if it["label"] == "fall":
            if detected:
                tp += 1
                if it["fall_time"] is not None:
                    latency = first - it["fall_time"]
                    latencies.append(latency)
            else:
                fn += 1
        else:
            adl_seconds += res["duration"]
            adl_false_alarms += len(res["falls"])
            fp += int(detected)
            tn += int(not detected)

        outcome = ("TP" if detected else "FN") if it["label"] == "fall" else ("FP" if detected else "TN")
        rows.append({"video": it["video"], "label": it["label"], "outcome": outcome,
                     "alarms": len(res["falls"]), "first_alarm_sec": None if first is None else round(first, 2),
                     "latency_sec": None if latency is None else round(latency, 2),
                     "drop_detected": res["falls"][0]["drop_detected"] if detected else None,
                     "duration_sec": round(res["duration"], 1)})
        print(f"[{i}/{len(items)}] {outcome}  {it['video']}"
              + (f"  alarm at {first:.1f}s" if detected else ""))

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["video"])
        w.writeheader()
        w.writerows(rows)

    def div(a, b):
        return round(a / b, 3) if b else None

    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    f1 = (round(2 * precision * recall / (precision + recall), 3)
          if precision and recall else None)
    summary = {
        "videos": len(rows), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "specificity": div(tn, tn + fp),
        "false_alarms_per_hour_adl": div(adl_false_alarms * 3600, adl_seconds),
        "mean_latency_sec": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "detection_settings": det_dict, "pad_end_sec": args.pad_end_sec,
        "runtime_sec": round(time.time() - t_start, 1),
    }
    with open("eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================ SUMMARY ================")
    for k in ("videos", "TP", "FP", "FN", "TN", "precision", "recall", "f1",
              "specificity", "false_alarms_per_hour_adl", "mean_latency_sec"):
        print(f"{k:>26}: {summary[k]}")
    print(f"\nPer-video results → {args.out}   Summary → eval_summary.json")


if __name__ == "__main__":
    main()
