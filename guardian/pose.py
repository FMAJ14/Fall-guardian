"""YOLO-Pose + tracker wrapper. Turns a frame into a list of detections."""

from __future__ import annotations

import numpy as np


class PoseEstimator:
    def __init__(self, model_path: str, tracker: str = "bytetrack.yaml",
                 conf: float = 0.4, imgsz: int = 640, device=None):
        from ultralytics import YOLO  # imported lazily: heavy

        self.model = YOLO(model_path)
        self.kwargs = dict(persist=True, tracker=tracker, conf=conf,
                           imgsz=imgsz, verbose=False)
        if device not in (None, "", "auto"):
            self.kwargs["device"] = device

    def __call__(self, frame) -> list:
        r = self.model.track(frame, **self.kwargs)[0]
        out = []
        if r.boxes is None or r.boxes.id is None or r.keypoints is None:
            return out
        ids = r.boxes.id.int().cpu().tolist()
        boxes = r.boxes.xyxy.cpu().numpy()
        kxy = r.keypoints.xy.cpu().numpy()
        kconf = (r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None
                 else np.ones(kxy.shape[:2], dtype=np.float32))
        for tid, box, k, c in zip(ids, boxes, kxy, kconf):
            out.append({"track_id": tid, "box": box, "kpts": k, "conf": c})
        return out

    def reset(self):
        """Clear tracker state (after a reconnect or source change)."""
        predictor = getattr(self.model, "predictor", None)
        trackers = getattr(predictor, "trackers", None) if predictor else None
        try:
            for t in trackers or []:
                t.reset()
        except Exception:
            self.model.predictor = None   # rebuilt with fresh trackers on next call


def prefetch_model(model_path: str) -> None:
    """Download weights once before camera threads start (avoids a download race)."""
    from ultralytics import YOLO
    YOLO(model_path)
