"""
Our self-trained FallCNN (ONNX), run with OpenCV.


"""

from __future__ import annotations

import json
import os

import cv2
import numpy as np


class FallModel:
    """Wraps the self-trained FallCNN (ONNX) and returns P(fall) for a frame."""

    def __init__(self, model_path: str, meta_path: str):
        for p in (model_path, meta_path):
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing model file: {p}")
        with open(meta_path) as f:
            meta = json.load(f)
        self.size = int(meta["img_size"])
        self.mean = np.array(meta["mean"], dtype=np.float32)
        self.std = np.array(meta["std"], dtype=np.float32)
        self.fall_index = meta.get("classes", ["not_fall", "fall"]).index("fall")
        self.net = cv2.dnn.readNetFromONNX(model_path)

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Same steps as eval_tf in the notebook: resize, RGB, /255, normalise, CHW."""
        img = cv2.resize(frame, (self.size, self.size), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        return img.transpose(2, 0, 1)[None]          # (1, 3, H, W)

    def predict(self, frame: np.ndarray) -> float:
        self.net.setInput(self.preprocess(frame))
        logits = self.net.forward()[0].astype(np.float64)
        e = np.exp(logits - logits.max())
        return float(e[self.fall_index] / e.sum())
