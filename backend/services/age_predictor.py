from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

from backend.services.geometry import softmax, standard_age_range


class AgePredictor:
    SOURCE_RANGES = ["0-2", "4-6", "8-12", "15-20", "25-32", "38-43", "48-53", "60-100"]
    MIDPOINTS = [1, 5, 10, 18, 29, 41, 51, 72]
    MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

    def __init__(self, proto_path: Path, weights_path: Path) -> None:
        self._lock = threading.Lock()
        self._net = None
        self.name = weights_path.name
        if proto_path.exists() and weights_path.exists():
            try:
                self._net = cv2.dnn.readNetFromCaffe(str(proto_path), str(weights_path))
            except cv2.error:
                self._net = None

    @property
    def loaded(self) -> bool:
        return self._net is not None

    def predict(self, image: np.ndarray, box: Tuple[int, int, int, int]) -> Tuple[Dict[str, object], float]:
        if self._net is None:
            return {}, 0.0
        start = time.perf_counter()
        x, y, w, h = box
        frame_h, frame_w = image.shape[:2]
        padding = int(max(w, h) * 0.12)
        x1, y1 = max(0, x - padding), max(0, y - padding)
        x2, y2 = min(frame_w, x + w + padding), min(frame_h, y + h + padding)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return {}, 0.0
        blob = cv2.dnn.blobFromImage(crop, 1.0, (227, 227), self.MEAN_VALUES, swapRB=False, crop=False)
        with self._lock:
            self._net.setInput(blob)
            output = self._net.forward().reshape(-1)
        probabilities = softmax(output[:8])
        index = int(np.argmax(probabilities))
        estimated_age = int(self.MIDPOINTS[index])
        payload = {
            "estimated_age": estimated_age,
            "age_range": standard_age_range(estimated_age),
            "age_confidence": float(probabilities[index]),
            "source_age_range": self.SOURCE_RANGES[index],
        }
        return payload, round((time.perf_counter() - start) * 1000, 2)
