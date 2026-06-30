from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

from backend.services.geometry import softmax


class EmotionPredictor:
    RAW_LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
    APP_LABELS = ["Marah", "Senang", "Netral", "Sedih"]

    def __init__(self, model_path: Path) -> None:
        self._lock = threading.Lock()
        self._net = None
        self.name = model_path.name
        if model_path.exists():
            try:
                self._net = cv2.dnn.readNet(str(model_path))
            except cv2.error:
                self._net = None

    @property
    def loaded(self) -> bool:
        return self._net is not None

    def predict(self, image: np.ndarray, landmarks: Dict[str, Dict[str, float]], fallback_box: Tuple[int, int, int, int]) -> Tuple[Dict[str, object], float]:
        if self._net is None:
            return {}, 0.0
        start = time.perf_counter()
        aligned = self._align_face(image, landmarks, fallback_box)
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = (rgb - 0.5) / 0.5
        blob = np.transpose(normalized, (2, 0, 1))[None, ...].astype(np.float32)
        with self._lock:
            self._net.setInput(blob, "data")
            try:
                output = self._net.forward(["label"])[0]
            except cv2.error:
                output = self._net.forward()
        probabilities = softmax(np.asarray(output).reshape(-1)[:7])
        raw = {label: float(probabilities[index]) for index, label in enumerate(self.RAW_LABELS)}

        # Seven source expressions are transparently aggregated into the four assignment classes.
        application = {
            "Marah": raw["angry"] + raw["disgust"],
            "Senang": raw["happy"] + raw["surprised"],
            "Netral": raw["neutral"],
            "Sedih": raw["sad"] + raw["fearful"],
        }
        total = max(sum(application.values()), 1e-9)
        application = {key: value / total for key, value in application.items()}
        label = max(application, key=application.get)
        payload = {
            "emotion": label,
            "emotion_confidence": float(application[label]),
            "emotion_probabilities": application,
            "raw_emotion_probabilities": raw,
        }
        return payload, round((time.perf_counter() - start) * 1000, 2)

    @staticmethod
    def _align_face(image: np.ndarray, landmarks: Dict[str, Dict[str, float]], fallback_box: Tuple[int, int, int, int]) -> np.ndarray:
        required = ["right_eye", "left_eye", "nose", "right_mouth", "left_mouth"]
        if all(name in landmarks for name in required):
            source = np.float32([[landmarks[name]["x"], landmarks[name]["y"]] for name in required])
            target = np.float32(
                [
                    [38.2946, 51.6963],
                    [73.5318, 51.5014],
                    [56.0252, 71.7366],
                    [41.5493, 92.3655],
                    [70.7299, 92.2041],
                ]
            )
            matrix, _ = cv2.estimateAffinePartial2D(source, target, method=cv2.LMEDS)
            if matrix is not None:
                return cv2.warpAffine(image, matrix, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        x, y, w, h = fallback_box
        height, width = image.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(width, x + w), min(height, y + h)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            crop = np.zeros((112, 112, 3), dtype=np.uint8)
        return cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)
