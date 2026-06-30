from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from backend.services.geometry import clamp


class FaceDetector:
    """YuNet detector with five landmarks; Haar is a transparent fallback."""

    def __init__(
        self,
        yunet_path: Path,
        haar_path: Path,
        score_threshold: float = 0.72,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
        allow_haar_fallback: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self._score_threshold = score_threshold
        self._nms_threshold = nms_threshold
        self._top_k = top_k
        self._yunet = None
        self._haar = None
        self.name = "unavailable"
        self.has_landmarks = False

        if yunet_path.exists() and hasattr(cv2, "FaceDetectorYN_create"):
            try:
                self._yunet = cv2.FaceDetectorYN_create(
                    str(yunet_path),
                    "",
                    (320, 320),
                    score_threshold,
                    nms_threshold,
                    top_k,
                )
                self.name = yunet_path.name
                self.has_landmarks = True
            except cv2.error:
                self._yunet = None

        if self._yunet is None and allow_haar_fallback and haar_path.exists():
            cascade = cv2.CascadeClassifier(str(haar_path))
            if not cascade.empty():
                self._haar = cascade
                self.name = f"{haar_path.name} (fallback)"

    @property
    def loaded(self) -> bool:
        return self._yunet is not None or self._haar is not None

    @property
    def mode(self) -> str:
        if self._yunet is not None:
            return "yunet-landmarks"
        if self._haar is not None:
            return "haar-fallback"
        return "unavailable"

    def detect(self, image: np.ndarray) -> Tuple[List[Dict[str, object]], float]:
        start = time.perf_counter()
        if self._yunet is not None:
            detections = self._detect_yunet(image)
        elif self._haar is not None:
            detections = self._detect_haar(image)
        else:
            detections = []
        return detections, round((time.perf_counter() - start) * 1000, 2)

    def _detect_yunet(self, image: np.ndarray) -> List[Dict[str, object]]:
        height, width = image.shape[:2]
        with self._lock:
            self._yunet.setInputSize((width, height))
            _, faces = self._yunet.detect(image)

        if faces is None:
            return []

        results: List[Dict[str, object]] = []
        for row in faces:
            x, y, w, h = [float(value) for value in row[:4]]
            x = clamp(x, 0, width - 1)
            y = clamp(y, 0, height - 1)
            w = clamp(w, 1, width - x)
            h = clamp(h, 1, height - y)

            # YuNet order: right eye, left eye, nose, right mouth, left mouth.
            landmark_values = row[4:14].reshape(5, 2).astype(float)
            names = ["right_eye", "left_eye", "nose", "right_mouth", "left_mouth"]
            landmarks = {
                name: {"x": round(float(point[0]), 2), "y": round(float(point[1]), 2)}
                for name, point in zip(names, landmark_values)
            }
            roll, yaw, pitch = self._pose_from_landmarks(landmarks)
            results.append(
                {
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "center_x": x + w / 2,
                    "center_y": y + h / 2,
                    "rotation_deg": roll,
                    "roll_deg": roll,
                    "yaw_deg": yaw,
                    "pitch_deg": pitch,
                    "landmarks": landmarks,
                    "face_confidence": float(clamp(float(row[-1]), 0.0, 1.0)),
                    "raw_face": row.copy(),
                }
            )
        return results

    def _detect_haar(self, image: np.ndarray) -> List[Dict[str, object]]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        with self._lock:
            faces = self._haar.detectMultiScale(
                gray,
                scaleFactor=1.08,
                minNeighbors=6,
                minSize=(48, 48),
            )
        image_area = max(image.shape[0] * image.shape[1], 1)
        return [
            {
                "x": float(x),
                "y": float(y),
                "w": float(w),
                "h": float(h),
                "center_x": float(x + w / 2),
                "center_y": float(y + h / 2),
                "rotation_deg": 0.0,
                "roll_deg": 0.0,
                "yaw_deg": 0.0,
                "pitch_deg": 0.0,
                "landmarks": {},
                "face_confidence": float(clamp((w * h / image_area) * 10, 0.35, 0.92)),
                "raw_face": None,
            }
            for x, y, w, h in faces
        ]

    @staticmethod
    def _pose_from_landmarks(landmarks: Dict[str, Dict[str, float]]) -> Tuple[float, float, float]:
        right_eye = landmarks["right_eye"]
        left_eye = landmarks["left_eye"]
        nose = landmarks["nose"]
        right_mouth = landmarks["right_mouth"]
        left_mouth = landmarks["left_mouth"]

        eye_dx = left_eye["x"] - right_eye["x"]
        eye_dy = left_eye["y"] - right_eye["y"]
        eye_distance = max(math.hypot(eye_dx, eye_dy), 1.0)
        roll = math.degrees(math.atan2(eye_dy, eye_dx))

        eye_mid_x = (left_eye["x"] + right_eye["x"]) / 2
        eye_mid_y = (left_eye["y"] + right_eye["y"]) / 2
        mouth_mid_y = (left_mouth["y"] + right_mouth["y"]) / 2
        yaw = clamp(((nose["x"] - eye_mid_x) / (eye_distance * 0.5)) * 28.0, -35.0, 35.0)
        vertical_span = max(mouth_mid_y - eye_mid_y, 1.0)
        nose_ratio = (nose["y"] - eye_mid_y) / vertical_span
        pitch = clamp((nose_ratio - 0.52) * 55.0, -30.0, 30.0)
        return round(roll, 2), round(yaw, 2), round(pitch, 2)
