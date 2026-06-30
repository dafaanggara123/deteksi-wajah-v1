from __future__ import annotations

import time
from datetime import datetime
from typing import Dict, List

import cv2
import numpy as np

from backend.config import Settings
from backend.services.age_predictor import AgePredictor
from backend.services.emotion_predictor import EmotionPredictor
from backend.services.face_detector import FaceDetector
from backend.services.geometry import clamp, rotated_box_polygon
from backend.services.tracking import SessionTracker


class FaceAnalysisPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.detector = FaceDetector(
            settings.yunet_path,
            settings.haar_path,
            settings.detection_score_threshold,
            settings.nms_threshold,
            settings.top_k,
            settings.allow_haar_fallback,
        )
        self.emotion = EmotionPredictor(settings.emotion_path)
        self.age = AgePredictor(settings.age_proto_path, settings.age_weights_path)
        self.tracker = SessionTracker(
            settings.box_smoothing_alpha,
            settings.emotion_smoothing_alpha,
            settings.track_ttl_seconds,
            settings.session_ttl_seconds,
        )

    def process(
        self,
        image: np.ndarray,
        session_id: str,
        analyze_emotion: bool = True,
        analyze_age: bool = True,
        tracking: bool = True,
    ) -> Dict[str, object]:
        total_start = time.perf_counter()
        image = self._limit_image_size(image)
        height, width = image.shape[:2]
        frame_number = self.tracker.next_frame(session_id) if tracking else 1
        detections, detector_ms = self.detector.detect(image)

        if tracking:
            tracks = self.tracker.assign(session_id, detections, width, height)
        else:
            tracks = []
            for index, detection in enumerate(detections, start=1):
                from backend.services.tracking import Track
                track = Track(
                    track_id=index,
                    center_x=float(detection["center_x"]),
                    center_y=float(detection["center_y"]),
                    w=float(detection["w"]),
                    h=float(detection["h"]),
                    rotation_deg=float(detection.get("rotation_deg", 0.0)),
                    last_seen=time.monotonic(),
                )
                detection["track"] = track
                tracks.append(track)

        emotion_ms = 0.0
        age_ms = 0.0
        output_faces: List[Dict[str, object]] = []

        for index, (detection, track) in enumerate(zip(detections, tracks), start=1):
            x = int(clamp(float(detection["x"]), 0, width - 1))
            y = int(clamp(float(detection["y"]), 0, height - 1))
            w = int(clamp(float(detection["w"]), 1, width - x))
            h = int(clamp(float(detection["h"]), 1, height - y))

            if analyze_emotion and self.emotion.loaded and (
                track.last_emotion_frame == 0 or frame_number - track.last_emotion_frame >= self.settings.emotion_every_n_frames
            ):
                payload, elapsed = self.emotion.predict(image, detection.get("landmarks", {}), (x, y, w, h))
                emotion_ms += elapsed
                self.tracker.blend_emotion(track, payload, frame_number)

            if analyze_age and self.age.loaded and (
                track.last_age_frame == 0 or frame_number - track.last_age_frame >= self.settings.age_every_n_frames
            ):
                payload, elapsed = self.age.predict(image, (x, y, w, h))
                age_ms += elapsed
                self.tracker.set_age(track, payload, frame_number)

            smoothed_x = clamp(track.center_x - track.w / 2, 0, width - 1)
            smoothed_y = clamp(track.center_y - track.h / 2, 0, height - 1)
            smoothed_w = clamp(track.w, 1, width - smoothed_x)
            smoothed_h = clamp(track.h, 1, height - smoothed_y)
            polygon = rotated_box_polygon(track.center_x, track.center_y, smoothed_w, smoothed_h, track.rotation_deg)

            output_faces.append(
                {
                    "face_id": index,
                    "tracking_id": track.track_id,
                    "x": round(smoothed_x, 2),
                    "y": round(smoothed_y, 2),
                    "w": round(smoothed_w, 2),
                    "h": round(smoothed_h, 2),
                    "center_x": round(track.center_x, 2),
                    "center_y": round(track.center_y, 2),
                    "rotation_deg": round(track.rotation_deg, 2),
                    "roll_deg": round(track.rotation_deg, 2),
                    "yaw_deg": float(detection.get("yaw_deg", 0.0)),
                    "pitch_deg": float(detection.get("pitch_deg", 0.0)),
                    "polygon": polygon,
                    "landmarks": detection.get("landmarks", {}),
                    "face_confidence": round(float(detection.get("face_confidence", 0.0)), 4),
                    "emotion": track.emotion,
                    "emotion_confidence": round(track.emotion_confidence, 4) if track.emotion_confidence is not None else None,
                    "emotion_probabilities": {key: round(value, 4) for key, value in track.emotion_probabilities.items()},
                    "raw_emotion_probabilities": {key: round(value, 4) for key, value in track.raw_emotion_probabilities.items()},
                    "estimated_age": track.estimated_age,
                    "age_range": track.age_range,
                    "age_confidence": round(track.age_confidence, 4) if track.age_confidence is not None else None,
                }
            )

        inference_ms = round(detector_ms + emotion_ms + age_ms, 2)
        latency_ms = round((time.perf_counter() - total_start) * 1000, 2)
        return {
            "status": "success",
            "message": "Deteksi berhasil" if output_faces else "Tidak ada wajah yang terdeteksi",
            "count": len(output_faces),
            "frame_number": frame_number,
            "faces": output_faces,
            "image_width": width,
            "image_height": height,
            "latency_ms": latency_ms,
            "inference_ms": inference_ms,
            "detector_ms": detector_ms,
            "emotion_ms": round(emotion_ms, 2),
            "age_ms": round(age_ms, 2),
            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
            "session_id": session_id,
            "models": self.model_status(),
            "privacy": "Frame diproses di memori dan tidak disimpan oleh server.",
        }

    def model_status(self) -> Dict[str, object]:
        return {
            "face_detector": {
                "loaded": self.detector.loaded,
                "name": self.detector.name,
                "mode": self.detector.mode,
                "landmarks": self.detector.has_landmarks,
            },
            "emotion": {
                "loaded": self.emotion.loaded,
                "name": self.emotion.name,
                "classes": EmotionPredictor.APP_LABELS,
                "aggregation": "angry+disgust→Marah; happy+surprised→Senang; neutral→Netral; sad+fearful→Sedih",
            },
            "age": {
                "loaded": self.age.loaded,
                "name": self.age.name,
                "output": "estimasi rentang usia",
            },
        }

    def _limit_image_size(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        longest = max(height, width)
        if longest <= self.settings.max_image_side:
            return image
        scale = self.settings.max_image_side / longest
        return cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
