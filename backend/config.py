from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    app_name: str = "FaceVision Pro API"
    version: str = "3.0.0"
    frontend_dir: Path = BASE_DIR / "frontend"
    models_dir: Path = BASE_DIR / "models"
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_BYTES", 8 * 1024 * 1024))
    max_image_side: int = int(os.getenv("MAX_IMAGE_SIDE", 1920))
    detection_score_threshold: float = float(os.getenv("FACE_SCORE_THRESHOLD", "0.72"))
    nms_threshold: float = float(os.getenv("FACE_NMS_THRESHOLD", "0.3"))
    top_k: int = int(os.getenv("FACE_TOP_K", "5000"))
    emotion_every_n_frames: int = max(1, int(os.getenv("EMOTION_EVERY_N_FRAMES", "1")))
    age_every_n_frames: int = max(1, int(os.getenv("AGE_EVERY_N_FRAMES", "8")))
    box_smoothing_alpha: float = float(os.getenv("BOX_SMOOTHING_ALPHA", "0.42"))
    emotion_smoothing_alpha: float = float(os.getenv("EMOTION_SMOOTHING_ALPHA", "0.38"))
    track_ttl_seconds: float = float(os.getenv("TRACK_TTL_SECONDS", "2.0"))
    session_ttl_seconds: float = float(os.getenv("SESSION_TTL_SECONDS", "180"))
    allow_haar_fallback: bool = _env_bool("ALLOW_HAAR_FALLBACK", True)

    @property
    def yunet_path(self) -> Path:
        return self.models_dir / "face_detection_yunet_2023mar.onnx"

    @property
    def haar_path(self) -> Path:
        return self.models_dir / "haarcascade_frontalface_default.xml"

    @property
    def emotion_path(self) -> Path:
        return self.models_dir / "facial_expression_recognition_mobilefacenet_2022july.onnx"

    @property
    def age_proto_path(self) -> Path:
        return self.models_dir / "age_deploy.prototxt"

    @property
    def age_weights_path(self) -> Path:
        return self.models_dir / "age_net.caffemodel"


settings = Settings()
