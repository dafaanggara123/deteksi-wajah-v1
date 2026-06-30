from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def encode_image(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def test_health_reports_models():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert data["models"]["face_detector"]["loaded"] is True


def test_model_info():
    response = client.get("/api/model-info")
    assert response.status_code == 200
    assert "architecture" in response.json()


def test_invalid_upload_rejected():
    response = client.post("/api/detect", files={"file": ("x.txt", b"not image", "text/plain")})
    assert response.status_code == 415


def test_blank_image_returns_valid_schema():
    image = np.full((240, 320, 3), 255, dtype=np.uint8)
    response = client.post(
        "/api/detect",
        files={"file": ("blank.jpg", encode_image(image), "image/jpeg")},
        data={"session_id": "pytest", "analyze_emotion": "false", "analyze_age": "false", "tracking": "false"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["image_width"] == 320
    assert data["image_height"] == 240
    assert isinstance(data["faces"], list)
    assert "latency_ms" in data
