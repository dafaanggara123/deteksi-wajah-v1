from __future__ import annotations

import base64
import binascii
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.config import settings
from backend.schemas import Base64FrameRequest, DetectionResponse
from backend.services.pipeline import FaceAnalysisPipeline

app = FastAPI(
    title="FaceVision Pro — Realtime Face Analysis API",
    description="API lokal untuk deteksi wajah, orientasi kepala, empat kategori emosi, dan estimasi rentang usia.",
    version=settings.version,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:5000",
        "http://localhost:5000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

pipeline = FaceAnalysisPipeline(settings)


def decode_image(data: bytes) -> np.ndarray:
    if not data:
        raise HTTPException(status_code=400, detail="File gambar kosong.")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail=f"Ukuran gambar melebihi {settings.max_upload_bytes // (1024 * 1024)} MB.")
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="File tidak dapat dibaca sebagai gambar JPEG/PNG/WebP.")
    return image


def decode_base64(data_url: str) -> np.ndarray:
    try:
        payload = data_url.split(",", 1)[1] if "," in data_url else data_url
        return decode_image(base64.b64decode(payload, validate=True))
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(status_code=400, detail="Data base64 tidak valid.") from exc


@app.get("/api/health")
def health() -> dict:
    status = pipeline.model_status()
    detector_ready = bool(status["face_detector"]["loaded"])
    full_ready = detector_ready and bool(status["emotion"]["loaded"]) and bool(status["age"]["loaded"])
    service_status = "online" if full_ready else ("degraded" if detector_ready else "offline")
    return {
        "status": service_status,
        "service": settings.app_name,
        "version": settings.version,
        "ready": detector_ready,
        "full_ready": full_ready,
        "models": status,
        "server_time": datetime.now().isoformat(timespec="seconds"),
        "setup_hint": None if status["emotion"]["loaded"] and status["age"]["loaded"] else "Jalankan: python scripts/download_models.py",
    }


@app.get("/api/model-info")
def model_info() -> dict:
    return {
        "architecture": "YuNet 5-landmark detector → aligned emotion model → age model → tracked JSON response",
        "models": pipeline.model_status(),
        "orientation": "Rotasi box menggunakan head roll dari garis kedua mata. Yaw dan pitch adalah estimasi landmark.",
        "privacy": "Tidak ada frame webcam yang disimpan otomatis.",
    }


@app.post("/api/detect", response_model=DetectionResponse)
async def detect_upload(
    file: UploadFile = File(...),
    session_id: str = Form("upload-session"),
    analyze_emotion: bool = Form(True),
    analyze_age: bool = Form(True),
    tracking: bool = Form(False),
) -> dict:
    content_type = (file.content_type or "").lower()
    if content_type and content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Gunakan gambar JPEG, PNG, atau WebP.")
    image = decode_image(await file.read())
    return await run_in_threadpool(pipeline.process, image, session_id[:100], analyze_emotion, analyze_age, tracking)


@app.post("/api/detect-base64", response_model=DetectionResponse)
async def detect_base64(payload: Base64FrameRequest) -> dict:
    image = decode_base64(payload.image)
    return await run_in_threadpool(
        pipeline.process,
        image,
        payload.session_id,
        payload.analyze_emotion,
        payload.analyze_age,
        payload.tracking,
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(settings.frontend_dir / "index.html")


app.mount("/assets", StaticFiles(directory=str(settings.frontend_dir)), name="assets")
