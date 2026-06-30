from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class Point(BaseModel):
    x: float
    y: float


class LandmarkSet(BaseModel):
    right_eye: Optional[Point] = None
    left_eye: Optional[Point] = None
    nose: Optional[Point] = None
    right_mouth: Optional[Point] = None
    left_mouth: Optional[Point] = None


class FaceResult(BaseModel):
    face_id: int
    tracking_id: int
    x: float
    y: float
    w: float
    h: float
    center_x: float
    center_y: float
    rotation_deg: float = 0.0
    roll_deg: float = 0.0
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    polygon: List[Point] = Field(default_factory=list)
    landmarks: LandmarkSet = Field(default_factory=LandmarkSet)
    face_confidence: float
    emotion: Optional[str] = None
    emotion_confidence: Optional[float] = None
    emotion_probabilities: Dict[str, float] = Field(default_factory=dict)
    raw_emotion_probabilities: Dict[str, float] = Field(default_factory=dict)
    estimated_age: Optional[int] = None
    age_range: Optional[str] = None
    age_confidence: Optional[float] = None


class DetectionResponse(BaseModel):
    status: str
    message: str
    count: int
    frame_number: int
    faces: List[FaceResult]
    image_width: int
    image_height: int
    latency_ms: float
    inference_ms: float
    detector_ms: float
    emotion_ms: float
    age_ms: float
    timestamp: str
    session_id: str
    models: Dict[str, object]
    privacy: str


class Base64FrameRequest(BaseModel):
    image: str = Field(..., description="Base64 image atau data URL dari canvas browser")
    session_id: str = Field(default="browser-session", max_length=100)
    analyze_emotion: bool = True
    analyze_age: bool = True
    tracking: bool = True
