from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, MutableMapping, Optional


@dataclass
class Track:
    track_id: int
    center_x: float
    center_y: float
    w: float
    h: float
    rotation_deg: float
    last_seen: float
    emotion_probabilities: Dict[str, float] = field(default_factory=dict)
    raw_emotion_probabilities: Dict[str, float] = field(default_factory=dict)
    emotion: Optional[str] = None
    emotion_confidence: Optional[float] = None
    estimated_age: Optional[int] = None
    age_range: Optional[str] = None
    age_confidence: Optional[float] = None
    last_age_frame: int = 0
    last_emotion_frame: int = 0


@dataclass
class SessionState:
    next_track_id: int = 1
    frame_number: int = 0
    last_access: float = field(default_factory=time.monotonic)
    tracks: MutableMapping[int, Track] = field(default_factory=dict)


class SessionTracker:
    def __init__(self, box_alpha: float, emotion_alpha: float, track_ttl: float, session_ttl: float) -> None:
        self._box_alpha = box_alpha
        self._emotion_alpha = emotion_alpha
        self._track_ttl = track_ttl
        self._session_ttl = session_ttl
        self._sessions: Dict[str, SessionState] = {}
        self._lock = threading.RLock()

    def next_frame(self, session_id: str) -> int:
        with self._lock:
            state = self._get_state(session_id)
            state.frame_number += 1
            return state.frame_number

    def assign(self, session_id: str, detections: List[Dict[str, object]], image_width: int, image_height: int) -> List[Track]:
        now = time.monotonic()
        with self._lock:
            state = self._get_state(session_id)
            self._expire_tracks(state, now)
            unmatched = set(state.tracks.keys())
            assigned: List[Track] = []
            diagonal = max(math.hypot(image_width, image_height), 1.0)

            for detection in detections:
                best_id = None
                best_distance = float("inf")
                for track_id in unmatched:
                    track = state.tracks[track_id]
                    distance = math.hypot(
                        float(detection["center_x"]) - track.center_x,
                        float(detection["center_y"]) - track.center_y,
                    ) / diagonal
                    size_ratio = max(float(detection["w"]) / max(track.w, 1), track.w / max(float(detection["w"]), 1))
                    if distance < best_distance and distance < 0.18 and size_ratio < 2.2:
                        best_distance = distance
                        best_id = track_id

                if best_id is None:
                    track = Track(
                        track_id=state.next_track_id,
                        center_x=float(detection["center_x"]),
                        center_y=float(detection["center_y"]),
                        w=float(detection["w"]),
                        h=float(detection["h"]),
                        rotation_deg=float(detection.get("rotation_deg", 0.0)),
                        last_seen=now,
                    )
                    state.tracks[track.track_id] = track
                    state.next_track_id += 1
                else:
                    track = state.tracks[best_id]
                    unmatched.remove(best_id)
                    a = self._box_alpha
                    track.center_x = track.center_x * (1 - a) + float(detection["center_x"]) * a
                    track.center_y = track.center_y * (1 - a) + float(detection["center_y"]) * a
                    track.w = track.w * (1 - a) + float(detection["w"]) * a
                    track.h = track.h * (1 - a) + float(detection["h"]) * a
                    track.rotation_deg = self._smooth_angle(track.rotation_deg, float(detection.get("rotation_deg", 0.0)), a)
                    track.last_seen = now
                detection["track"] = track
                assigned.append(track)

            state.last_access = now
            self._cleanup_sessions(now)
            return assigned

    def blend_emotion(self, track: Track, payload: Dict[str, object], frame_number: int) -> None:
        with self._lock:
            current = payload.get("emotion_probabilities", {})
            if not current:
                return
            if not track.emotion_probabilities:
                track.emotion_probabilities = dict(current)
            else:
                a = self._emotion_alpha
                track.emotion_probabilities = {
                    label: track.emotion_probabilities.get(label, 0.0) * (1 - a) + float(value) * a
                    for label, value in current.items()
                }
            track.raw_emotion_probabilities = dict(payload.get("raw_emotion_probabilities", {}))
            track.emotion = max(track.emotion_probabilities, key=track.emotion_probabilities.get)
            track.emotion_confidence = float(track.emotion_probabilities[track.emotion])
            track.last_emotion_frame = frame_number

    def set_age(self, track: Track, payload: Dict[str, object], frame_number: int) -> None:
        with self._lock:
            if not payload:
                return
            track.estimated_age = int(payload["estimated_age"])
            track.age_range = str(payload["age_range"])
            track.age_confidence = float(payload["age_confidence"])
            track.last_age_frame = frame_number

    def _get_state(self, session_id: str) -> SessionState:
        state = self._sessions.get(session_id)
        if state is None:
            state = SessionState()
            self._sessions[session_id] = state
        state.last_access = time.monotonic()
        return state

    def _expire_tracks(self, state: SessionState, now: float) -> None:
        expired = [track_id for track_id, track in state.tracks.items() if now - track.last_seen > self._track_ttl]
        for track_id in expired:
            del state.tracks[track_id]

    def _cleanup_sessions(self, now: float) -> None:
        expired = [session_id for session_id, state in self._sessions.items() if now - state.last_access > self._session_ttl]
        for session_id in expired:
            del self._sessions[session_id]

    @staticmethod
    def _smooth_angle(previous: float, current: float, alpha: float) -> float:
        difference = (current - previous + 180.0) % 360.0 - 180.0
        return previous + difference * alpha
