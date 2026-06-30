from __future__ import annotations

import math
from typing import Dict, Iterable, List

import numpy as np


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def rotated_box_polygon(center_x: float, center_y: float, width: float, height: float, angle_deg: float) -> List[Dict[str, float]]:
    angle = math.radians(angle_deg)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    points = []
    for local_x, local_y in (
        (-width / 2, -height / 2),
        (width / 2, -height / 2),
        (width / 2, height / 2),
        (-width / 2, height / 2),
    ):
        x = center_x + local_x * cos_a - local_y * sin_a
        y = center_y + local_x * sin_a + local_y * cos_a
        points.append({"x": round(x, 2), "y": round(y, 2)})
    return points


def softmax(values: Iterable[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float32).reshape(-1)
    if array.size == 0:
        return array
    if np.all(array >= 0) and abs(float(array.sum()) - 1.0) < 1e-3:
        return array / max(float(array.sum()), 1e-9)
    shifted = array - np.max(array)
    exp = np.exp(shifted)
    return exp / max(float(exp.sum()), 1e-9)


def standard_age_range(age: int) -> str:
    if age <= 12:
        return "0-12"
    if age <= 19:
        return "13-19"
    if age <= 29:
        return "20-29"
    if age <= 39:
        return "30-39"
    if age <= 49:
        return "40-49"
    if age <= 59:
        return "50-59"
    return "60+"
