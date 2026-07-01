"""Helpers for ego-track corridor labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_ego_labels(json_path: Path) -> dict[str, Any]:
    """Load an ego-track label JSON payload."""
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected ego label JSON object, got {type(payload).__name__}")
    labels = payload.get("labels", {})
    if not isinstance(labels, dict):
        raise ValueError("Expected ego label JSON to contain a 'labels' object")
    return payload


def is_completed_ego_label(label: dict[str, Any]) -> bool:
    """Return True if a label has an ego corridor or centerline annotation."""
    corridor = _points_array(label.get("ego_corridor"))
    if corridor.shape[0] >= 3:
        return True
    centerline = _points_array(label.get("ego_centerline"))
    return centerline.shape[0] >= 2


def centerline_to_corridor_polygon(
    centerline: list[list[float]] | np.ndarray,
    image_w: int,
    image_h: int,
    width_px: float = 80,
) -> list[list[float]]:
    """Convert a pixel-coordinate centerline into a buffered corridor polygon."""
    points = _points_array(centerline)
    if points.shape[0] < 2 or image_w <= 0 or image_h <= 0 or width_px <= 0:
        return []

    tangents = np.zeros_like(points, dtype=np.float32)
    tangents[0] = points[1] - points[0]
    tangents[-1] = points[-1] - points[-2]
    if points.shape[0] > 2:
        tangents[1:-1] = points[2:] - points[:-2]

    normals = np.column_stack((-tangents[:, 1], tangents[:, 0])).astype(np.float32)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    valid = lengths[:, 0] > 1e-6
    if not np.any(valid):
        return []
    normals[valid] /= lengths[valid]

    for index in range(points.shape[0]):
        if valid[index]:
            continue
        previous = next((j for j in range(index - 1, -1, -1) if valid[j]), None)
        following = next((j for j in range(index + 1, points.shape[0]) if valid[j]), None)
        source = previous if previous is not None else following
        if source is not None:
            normals[index] = normals[source]

    half_width = float(width_px) * 0.5
    left = points + normals * half_width
    right = points - normals * half_width
    polygon = np.vstack([left, right[::-1]])
    polygon[:, 0] = np.clip(polygon[:, 0], 0, image_w - 1)
    polygon[:, 1] = np.clip(polygon[:, 1], 0, image_h - 1)
    return _dedupe_polygon(polygon)


def ego_label_to_polygon(
    label: dict[str, Any],
    image_w: int,
    image_h: int,
    default_width_px: float = 80,
) -> list[list[float]]:
    """Return the ego-track polygon for a label, buffering centerlines if needed."""
    corridor = _points_array(label.get("ego_corridor"))
    if corridor.shape[0] >= 3:
        corridor[:, 0] = np.clip(corridor[:, 0], 0, image_w - 1)
        corridor[:, 1] = np.clip(corridor[:, 1], 0, image_h - 1)
        return _dedupe_polygon(corridor)

    centerline = _points_array(label.get("ego_centerline"))
    if centerline.shape[0] >= 2:
        return centerline_to_corridor_polygon(centerline, image_w, image_h, width_px=default_width_px)

    return []


def _points_array(points: Any) -> np.ndarray:
    if not isinstance(points, list):
        return np.empty((0, 2), dtype=np.float32)
    cleaned = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        try:
            cleaned.append([float(point[0]), float(point[1])])
        except (TypeError, ValueError):
            continue
    if not cleaned:
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray(cleaned, dtype=np.float32).reshape(-1, 2)


def _dedupe_polygon(points: np.ndarray) -> list[list[float]]:
    deduped: list[list[float]] = []
    previous: tuple[float, float] | None = None
    for x_value, y_value in np.asarray(points, dtype=np.float32).reshape(-1, 2):
        current = (round(float(x_value), 3), round(float(y_value), 3))
        if previous == current:
            continue
        deduped.append([float(x_value), float(y_value)])
        previous = current
    if len(deduped) > 1:
        first = (round(deduped[0][0], 3), round(deduped[0][1], 3))
        last = (round(deduped[-1][0], 3), round(deduped[-1][1], 3))
        if first == last:
            deduped.pop()
    return deduped if len(deduped) >= 3 else []
