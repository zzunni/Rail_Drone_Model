"""Evaluation metrics for LATRack centerline candidates and trackers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def centerline_length(points: np.ndarray) -> float:
    """Compute polyline length in pixels."""
    pts = _sanitize_points(points)
    if pts.shape[0] < 2:
        return float("nan")
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def bottom_x(points: np.ndarray) -> float:
    """Return the x-coordinate at the largest y point."""
    pts = _sanitize_points(points)
    if pts.shape[0] == 0:
        return float("nan")
    return float(pts[np.argmax(pts[:, 1]), 0])


def bottom_center_error(
    points: np.ndarray,
    image_w: int,
    target_x_ratio: float = 0.5,
) -> float:
    """Return normalized bottom-center error."""
    if image_w <= 0:
        return float("nan")
    x_bottom = bottom_x(points)
    if not np.isfinite(x_bottom):
        return float("nan")
    return float(abs(x_bottom - target_x_ratio * image_w) / image_w)


def centerline_jitter(
    current_points: np.ndarray,
    previous_points: np.ndarray,
) -> float:
    """Align centerlines by y-coordinate and compute mean point distance."""
    current = _sanitize_points(current_points)
    previous = _sanitize_points(previous_points)
    if current.shape[0] == 0 or previous.shape[0] == 0:
        return float("nan")
    aligned_current = align_points_by_y(current, previous)
    if aligned_current.shape[0] == 0:
        return float("nan")
    return float(np.linalg.norm(aligned_current - previous, axis=1).mean())


def centerline_angle(points: np.ndarray) -> float:
    """Compute centerline direction angle from top point to bottom point."""
    pts = _sanitize_points(points)
    if pts.shape[0] < 2:
        return float("nan")
    top = pts[0]
    bottom = pts[-1]
    vector = bottom - top
    return float(np.arctan2(vector[1], vector[0]))


def direction_change(
    current_points: np.ndarray,
    previous_points: np.ndarray,
) -> float:
    """Return absolute wrapped direction-angle difference in radians."""
    current_angle = centerline_angle(current_points)
    previous_angle = centerline_angle(previous_points)
    if not np.isfinite(current_angle) or not np.isfinite(previous_angle):
        return float("nan")
    diff = (current_angle - previous_angle + np.pi) % (2.0 * np.pi) - np.pi
    return float(abs(diff))


def curvature_profile(points: np.ndarray) -> np.ndarray:
    """Approximate curvature with second-order point differences."""
    pts = _sanitize_points(points)
    if pts.shape[0] < 3:
        return np.empty((0,), dtype=np.float32)
    second = pts[:-2] - 2.0 * pts[1:-1] + pts[2:]
    return np.linalg.norm(second, axis=1).astype(np.float32)


def mean_curvature(points: np.ndarray) -> float:
    """Return mean second-order difference magnitude."""
    profile = curvature_profile(points)
    if profile.size == 0:
        return float("nan")
    return float(np.mean(profile))


def zigzag_ratio(points: np.ndarray) -> float:
    """Return polyline length divided by straight-line distance."""
    pts = _sanitize_points(points)
    if pts.shape[0] < 2:
        return float("nan")
    length = centerline_length(pts)
    straight = float(np.linalg.norm(pts[-1] - pts[0]))
    if straight < 1e-6:
        return float("nan")
    return float(length / straight)


def track_switch_proxy(
    current_points: np.ndarray,
    previous_points: np.ndarray,
    image_w: int,
    jump_threshold_ratio: float = 0.12,
) -> bool:
    """Flag a possible identity switch from bottom jump or aligned distance."""
    if image_w <= 0:
        return False
    current = _sanitize_points(current_points)
    previous = _sanitize_points(previous_points)
    if current.shape[0] == 0 or previous.shape[0] == 0:
        return False

    bottom_jump = abs(bottom_x(current) - bottom_x(previous))
    mean_distance = centerline_jitter(current, previous)
    return bool(
        bottom_jump > jump_threshold_ratio * image_w
        or (np.isfinite(mean_distance) and mean_distance > 0.15 * image_w)
    )


def load_centerline_gt(json_path: str | Path) -> dict[str, Any]:
    """Load manual centerline ground truth JSON, returning an empty dict if absent."""
    path = Path(json_path)
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def centerline_error_to_gt(
    pred_points: np.ndarray,
    gt_points: np.ndarray,
) -> float:
    """Mean aligned distance from predicted centerline to manual GT points."""
    pred = _sanitize_points(pred_points)
    gt = _sanitize_points(gt_points)
    if pred.shape[0] == 0 or gt.shape[0] == 0:
        return float("nan")
    aligned_pred = align_points_by_y(pred, gt)
    if aligned_pred.shape[0] == 0:
        return float("nan")
    return float(np.linalg.norm(aligned_pred - gt, axis=1).mean())


def align_points_by_y(points: np.ndarray, reference_points: np.ndarray) -> np.ndarray:
    """Interpolate x values from points at the y coordinates of reference_points."""
    pts = _unique_by_y(_sanitize_points(points))
    ref = _sanitize_points(reference_points)
    if pts.shape[0] == 0 or ref.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32)
    if pts.shape[0] == 1:
        xs = np.full((ref.shape[0],), float(pts[0, 0]), dtype=np.float32)
    else:
        xs = np.interp(ref[:, 1], pts[:, 1], pts[:, 0]).astype(np.float32)
    return np.column_stack([xs, ref[:, 1]]).astype(np.float32)


def _sanitize_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float32)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    return pts[np.argsort(pts[:, 1])].astype(np.float32)


def _unique_by_y(points: np.ndarray) -> np.ndarray:
    pts = _sanitize_points(points)
    if pts.shape[0] == 0:
        return pts
    unique_y = np.unique(pts[:, 1])
    rows = [(float(np.median(pts[pts[:, 1] == y, 0])), float(y)) for y in unique_y]
    return np.asarray(rows, dtype=np.float32)
