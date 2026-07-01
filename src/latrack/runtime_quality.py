"""Runtime mask and centerline quality scoring for LATRack."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class MaskQuality:
    has_mask: bool
    area_ratio: float
    num_components: int
    largest_component_ratio: float
    vertical_extent_ratio: float
    bottom_support_ratio: float
    center_bottom_distance_norm: float
    confidence: float
    score: float
    failure_reasons: list[str]


@dataclass
class CenterlineQuality:
    has_centerline: bool
    num_points: int
    length_ratio: float
    mean_abs_dx_norm: float
    max_abs_dx_norm: float
    zigzag_score: float
    curvature_score: float
    temporal_jump_score: float
    score: float
    failure_reasons: list[str]


def analyze_mask_quality(mask, image_shape, confidence=None) -> MaskQuality:
    """Analyze binary mask quality using geometry and support heuristics."""
    image_h, image_w = _shape_hw(image_shape)
    binary = _to_binary_mask(mask, image_h, image_w)
    conf = 1.0 if confidence is None else float(np.clip(float(confidence), 0.0, 1.0))
    failure_reasons: list[str] = []

    mask_pixels = int(binary.sum())
    image_pixels = max(1, image_h * image_w)
    area_ratio = float(mask_pixels / image_pixels)

    if mask_pixels == 0:
        return MaskQuality(
            has_mask=False,
            area_ratio=0.0,
            num_components=0,
            largest_component_ratio=0.0,
            vertical_extent_ratio=0.0,
            bottom_support_ratio=0.0,
            center_bottom_distance_norm=1.0,
            confidence=conf,
            score=0.0,
            failure_reasons=["no_prediction"],
        )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    component_areas = stats[1:, cv2.CC_STAT_AREA] if num_labels > 1 else np.empty((0,), dtype=np.int32)
    num_components = int(component_areas.size)
    largest_area = int(component_areas.max()) if component_areas.size else 0
    largest_component_ratio = float(largest_area / max(1, mask_pixels))

    ys, xs = np.where(binary > 0)
    vertical_extent_ratio = float((int(ys.max()) - int(ys.min())) / max(1, image_h))
    bottom_y0 = int(round(image_h * 0.80))
    bottom_band = binary[bottom_y0:image_h, :]
    bottom_support_ratio = float(bottom_band.sum() / max(1, bottom_band.size))
    bottom_xs = xs[ys >= bottom_y0]
    if bottom_xs.size == 0:
        bottom_xs = xs[ys >= np.percentile(ys, 80)]
    bottom_median_x = float(np.median(bottom_xs)) if bottom_xs.size else float(image_w) * 0.5
    center_bottom_distance_norm = float(abs(bottom_median_x - image_w * 0.5) / max(1, image_w))

    if area_ratio < 0.002:
        failure_reasons.append("tiny_mask")
    if area_ratio > 0.35:
        failure_reasons.append("huge_mask")
    if num_components > 6:
        failure_reasons.append("fragmented_mask")
    if vertical_extent_ratio < 0.25:
        failure_reasons.append("low_vertical_extent")
    if bottom_support_ratio < 0.005:
        failure_reasons.append("no_bottom_support")

    area_score = _triangular_score(area_ratio, low=0.002, ideal_low=0.015, ideal_high=0.12, high=0.35)
    vertical_score = float(np.clip(vertical_extent_ratio / 0.65, 0.0, 1.0))
    bottom_score = float(np.clip(bottom_support_ratio / 0.06, 0.0, 1.0))
    center_score = float(np.clip(1.0 - center_bottom_distance_norm / 0.50, 0.0, 1.0))
    component_score = float(np.clip(largest_component_ratio, 0.0, 1.0))

    score = (
        0.20 * conf
        + 0.25 * area_score
        + 0.20 * vertical_score
        + 0.15 * bottom_score
        + 0.15 * component_score
        + 0.05 * center_score
    )
    score = float(np.clip(score, 0.0, 1.0))

    return MaskQuality(
        has_mask=True,
        area_ratio=area_ratio,
        num_components=num_components,
        largest_component_ratio=largest_component_ratio,
        vertical_extent_ratio=vertical_extent_ratio,
        bottom_support_ratio=bottom_support_ratio,
        center_bottom_distance_norm=center_bottom_distance_norm,
        confidence=conf,
        score=score,
        failure_reasons=failure_reasons,
    )


def extract_centerline_from_mask(mask, num_rows=40) -> np.ndarray:
    """Extract a simple row-median centerline from a binary mask."""
    binary = _to_binary_mask(mask)
    if binary.size == 0 or int(binary.sum()) == 0:
        return np.empty((0, 2), dtype=np.float32)

    image_h, _ = binary.shape[:2]
    rows = np.linspace(image_h * 0.95, image_h * 0.10, int(max(2, num_rows)))
    points: list[list[float]] = []
    band_radius = max(1, int(round(image_h / max(80, int(num_rows) * 3))))

    for y_float in rows:
        y = int(np.clip(round(y_float), 0, image_h - 1))
        y0 = max(0, y - band_radius)
        y1 = min(image_h, y + band_radius + 1)
        _, xs = np.where(binary[y0:y1, :] > 0)
        if xs.size == 0:
            continue
        points.append([float(np.median(xs)), float(y)])

    if len(points) < 8:
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray(sorted(points, key=lambda item: item[1]), dtype=np.float32)


def analyze_centerline_quality(centerline, image_shape, previous_centerline=None) -> CenterlineQuality:
    """Analyze centerline smoothness, length, and temporal consistency."""
    image_h, image_w = _shape_hw(image_shape)
    points = _sanitize_centerline(centerline)
    failure_reasons: list[str] = []

    if points.shape[0] < 8:
        return CenterlineQuality(
            has_centerline=False,
            num_points=int(points.shape[0]),
            length_ratio=0.0,
            mean_abs_dx_norm=0.0,
            max_abs_dx_norm=0.0,
            zigzag_score=1.0,
            curvature_score=1.0,
            temporal_jump_score=0.0,
            score=0.0,
            failure_reasons=["centerline_missing"],
        )

    diffs = np.diff(points, axis=0)
    segment_lengths = np.linalg.norm(diffs, axis=1)
    length_ratio = float(segment_lengths.sum() / max(1.0, float(image_h)))
    dx_norm = np.abs(diffs[:, 0]) / max(1.0, float(image_w))
    mean_abs_dx_norm = float(np.mean(dx_norm)) if dx_norm.size else 0.0
    max_abs_dx_norm = float(np.max(dx_norm)) if dx_norm.size else 0.0

    if points.shape[0] >= 3:
        second_dx_norm = np.abs(points[:-2, 0] - 2.0 * points[1:-1, 0] + points[2:, 0]) / max(1.0, float(image_w))
        curvature_score = float(np.mean(second_dx_norm)) if second_dx_norm.size else 0.0
    else:
        curvature_score = 0.0

    raw_zigzag = _zigzag_ratio(points)
    zigzag_score = float(max(0.0, raw_zigzag - 1.0))
    temporal_jump_score = 0.0
    if previous_centerline is not None:
        temporal_jump_score = _temporal_jump(points, _sanitize_centerline(previous_centerline), image_w)

    if raw_zigzag > 1.35 or max_abs_dx_norm > 0.15:
        failure_reasons.append("centerline_zigzag")
    if temporal_jump_score > 0.12:
        failure_reasons.append("centerline_jump")
    if length_ratio < 0.25:
        failure_reasons.append("too_short")

    length_score = float(np.clip(length_ratio / 0.75, 0.0, 1.0))
    smooth_score = float(np.clip(1.0 - zigzag_score / 0.50, 0.0, 1.0))
    curvature_quality = float(np.clip(1.0 - curvature_score / 0.03, 0.0, 1.0))
    dx_quality = float(np.clip(1.0 - mean_abs_dx_norm / 0.06, 0.0, 1.0))
    temporal_quality = float(np.clip(1.0 - temporal_jump_score / 0.20, 0.0, 1.0))

    score = (
        0.25 * length_score
        + 0.25 * smooth_score
        + 0.20 * curvature_quality
        + 0.15 * dx_quality
        + 0.15 * temporal_quality
    )
    score = float(np.clip(score, 0.0, 1.0))

    return CenterlineQuality(
        has_centerline=True,
        num_points=int(points.shape[0]),
        length_ratio=length_ratio,
        mean_abs_dx_norm=mean_abs_dx_norm,
        max_abs_dx_norm=max_abs_dx_norm,
        zigzag_score=zigzag_score,
        curvature_score=curvature_score,
        temporal_jump_score=temporal_jump_score,
        score=score,
        failure_reasons=failure_reasons,
    )


def compute_prediction_quality(mask, image_shape, confidence=None, previous_centerline=None):
    """Compute combined runtime quality from mask and derived centerline."""
    mask_quality = analyze_mask_quality(mask, image_shape, confidence=confidence)
    centerline = extract_centerline_from_mask(mask)
    centerline_quality = analyze_centerline_quality(centerline, image_shape, previous_centerline=previous_centerline)
    total_quality_score = float(np.clip(0.55 * mask_quality.score + 0.45 * centerline_quality.score, 0.0, 1.0))
    is_reliable = bool(
        mask_quality.has_mask
        and centerline_quality.has_centerline
        and mask_quality.score >= 0.35
        and centerline_quality.score >= 0.35
        and 0.002 <= mask_quality.area_ratio <= 0.35
    )
    return {
        "mask_quality": mask_quality,
        "centerline": centerline,
        "centerline_quality": centerline_quality,
        "total_quality_score": total_quality_score,
        "is_reliable": is_reliable,
    }


def _shape_hw(image_shape) -> tuple[int, int]:
    if len(image_shape) < 2:
        raise ValueError(f"image_shape must have at least height and width, got {image_shape}")
    return int(image_shape[0]), int(image_shape[1])


def _to_binary_mask(mask, image_h: int | None = None, image_w: int | None = None) -> np.ndarray:
    if mask is None:
        if image_h is None or image_w is None:
            return np.zeros((0, 0), dtype=np.uint8)
        return np.zeros((int(image_h), int(image_w)), dtype=np.uint8)
    array = np.asarray(mask)
    if array.ndim == 3:
        array = np.any(array > 0, axis=2)
    binary = (array > 0).astype(np.uint8)
    if image_h is not None and image_w is not None and binary.shape[:2] != (int(image_h), int(image_w)):
        binary = cv2.resize(binary, (int(image_w), int(image_h)), interpolation=cv2.INTER_NEAREST)
    return (binary > 0).astype(np.uint8)


def _sanitize_centerline(centerline) -> np.ndarray:
    points = np.asarray(centerline, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float32)
    points = points[np.all(np.isfinite(points), axis=1)]
    if points.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32)
    return points[np.argsort(points[:, 1])].astype(np.float32)


def _zigzag_ratio(points: np.ndarray) -> float:
    if points.shape[0] < 2:
        return float("inf")
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    straight = float(np.linalg.norm(points[-1] - points[0]))
    if straight < 1e-6:
        return float("inf")
    return length / straight


def _temporal_jump(current: np.ndarray, previous: np.ndarray, image_w: int) -> float:
    if current.shape[0] == 0 or previous.shape[0] == 0:
        return 0.0
    reference_y = current[:, 1]
    prev_unique = _unique_y(previous)
    if prev_unique.shape[0] < 2:
        return 0.0
    prev_x = np.interp(reference_y, prev_unique[:, 1], prev_unique[:, 0])
    return float(np.mean(np.abs(current[:, 0] - prev_x)) / max(1.0, float(image_w)))


def _unique_y(points: np.ndarray) -> np.ndarray:
    points = _sanitize_centerline(points)
    if points.shape[0] == 0:
        return points
    unique_y = np.unique(points[:, 1])
    rows = [[float(np.median(points[points[:, 1] == y, 0])), float(y)] for y in unique_y]
    return np.asarray(rows, dtype=np.float32)


def _triangular_score(value: float, low: float, ideal_low: float, ideal_high: float, high: float) -> float:
    value = float(value)
    if value < low or value > high:
        return 0.0
    if ideal_low <= value <= ideal_high:
        return 1.0
    if value < ideal_low:
        return float(np.clip((value - low) / max(1e-6, ideal_low - low), 0.0, 1.0))
    return float(np.clip((high - value) / max(1e-6, high - ideal_high), 0.0, 1.0))
