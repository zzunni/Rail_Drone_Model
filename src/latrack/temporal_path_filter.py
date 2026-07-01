"""Physics-constrained temporal path filtering for LATRack centerlines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class PathFilterConfig:
    num_anchors: int = 40
    ema_alpha: float = 0.65
    max_mean_innovation_norm: float = 0.10
    max_bottom_jump_norm: float = 0.14
    max_zigzag_score: float = 0.030
    max_curvature_score: float = 0.050
    suspect_to_hold_frames: int = 3
    hold_to_lost_frames: int = 10
    relocalize_confirm_frames: int = 3
    velocity_decay: float = 0.80
    min_update_gain: float = 0.05
    max_update_gain: float = 0.45
    innovation_tau: float = 0.08


@dataclass
class PathFilterResult:
    status: str
    accepted: bool
    predicted_centerline: object
    raw_centerline: object
    filtered_centerline: object
    innovation_norm: float
    bottom_jump_norm: float
    zigzag_score: float
    curvature_score: float
    temporal_energy: float
    update_gain: float
    reject_reasons: list[str]


class TemporalPathFilter:
    """Reject physically implausible centerline updates and hold prediction."""

    def __init__(self, config: PathFilterConfig | None = None):
        self.config = config or PathFilterConfig()
        self.previous_filtered: np.ndarray | None = None
        self.velocity: np.ndarray | None = None
        self.image_h: int = 0
        self.image_w: int = 0
        self.rejected_frames: int = 0

    def reset(self) -> None:
        self.previous_filtered = None
        self.velocity = None
        self.image_h = 0
        self.image_w = 0
        self.rejected_frames = 0

    def resample_centerline(self, centerline, num_anchors: int = 40) -> np.ndarray:
        points = _clean_points(centerline)
        if points.shape[0] < 2:
            return np.empty((0, 2), dtype=np.float32)

        unique_y = np.unique(points[:, 1])
        if unique_y.size < 2:
            return np.empty((0, 2), dtype=np.float32)
        xs = np.asarray([np.median(points[points[:, 1] == y, 0]) for y in unique_y], dtype=np.float32)
        y_min = float(unique_y.min())
        y_max = float(unique_y.max())
        if not np.isfinite(y_min) or not np.isfinite(y_max) or y_max <= y_min:
            return np.empty((0, 2), dtype=np.float32)

        anchors_y = np.linspace(y_min, y_max, int(max(2, num_anchors)), dtype=np.float32)
        anchors_x = np.interp(anchors_y, unique_y, xs).astype(np.float32)
        return np.column_stack([anchors_x, anchors_y]).astype(np.float32)

    def predict(self) -> np.ndarray | None:
        if self.previous_filtered is None:
            return None
        if self.velocity is None:
            return self.previous_filtered.copy()
        return (self.previous_filtered + self.velocity).astype(np.float32)

    def compute_temporal_metrics(self, raw_centerline, quality_score: float) -> dict[str, Any]:
        raw = self.resample_centerline(raw_centerline, self.config.num_anchors)
        predicted = self.predict()
        if raw.shape[0] < 2:
            return _empty_metrics(predicted, raw)

        raw = self._clip_points(raw)
        if predicted is None or predicted.shape[0] != raw.shape[0]:
            predicted = raw.copy()
        predicted = self._clip_points(predicted)

        image_w = max(1.0, float(self.image_w))
        dx = raw[:, 0] - predicted[:, 0]
        innovation_norm = float(np.mean(np.abs(dx)) / image_w)
        bottom_jump_norm = float(abs(_bottom_x(raw) - _bottom_x(predicted)) / image_w)

        velocity_error_norm = 0.0
        if self.previous_filtered is not None:
            expected_velocity = predicted - self.previous_filtered
            observed_velocity = raw - self.previous_filtered
            velocity_error_norm = float(np.mean(np.abs(observed_velocity[:, 0] - expected_velocity[:, 0])) / image_w)

        zigzag_score, curvature_score = _shape_scores(raw, image_w)
        temporal_energy = float(
            innovation_norm
            + 0.75 * bottom_jump_norm
            + 0.50 * velocity_error_norm
            + 1.50 * zigzag_score
            + 1.00 * curvature_score
            + 0.10 * max(0.0, 1.0 - float(quality_score))
        )
        return {
            "predicted_centerline": predicted,
            "raw_centerline": raw,
            "innovation_norm": innovation_norm,
            "bottom_jump_norm": bottom_jump_norm,
            "velocity_error_norm": velocity_error_norm,
            "zigzag_score": zigzag_score,
            "curvature_score": curvature_score,
            "temporal_energy": temporal_energy,
        }

    def should_accept(self, metrics: dict, quality_score: float) -> tuple[bool, list[str]]:
        raw = np.asarray(metrics.get("raw_centerline"), dtype=np.float32)
        reasons: list[str] = []
        if raw.ndim != 2 or raw.shape[0] < 2:
            reasons.append("no_raw_centerline")
        if float(quality_score) <= 0.05:
            reasons.append("low_quality_score")
        if self.previous_filtered is None:
            return len(reasons) == 0, reasons
        if float(metrics.get("innovation_norm", 0.0)) > self.config.max_mean_innovation_norm:
            reasons.append("innovation_too_large")
        if float(metrics.get("bottom_jump_norm", 0.0)) > self.config.max_bottom_jump_norm:
            reasons.append("bottom_jump_too_large")
        if float(metrics.get("zigzag_score", 0.0)) > self.config.max_zigzag_score:
            reasons.append("zigzag_too_large")
        if float(metrics.get("curvature_score", 0.0)) > self.config.max_curvature_score:
            reasons.append("curvature_too_large")
        return len(reasons) == 0, reasons

    def update(self, raw_centerline, quality_score: float, image_shape) -> PathFilterResult:
        self.image_h = int(image_shape[0])
        self.image_w = int(image_shape[1])
        raw = self.resample_centerline(raw_centerline, self.config.num_anchors)
        raw = self._clip_points(raw)

        if self.previous_filtered is None:
            if raw.shape[0] >= 2 and float(quality_score) > 0.05:
                self.previous_filtered = raw.copy()
                self.velocity = np.zeros_like(raw, dtype=np.float32)
                self.rejected_frames = 0
                return self._result("initialized", True, None, raw, raw, 0.0, 0.0, *(_shape_scores(raw, max(1.0, float(self.image_w)))), 0.0, 1.0, [])
            return self._result("lost", False, None, raw, None, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ["no_raw_centerline"])

        predicted = self.predict()
        metrics = self.compute_temporal_metrics(raw, quality_score)
        accepted, reasons = self.should_accept(metrics, quality_score)

        if accepted:
            predicted_for_update = metrics["predicted_centerline"]
            innovation = float(metrics["innovation_norm"])
            update_gain = float(
                np.clip(
                    float(quality_score) * np.exp(-innovation / max(1e-6, self.config.innovation_tau)),
                    self.config.min_update_gain,
                    self.config.max_update_gain,
                )
            )
            filtered = ((1.0 - update_gain) * predicted_for_update + update_gain * metrics["raw_centerline"]).astype(np.float32)
            previous = self.previous_filtered.copy()
            self.previous_filtered = self._clip_points(filtered)
            self.velocity = (self.previous_filtered - previous).astype(np.float32)
            self.rejected_frames = 0
            return self._result_from_metrics("tracking", True, metrics, self.previous_filtered, update_gain, [])

        self.rejected_frames += 1
        if self.velocity is not None:
            self.velocity = (self.velocity * float(self.config.velocity_decay)).astype(np.float32)
        held = predicted if predicted is not None else self.previous_filtered
        held = self._clip_points(held) if held is not None else None
        self.previous_filtered = held
        if self.rejected_frames >= self.config.hold_to_lost_frames:
            status = "lost"
        elif self.rejected_frames >= self.config.suspect_to_hold_frames:
            status = "hold_previous"
        else:
            status = "suspect"
        return self._result_from_metrics(status, False, metrics, held, 0.0, reasons)

    def force_reinitialize(self, raw_centerline) -> None:
        raw = self.resample_centerline(raw_centerline, self.config.num_anchors)
        if raw.shape[0] >= 2:
            self.previous_filtered = self._clip_points(raw)
            self.velocity = np.zeros_like(self.previous_filtered, dtype=np.float32)
            self.rejected_frames = 0

    def _result_from_metrics(
        self,
        status: str,
        accepted: bool,
        metrics: dict,
        filtered,
        update_gain: float,
        reject_reasons: list[str],
    ) -> PathFilterResult:
        return PathFilterResult(
            status=status,
            accepted=accepted,
            predicted_centerline=metrics.get("predicted_centerline"),
            raw_centerline=metrics.get("raw_centerline"),
            filtered_centerline=filtered,
            innovation_norm=float(metrics.get("innovation_norm", 0.0)),
            bottom_jump_norm=float(metrics.get("bottom_jump_norm", 0.0)),
            zigzag_score=float(metrics.get("zigzag_score", 0.0)),
            curvature_score=float(metrics.get("curvature_score", 0.0)),
            temporal_energy=float(metrics.get("temporal_energy", 0.0)),
            update_gain=float(update_gain),
            reject_reasons=reject_reasons,
        )

    def _result(
        self,
        status: str,
        accepted: bool,
        predicted,
        raw,
        filtered,
        innovation_norm: float,
        bottom_jump_norm: float,
        zigzag_score: float,
        curvature_score: float,
        temporal_energy: float,
        update_gain: float,
        reject_reasons: list[str],
    ) -> PathFilterResult:
        return PathFilterResult(status, accepted, predicted, raw, filtered, innovation_norm, bottom_jump_norm, zigzag_score, curvature_score, temporal_energy, update_gain, reject_reasons)

    def _clip_points(self, points) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float32)
        if self.image_w > 0:
            pts[:, 0] = np.clip(pts[:, 0], 0, self.image_w - 1)
        if self.image_h > 0:
            pts[:, 1] = np.clip(pts[:, 1], 0, self.image_h - 1)
        return pts.astype(np.float32)


def _empty_metrics(predicted, raw) -> dict[str, Any]:
    return {
        "predicted_centerline": predicted,
        "raw_centerline": raw,
        "innovation_norm": 0.0,
        "bottom_jump_norm": 0.0,
        "velocity_error_norm": 0.0,
        "zigzag_score": 0.0,
        "curvature_score": 0.0,
        "temporal_energy": 0.0,
    }


def _clean_points(centerline) -> np.ndarray:
    pts = np.asarray(centerline, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float32)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32)
    return pts[np.argsort(pts[:, 1])].astype(np.float32)


def _shape_scores(points: np.ndarray, image_w: float) -> tuple[float, float]:
    pts = _clean_points(points)
    if pts.shape[0] < 3:
        return 0.0, 0.0
    x_norm = pts[:, 0].astype(np.float32) / max(1.0, float(image_w))
    second = x_norm[:-2] - 2.0 * x_norm[1:-1] + x_norm[2:]
    zigzag = float(np.max(np.abs(second))) if second.size else 0.0
    curvature = float(np.mean(np.abs(second))) if second.size else 0.0
    return zigzag, curvature


def _bottom_x(points: np.ndarray) -> float:
    pts = _clean_points(points)
    if pts.shape[0] == 0:
        return float("nan")
    return float(pts[np.argmax(pts[:, 1]), 0])
