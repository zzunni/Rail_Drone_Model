"""Online rail-geometry prediction from past accepted LATRack paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque

import numpy as np


@dataclass
class RailGeometryPredictorConfig:
    enabled: bool = True
    history_size: int = 5
    poly_degree: int = 2
    min_points_for_fit: int = 8
    min_history_for_prediction: int = 2
    velocity_ema_alpha: float = 0.70
    prediction_confidence_decay: float = 0.85
    max_prediction_distance_norm: float = 0.18
    max_bottom_prediction_distance_norm: float = 0.22
    max_angle_diff: float = 0.35
    max_curvature_diff_norm: float = 0.08
    bottom_weight: float = 2.0
    middle_weight: float = 1.0
    top_weight: float = 0.6
    hard_reject_when_confident: bool = True
    min_confidence_for_hard_reject: float = 0.55


@dataclass
class RailCurveState:
    coeffs: object
    centerline: object
    image_shape: object
    confidence: float
    frame_id: int


@dataclass
class RailPredictionResult:
    available: bool
    predicted_coeffs: object = None
    predicted_centerline: object = None
    prediction_confidence: float = 0.0
    reason: str = ""


@dataclass
class RailCandidatePredictionScore:
    prior_available: bool
    prediction_confidence: float = 0.0
    prediction_distance_norm: float = 0.0
    bottom_prediction_distance_norm: float = 0.0
    angle_diff: float = 0.0
    curvature_diff_norm: float = 0.0
    prediction_energy: float = 0.0
    prediction_reject_reasons: list[str] = field(default_factory=list)


class RailGeometryPredictor:
    """Predict expected current rail geometry from accepted past paths only."""

    def __init__(self, config: RailGeometryPredictorConfig | None = None):
        self.config = config or RailGeometryPredictorConfig()
        self.history: deque[RailCurveState] = deque(maxlen=max(1, int(self.config.history_size)))
        self.velocity: np.ndarray | None = None
        self.prediction_confidence: float = 0.0

    def reset(self) -> None:
        self.history.clear()
        self.velocity = None
        self.prediction_confidence = 0.0

    def fit_curve(self, centerline, image_shape) -> np.ndarray | None:
        points = _sanitize_centerline(centerline)
        if points.shape[0] < int(self.config.min_points_for_fit):
            return None
        image_h, image_w = _shape_hw(image_shape)
        if image_h <= 1 or image_w <= 1:
            return None
        x_norm = points[:, 0].astype(np.float64) / float(image_w - 1)
        y_norm = points[:, 1].astype(np.float64) / float(image_h - 1)
        valid = np.isfinite(x_norm) & np.isfinite(y_norm)
        x_norm = x_norm[valid]
        y_norm = y_norm[valid]
        if x_norm.size < int(self.config.min_points_for_fit):
            return None
        degree = int(min(max(1, self.config.poly_degree), x_norm.size - 1))
        try:
            coeffs = np.polyfit(y_norm, x_norm, degree)
        except (np.linalg.LinAlgError, ValueError):
            return None
        return _pad_coeffs(coeffs, int(self.config.poly_degree))

    def coeffs_to_centerline(self, coeffs, image_shape, num_points: int = 40, y_min=None, y_max=None) -> np.ndarray:
        coeffs_arr = _coeffs_array(coeffs)
        if coeffs_arr is None:
            return np.empty((0, 2), dtype=np.float32)
        image_h, image_w = _shape_hw(image_shape)
        y0 = 0.08 if y_min is None else float(y_min) / max(1.0, float(image_h - 1))
        y1 = 0.97 if y_max is None else float(y_max) / max(1.0, float(image_h - 1))
        anchors_y = np.linspace(np.clip(y0, 0.0, 1.0), np.clip(y1, 0.0, 1.0), int(max(2, num_points)))
        x_norm = np.polyval(coeffs_arr, anchors_y)
        x_px = np.clip(x_norm * float(max(1, image_w - 1)), 0, image_w - 1)
        y_px = np.clip(anchors_y * float(max(1, image_h - 1)), 0, image_h - 1)
        return np.column_stack([x_px, y_px]).astype(np.float32)

    def compute_curve_angle(self, coeffs) -> float:
        coeffs_arr = _coeffs_array(coeffs)
        if coeffs_arr is None:
            return 0.0
        derivative = np.polyder(coeffs_arr)
        slope = float(np.polyval(derivative, 0.75)) if derivative.size else 0.0
        return float(np.arctan(slope))

    def compute_curve_curvature(self, coeffs) -> float:
        coeffs_arr = _coeffs_array(coeffs)
        if coeffs_arr is None or coeffs_arr.size < 3:
            return 0.0
        second = np.polyder(coeffs_arr, 2)
        if second.size == 0:
            return 0.0
        anchors = np.linspace(0.10, 0.95, 24)
        return float(np.mean(np.abs(np.polyval(second, anchors))))

    def update(self, centerline, image_shape, frame_id=None, quality_score: float = 1.0) -> None:
        if not self.config.enabled:
            return
        coeffs = self.fit_curve(centerline, image_shape)
        if coeffs is None:
            self.notify_rejected()
            return
        frame = -1 if frame_id is None else int(frame_id)
        curve = self.coeffs_to_centerline(coeffs, image_shape)
        if self.history:
            previous_coeffs = _coeffs_array(self.history[-1].coeffs)
            if previous_coeffs is not None and previous_coeffs.shape == coeffs.shape:
                delta = coeffs - previous_coeffs
                if self.velocity is None:
                    self.velocity = delta
                else:
                    alpha = float(np.clip(self.config.velocity_ema_alpha, 0.0, 1.0))
                    self.velocity = (alpha * self.velocity + (1.0 - alpha) * delta).astype(np.float64)
        else:
            self.velocity = np.zeros_like(coeffs, dtype=np.float64)

        quality = float(np.clip(quality_score, 0.0, 1.0))
        self.prediction_confidence = float(np.clip(max(self.prediction_confidence, 0.45) * 0.70 + quality * 0.30, 0.0, 1.0))
        self.history.append(RailCurveState(coeffs=coeffs, centerline=curve, image_shape=image_shape, confidence=self.prediction_confidence, frame_id=frame))

    def notify_rejected(self) -> None:
        self.prediction_confidence *= float(np.clip(self.config.prediction_confidence_decay, 0.0, 1.0))

    def predict(self, image_shape) -> RailPredictionResult:
        if not self.config.enabled:
            return RailPredictionResult(False, reason="disabled")
        if len(self.history) < int(self.config.min_history_for_prediction):
            return RailPredictionResult(False, prediction_confidence=self.prediction_confidence, reason="insufficient_history")
        last_coeffs = _coeffs_array(self.history[-1].coeffs)
        if last_coeffs is None:
            return RailPredictionResult(False, prediction_confidence=self.prediction_confidence, reason="missing_coeffs")
        velocity = self.velocity if self.velocity is not None and self.velocity.shape == last_coeffs.shape else np.zeros_like(last_coeffs)
        predicted_coeffs = (last_coeffs + velocity).astype(np.float64)
        predicted_centerline = self.coeffs_to_centerline(predicted_coeffs, image_shape)
        return RailPredictionResult(
            available=predicted_centerline.shape[0] >= 2,
            predicted_coeffs=predicted_coeffs,
            predicted_centerline=predicted_centerline,
            prediction_confidence=float(np.clip(self.prediction_confidence, 0.0, 1.0)),
            reason="ok",
        )

    def score_candidate(self, candidate_centerline, image_shape) -> RailCandidatePredictionScore:
        prediction = self.predict(image_shape)
        return self.score_candidate_with_prediction(candidate_centerline, image_shape, prediction)

    def score_candidate_with_prediction(self, candidate_centerline, image_shape, prediction: RailPredictionResult) -> RailCandidatePredictionScore:
        if not prediction.available:
            return RailCandidatePredictionScore(False, prediction_confidence=prediction.prediction_confidence)
        candidate_coeffs = self.fit_curve(candidate_centerline, image_shape)
        if candidate_coeffs is None:
            return RailCandidatePredictionScore(False, prediction_confidence=prediction.prediction_confidence, prediction_reject_reasons=["candidate_curve_fit_failed"])

        image_h, image_w = _shape_hw(image_shape)
        anchors = np.linspace(0.10, 0.97, 40)
        pred_x = np.polyval(_coeffs_array(prediction.predicted_coeffs), anchors)
        cand_x = np.polyval(candidate_coeffs, anchors)
        weights = np.where(anchors >= 0.70, self.config.bottom_weight, np.where(anchors >= 0.40, self.config.middle_weight, self.config.top_weight))
        dx = np.abs(cand_x - pred_x)
        prediction_distance_norm = float(np.average(dx, weights=weights))
        bottom = anchors >= 0.70
        bottom_prediction_distance_norm = float(np.mean(dx[bottom])) if np.any(bottom) else prediction_distance_norm
        angle_diff = float(abs(self.compute_curve_angle(candidate_coeffs) - self.compute_curve_angle(prediction.predicted_coeffs)))
        curvature_diff_norm = float(abs(self.compute_curve_curvature(candidate_coeffs) - self.compute_curve_curvature(prediction.predicted_coeffs)))
        prediction_energy = float(
            2.0 * prediction_distance_norm
            + 2.5 * bottom_prediction_distance_norm
            + 0.8 * angle_diff
            + 1.0 * curvature_diff_norm
        )

        reasons: list[str] = []
        confident = prediction.prediction_confidence >= self.config.min_confidence_for_hard_reject
        if self.config.hard_reject_when_confident and confident:
            if prediction_distance_norm > self.config.max_prediction_distance_norm:
                reasons.append("prediction_distance_too_large")
            if bottom_prediction_distance_norm > self.config.max_bottom_prediction_distance_norm:
                reasons.append("bottom_prediction_distance_too_large")
            if angle_diff > self.config.max_angle_diff:
                reasons.append("angle_diff_too_large")
            if curvature_diff_norm > self.config.max_curvature_diff_norm:
                reasons.append("curvature_diff_too_large")

        return RailCandidatePredictionScore(
            prior_available=True,
            prediction_confidence=prediction.prediction_confidence,
            prediction_distance_norm=prediction_distance_norm,
            bottom_prediction_distance_norm=bottom_prediction_distance_norm,
            angle_diff=angle_diff,
            curvature_diff_norm=curvature_diff_norm,
            prediction_energy=prediction_energy,
            prediction_reject_reasons=reasons,
        )


def _shape_hw(image_shape) -> tuple[int, int]:
    return int(image_shape[0]), int(image_shape[1])


def _sanitize_centerline(centerline) -> np.ndarray:
    points = np.asarray(centerline, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float32)
    points = points[np.all(np.isfinite(points), axis=1)]
    if points.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32)
    return points[np.argsort(points[:, 1])].astype(np.float32)


def _pad_coeffs(coeffs, target_degree: int) -> np.ndarray:
    arr = np.asarray(coeffs, dtype=np.float64).reshape(-1)
    target_len = int(target_degree) + 1
    if arr.size < target_len:
        arr = np.pad(arr, (target_len - arr.size, 0), mode="constant")
    elif arr.size > target_len:
        arr = arr[-target_len:]
    return arr.astype(np.float64)


def _coeffs_array(coeffs) -> np.ndarray | None:
    if coeffs is None:
        return None
    arr = np.asarray(coeffs, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    return arr
