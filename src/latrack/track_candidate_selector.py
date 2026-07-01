"""Component-wise ego-track candidate selection for LATRack runtime."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from latrack.runtime_quality import (
    analyze_centerline_quality,
    analyze_mask_quality,
)


@dataclass
class CandidateSelectorConfig:
    max_components: int = 8
    min_component_area_ratio: float = 0.001
    max_component_area_ratio: float = 0.30
    min_bottom_support_ratio: float = 0.003
    min_vertical_extent_ratio: float = 0.16
    max_zigzag_score: float = 0.060
    max_center_bottom_distance_norm_init: float = 0.60
    dynamic_search_bottom_px: float = 90.0
    dynamic_search_top_px: float = 180.0
    lost_window_growth_px: float = 20.0
    use_polyfit_centerline: bool = True
    polyfit_degree: int = 2
    max_fit_residual_norm: float = 0.08
    raw_zigzag_as_penalty: bool = True
    search_window_suspect_scale: float = 1.5
    search_window_lost_scale: float = 3.0
    disable_search_window_when_lost: bool = True
    relocalize_confirm_frames: int = 2


@dataclass
class TrackCandidate:
    component_id: int
    mask: np.ndarray
    centerline: np.ndarray
    confidence: float
    area_ratio: float
    bottom_support_ratio: float
    vertical_extent_ratio: float
    center_bottom_distance_norm: float
    zigzag_score: float
    geometry_score: float
    temporal_score: float
    total_score: float
    fit_residual_score: float = 0.0
    raw_zigzag_score: float = 0.0
    prediction_distance_norm: float = 0.0
    bottom_prediction_distance_norm: float = 0.0
    angle_diff: float = 0.0
    curvature_diff_norm: float = 0.0
    prediction_energy: float = 0.0
    rail_prior_reject_reasons: list[str] = field(default_factory=list)
    memory_overlap: float = 0.0
    bottom_memory_overlap: float = 0.0
    bottom_identity_jump_norm: float = 0.0
    identity_penalty: float = 0.0
    switch_penalty: float = 0.0
    identity_reject_reasons: list[str] = field(default_factory=list)
    target_memory_available: bool = False
    target_memory_overlap: float = 0.0
    target_bottom_memory_overlap: float = 0.0
    target_bottom_jump_norm: float = 0.0
    target_penalty: float = 0.0
    target_reject_reasons: list[str] = field(default_factory=list)
    target_relocalization_allowed: bool = True
    penalty_reasons: list[str] = field(default_factory=list)
    reject_reasons: list[str] = field(default_factory=list)


def split_mask_components(mask, max_components: int = 8) -> list[tuple[int, np.ndarray]]:
    """Split a binary mask into connected components sorted by area descending."""
    binary = _to_binary_mask(mask)
    if binary.size == 0 or int(binary.sum()) == 0:
        return []

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    components: list[tuple[int, int, np.ndarray]] = []
    for component_id in range(1, num_labels):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        component_mask = (labels == component_id).astype(np.uint8)
        components.append((area, component_id, component_mask))

    components.sort(key=lambda item: item[0], reverse=True)
    return [(component_id, component_mask) for _, component_id, component_mask in components[: max(1, int(max_components))]]


def build_track_candidates(
    mask,
    image_shape,
    confidence,
    previous_centerline=None,
    lost_count: int = 0,
    path_filter_status: str = "tracking",
    rail_predictor=None,
    rail_prediction_result=None,
    rail_prior_weight: float = 1.5,
    identity_memory=None,
    identity_memory_weight: float = 2.0,
    identity_switch_penalty_weight: float = 3.0,
    config: CandidateSelectorConfig | None = None,
) -> list[TrackCandidate]:
    """Build and score component-wise track candidates from a model mask."""
    cfg = config or CandidateSelectorConfig()
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    conf = 0.0 if confidence is None else float(np.clip(float(confidence), 0.0, 1.0))
    previous = _sanitize_centerline(previous_centerline)
    has_previous = previous.shape[0] >= 2
    is_initializing = not has_previous or str(path_filter_status) in {"lost", "no_track"}
    candidates: list[TrackCandidate] = []

    for component_id, component_mask in split_mask_components(mask, cfg.max_components):
        mask_quality = analyze_mask_quality(component_mask, image_shape, confidence=conf)
        raw_points = _extract_row_anchor_points(component_mask)
        raw_quality = analyze_centerline_quality(raw_points, image_shape, previous_centerline=previous)
        centerline, fit_residual = _recover_centerline(component_mask, raw_points, image_shape, cfg)
        centerline_quality = analyze_centerline_quality(centerline, image_shape, previous_centerline=previous)
        reject_reasons: list[str] = []
        penalty_reasons: list[str] = []

        if mask_quality.area_ratio < cfg.min_component_area_ratio:
            reject_reasons.append("tiny_mask")
        if mask_quality.area_ratio > cfg.max_component_area_ratio:
            reject_reasons.append("huge_mask")
        if mask_quality.bottom_support_ratio < cfg.min_bottom_support_ratio:
            if is_initializing:
                reject_reasons.append("no_bottom_support")
            else:
                penalty_reasons.append("weak_bottom_support")
        if mask_quality.vertical_extent_ratio < cfg.min_vertical_extent_ratio:
            if has_previous:
                penalty_reasons.append("short_vertical_extent")
            else:
                reject_reasons.append("short_vertical_extent")
        if centerline_quality.zigzag_score > cfg.max_zigzag_score:
            reject_reasons.append("zigzag_component")
        elif cfg.raw_zigzag_as_penalty and raw_quality.zigzag_score > cfg.max_zigzag_score:
            penalty_reasons.append("raw_zigzag_component")
        if fit_residual > cfg.max_fit_residual_norm:
            reject_reasons.append("high_fit_residual")
        if not centerline_quality.has_centerline:
            reject_reasons.append("missing_centerline")
        if "centerline_jump" in centerline_quality.failure_reasons:
            penalty_reasons.append("centerline_jump")

        temporal_score = 1.0
        if has_previous and centerline.shape[0] >= 2:
            temporal_score, temporal_reasons = _temporal_window_score(
                centerline,
                previous,
                cfg,
                lost_count=lost_count,
                path_filter_status=path_filter_status,
            )
            reject_reasons.extend(temporal_reasons)
        elif centerline.shape[0] >= 2:
            if mask_quality.center_bottom_distance_norm > cfg.max_center_bottom_distance_norm_init:
                reject_reasons.append("init_too_far_from_center")

        rail_score = None
        rail_reasons: list[str] = []
        prediction_energy = 0.0
        if rail_predictor is not None and centerline.shape[0] >= 2:
            if rail_prediction_result is not None and hasattr(rail_predictor, "score_candidate_with_prediction"):
                rail_score = rail_predictor.score_candidate_with_prediction(centerline, image_shape, rail_prediction_result)
            else:
                rail_score = rail_predictor.score_candidate(centerline, image_shape)
            if rail_score.prior_available:
                prediction_energy = float(rail_score.prediction_energy)
                rail_reasons = list(rail_score.prediction_reject_reasons)
                reject_reasons.extend(rail_reasons)

        geometry_score = _geometry_score(mask_quality, centerline_quality, cfg, fit_residual, penalty_reasons)
        total_score = float(
            np.clip(
                0.45 * geometry_score
                + 0.25 * centerline_quality.score
                + 0.20 * temporal_score
                + 0.10 * conf,
                0.0,
                1.0,
            )
        )
        if rail_score is not None and rail_score.prior_available:
            total_score = float(np.clip(total_score - float(rail_prior_weight) * prediction_energy, 0.0, 1.0))

        identity_score = None
        identity_reasons: list[str] = []
        if identity_memory is not None and centerline.shape[0] >= 2:
            identity_score = identity_memory.score_candidate(centerline, image_shape)
            if identity_score.memory_available:
                identity_reasons = list(identity_score.identity_reject_reasons)
                total_score = float(
                    np.clip(
                        total_score
                        - float(identity_memory_weight) * float(identity_score.identity_penalty)
                        - float(identity_switch_penalty_weight) * float(identity_score.switch_penalty),
                        0.0,
                        1.0,
                    )
                )
                if identity_reasons:
                    identity_memory.update_switch_candidate(centerline, identity_score)
                    if not identity_memory.allow_switch(identity_score, str(path_filter_status)):
                        reject_reasons.extend(identity_reasons)
                target_reasons = list(getattr(identity_score, "target_reject_reasons", []))
                if target_reasons:
                    total_score = float(
                        np.clip(
                            total_score - float(identity_memory_weight) * float(identity_score.target_penalty),
                            0.0,
                            1.0,
                        )
                    )
                    target_hard_reject = bool(
                        getattr(identity_memory.config, "target_lock_enabled", True)
                        and getattr(identity_memory.config, "target_switch_hard_reject", True)
                        and not getattr(identity_memory.config, "allow_auto_switch", False)
                    )
                    if target_hard_reject:
                        reject_reasons.extend(target_reasons)
            else:
                total_score = _apply_identity_initialization_preference(total_score, centerline, image_shape, identity_memory)

        candidates.append(
            TrackCandidate(
                component_id=component_id,
                mask=component_mask,
                centerline=centerline.astype(np.float32),
                confidence=conf,
                area_ratio=mask_quality.area_ratio,
                bottom_support_ratio=mask_quality.bottom_support_ratio,
                vertical_extent_ratio=mask_quality.vertical_extent_ratio,
                center_bottom_distance_norm=mask_quality.center_bottom_distance_norm,
                zigzag_score=centerline_quality.zigzag_score,
                geometry_score=geometry_score,
                temporal_score=temporal_score,
                total_score=total_score,
                fit_residual_score=fit_residual,
                raw_zigzag_score=raw_quality.zigzag_score,
                prediction_distance_norm=float(getattr(rail_score, "prediction_distance_norm", 0.0)) if rail_score is not None else 0.0,
                bottom_prediction_distance_norm=float(getattr(rail_score, "bottom_prediction_distance_norm", 0.0)) if rail_score is not None else 0.0,
                angle_diff=float(getattr(rail_score, "angle_diff", 0.0)) if rail_score is not None else 0.0,
                curvature_diff_norm=float(getattr(rail_score, "curvature_diff_norm", 0.0)) if rail_score is not None else 0.0,
                prediction_energy=prediction_energy,
                rail_prior_reject_reasons=list(dict.fromkeys(rail_reasons)),
                memory_overlap=float(getattr(identity_score, "memory_overlap", 0.0)) if identity_score is not None else 0.0,
                bottom_memory_overlap=float(getattr(identity_score, "bottom_memory_overlap", 0.0)) if identity_score is not None else 0.0,
                bottom_identity_jump_norm=float(getattr(identity_score, "bottom_identity_jump_norm", 0.0)) if identity_score is not None else 0.0,
                identity_penalty=float(getattr(identity_score, "identity_penalty", 0.0)) if identity_score is not None else 0.0,
                switch_penalty=float(getattr(identity_score, "switch_penalty", 0.0)) if identity_score is not None else 0.0,
                identity_reject_reasons=list(dict.fromkeys(identity_reasons)),
                target_memory_available=bool(getattr(identity_score, "target_memory_available", False)) if identity_score is not None else False,
                target_memory_overlap=float(getattr(identity_score, "target_memory_overlap", 0.0)) if identity_score is not None else 0.0,
                target_bottom_memory_overlap=float(getattr(identity_score, "target_bottom_memory_overlap", 0.0)) if identity_score is not None else 0.0,
                target_bottom_jump_norm=float(getattr(identity_score, "target_bottom_jump_norm", 0.0)) if identity_score is not None else 0.0,
                target_penalty=float(getattr(identity_score, "target_penalty", 0.0)) if identity_score is not None else 0.0,
                target_reject_reasons=list(dict.fromkeys(getattr(identity_score, "target_reject_reasons", []))) if identity_score is not None else [],
                target_relocalization_allowed=bool(getattr(identity_score, "target_relocalization_allowed", True)) if identity_score is not None else True,
                penalty_reasons=list(dict.fromkeys(penalty_reasons)),
                reject_reasons=list(dict.fromkeys(reject_reasons)),
            )
        )

    return candidates


def select_best_candidate(candidates: list[TrackCandidate]) -> TrackCandidate | None:
    """Return the highest-scoring non-rejected candidate."""
    valid = [candidate for candidate in candidates if not candidate.reject_reasons]
    if not valid:
        return None
    return max(valid, key=lambda candidate: candidate.total_score)


def _extract_row_anchor_points(mask, num_rows: int = 48) -> np.ndarray:
    binary = _to_binary_mask(mask)
    if binary.size == 0 or int(binary.sum()) == 0:
        return np.empty((0, 2), dtype=np.float32)
    image_h, _ = binary.shape[:2]
    rows = np.linspace(image_h * 0.97, image_h * 0.08, int(max(2, num_rows)))
    band_radius = max(1, int(round(image_h / max(90, int(num_rows) * 3))))
    points: list[list[float]] = []
    for y_float in rows:
        y = int(np.clip(round(y_float), 0, image_h - 1))
        y0 = max(0, y - band_radius)
        y1 = min(image_h, y + band_radius + 1)
        _, xs = np.where(binary[y0:y1, :] > 0)
        if xs.size:
            points.append([float(np.median(xs)), float(y)])
    if len(points) < 2:
        return np.empty((0, 2), dtype=np.float32)
    return np.asarray(sorted(points, key=lambda item: item[1]), dtype=np.float32)


def _recover_centerline(mask, raw_points: np.ndarray, image_shape, cfg: CandidateSelectorConfig) -> tuple[np.ndarray, float]:
    raw = _sanitize_centerline(raw_points)
    if raw.shape[0] < 2:
        return np.empty((0, 2), dtype=np.float32), 1.0
    if not cfg.use_polyfit_centerline:
        return raw, 0.0

    image_w = max(1.0, float(image_shape[1]))
    filtered = _remove_anchor_outliers(raw, image_w, cfg.polyfit_degree)
    if filtered.shape[0] < max(4, cfg.polyfit_degree + 2):
        filtered = raw
    if filtered.shape[0] < cfg.polyfit_degree + 2:
        return raw, 1.0

    degree = int(np.clip(cfg.polyfit_degree, 1, max(1, filtered.shape[0] - 1)))
    y_values = filtered[:, 1].astype(np.float64)
    x_values = filtered[:, 0].astype(np.float64)
    y_mean = float(np.mean(y_values))
    y_scale = float(np.std(y_values))
    if y_scale < 1e-6:
        return raw, 1.0
    y_norm = (y_values - y_mean) / y_scale
    try:
        coeff = np.polyfit(y_norm, x_values, degree)
    except np.linalg.LinAlgError:
        return raw, 1.0

    fitted_x = np.polyval(coeff, y_norm)
    residual = float(np.mean(np.abs(fitted_x - x_values)) / image_w)
    out_y = np.linspace(float(y_values.min()), float(y_values.max()), 40, dtype=np.float32)
    out_x = np.polyval(coeff, (out_y.astype(np.float64) - y_mean) / y_scale)
    out_x = np.clip(out_x, 0.0, image_w - 1.0).astype(np.float32)
    centerline = np.column_stack([out_x, out_y]).astype(np.float32)
    return centerline, residual


def _remove_anchor_outliers(points: np.ndarray, image_w: float, degree: int) -> np.ndarray:
    pts = _sanitize_centerline(points)
    if pts.shape[0] < max(5, degree + 3):
        return pts
    y = pts[:, 1].astype(np.float64)
    x = pts[:, 0].astype(np.float64)
    y_mean = float(np.mean(y))
    y_scale = float(np.std(y))
    if y_scale < 1e-6:
        return pts
    initial_degree = int(np.clip(degree, 1, max(1, pts.shape[0] - 1)))
    try:
        coeff = np.polyfit((y - y_mean) / y_scale, x, initial_degree)
        residual = np.abs(np.polyval(coeff, (y - y_mean) / y_scale) - x)
    except np.linalg.LinAlgError:
        residual = np.abs(x - np.median(x))
    median = float(np.median(residual))
    mad = float(np.median(np.abs(residual - median)))
    threshold = max(3.5 * mad + median, image_w * 0.06, 6.0)
    keep = residual <= threshold
    if int(np.count_nonzero(keep)) < max(4, degree + 2):
        return pts
    return pts[keep].astype(np.float32)


def _geometry_score(mask_quality, centerline_quality, cfg: CandidateSelectorConfig, fit_residual: float, penalty_reasons: list[str]) -> float:
    area_score = _triangular_score(
        mask_quality.area_ratio,
        low=cfg.min_component_area_ratio,
        ideal_low=0.01,
        ideal_high=0.12,
        high=cfg.max_component_area_ratio,
    )
    bottom_score = float(np.clip(mask_quality.bottom_support_ratio / max(1e-6, cfg.min_bottom_support_ratio * 5.0), 0.0, 1.0))
    vertical_score = float(np.clip(mask_quality.vertical_extent_ratio / 0.70, 0.0, 1.0))
    center_score = float(np.clip(1.0 - mask_quality.center_bottom_distance_norm / cfg.max_center_bottom_distance_norm_init, 0.0, 1.0))
    zigzag_quality = float(np.clip(1.0 - centerline_quality.zigzag_score / max(1e-6, cfg.max_zigzag_score), 0.0, 1.0))
    fit_quality = float(np.clip(1.0 - fit_residual / max(1e-6, cfg.max_fit_residual_norm), 0.0, 1.0))
    penalty = 0.08 * len(set(penalty_reasons))
    score = (
        0.22 * area_score
        + 0.20 * bottom_score
        + 0.18 * vertical_score
        + 0.12 * center_score
        + 0.18 * zigzag_quality
        + 0.10 * fit_quality
        - penalty
    )
    return float(np.clip(score, 0.0, 1.0))


def _apply_identity_initialization_preference(total_score: float, centerline: np.ndarray, image_shape, identity_memory) -> float:
    config = getattr(identity_memory, "config", None)
    if config is None:
        return total_score
    mode = str(getattr(config, "target_init_mode", "bottom_center"))
    if mode == "first_valid":
        return total_score
    image_w = max(1.0, float(image_shape[1]))
    target_x = image_w * 0.5
    if mode == "manual_x" and getattr(config, "manual_init_x", None) is not None:
        target_x = float(config.manual_init_x)
    bottom_x = _bottom_x(centerline)
    if not np.isfinite(bottom_x):
        return total_score
    distance_norm = abs(bottom_x - target_x) / image_w
    return float(np.clip(total_score - distance_norm, 0.0, 1.0))


def _temporal_window_score(
    centerline: np.ndarray,
    previous: np.ndarray,
    cfg: CandidateSelectorConfig,
    lost_count: int,
    path_filter_status: str,
) -> tuple[float, list[str]]:
    reasons: list[str] = []
    status = str(path_filter_status)
    if cfg.disable_search_window_when_lost and status in {"lost", "no_track"}:
        return 1.0, []
    scale = 1.0
    if status in {"suspect", "hold_previous"}:
        scale = cfg.search_window_suspect_scale
    elif status in {"lost", "no_track", "searching", "relocalizing"}:
        scale = cfg.search_window_lost_scale
    allowed_bottom = float((cfg.dynamic_search_bottom_px + max(0, int(lost_count)) * cfg.lost_window_growth_px) * scale)
    allowed_top = float((cfg.dynamic_search_top_px + max(0, int(lost_count)) * cfg.lost_window_growth_px) * scale)

    bottom_y = float(np.max(centerline[:, 1]))
    top_y = float(np.min(centerline[:, 1]))
    candidate_bottom_x = _x_at_y(centerline, bottom_y)
    candidate_top_x = _x_at_y(centerline, top_y)
    previous_bottom_x = _x_at_y(previous, bottom_y)
    previous_top_x = _x_at_y(previous, top_y)

    bottom_diff = abs(candidate_bottom_x - previous_bottom_x)
    top_diff = abs(candidate_top_x - previous_top_x)
    if bottom_diff > allowed_bottom:
        reasons.append("outside_bottom_search_window")
    if top_diff > allowed_top:
        reasons.append("outside_top_search_window")

    bottom_score = float(np.clip(1.0 - bottom_diff / max(1e-6, allowed_bottom), 0.0, 1.0))
    top_score = float(np.clip(1.0 - top_diff / max(1e-6, allowed_top), 0.0, 1.0))
    return float(0.65 * bottom_score + 0.35 * top_score), reasons


def _x_at_y(points: np.ndarray, y_value: float) -> float:
    pts = _sanitize_centerline(points)
    if pts.shape[0] == 0:
        return float("nan")
    unique_y = np.unique(pts[:, 1])
    if unique_y.size == 1:
        return float(np.median(pts[:, 0]))
    xs = np.asarray([np.median(pts[pts[:, 1] == y, 0]) for y in unique_y], dtype=np.float32)
    return float(np.interp(float(y_value), unique_y, xs))


def _bottom_x(points: np.ndarray) -> float:
    pts = _sanitize_centerline(points)
    if pts.shape[0] == 0:
        return float("nan")
    return float(pts[np.argmax(pts[:, 1]), 0])


def _sanitize_centerline(centerline) -> np.ndarray:
    if centerline is None:
        return np.empty((0, 2), dtype=np.float32)
    points = np.asarray(centerline, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float32)
    points = points[np.all(np.isfinite(points), axis=1)]
    if points.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32)
    return points[np.argsort(points[:, 1])].astype(np.float32)


def _to_binary_mask(mask) -> np.ndarray:
    if mask is None:
        return np.zeros((0, 0), dtype=np.uint8)
    array = np.asarray(mask)
    if array.ndim == 3:
        array = np.any(array > 0, axis=2)
    return (array > 0).astype(np.uint8)


def _triangular_score(value: float, low: float, ideal_low: float, ideal_high: float, high: float) -> float:
    value = float(value)
    if value < low or value > high:
        return 0.0
    if ideal_low <= value <= ideal_high:
        return 1.0
    if value < ideal_low:
        return float(np.clip((value - low) / max(1e-6, ideal_low - low), 0.0, 1.0))
    return float(np.clip((high - value) / max(1e-6, high - ideal_high), 0.0, 1.0))
