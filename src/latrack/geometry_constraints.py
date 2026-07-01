"""Railway geometry constraints for predicted-mask centerline refinement."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:  # pragma: no cover - optional acceleration/smoothing path.
    from scipy.signal import savgol_filter
except Exception:  # pragma: no cover - scipy may be unavailable.
    savgol_filter = None


@dataclass
class GeometryScores:
    length: float
    y_coverage: float
    bottom_reach: float
    bottom_center_error: float
    mask_support: float
    zigzag_ratio: float
    max_lateral_jump: float
    mean_abs_curvature: float
    max_abs_curvature: float
    mean_abs_jerk: float
    direction_change_count: int
    physical_score: float
    reject_reason: str = ""


@dataclass
class TrackComponent:
    component_id: int
    mask: np.ndarray
    area: int
    bbox: tuple[int, int, int, int]
    bottom_reach: float
    bottom_x_center: float
    straddles_target: bool
    score: float


def resample_centerline_by_y(
    points: np.ndarray,
    num_samples: int = 60,
    y_min: float | None = None,
    y_max: float | None = None,
) -> np.ndarray:
    """Clean centerline points and resample x as a function of y."""
    pts = _clean_points(points)
    if pts.shape[0] < 2:
        return pts

    unique_y = np.unique(pts[:, 1])
    if unique_y.size < 2:
        return pts

    xs = np.asarray([np.mean(pts[pts[:, 1] == y, 0]) for y in unique_y], dtype=np.float32)
    ys = unique_y.astype(np.float32)

    start_y = float(ys[0] if y_min is None else y_min)
    end_y = float(ys[-1] if y_max is None else y_max)
    if not np.isfinite(start_y) or not np.isfinite(end_y) or end_y <= start_y:
        return np.column_stack([xs, ys]).astype(np.float32)

    count = max(2, int(num_samples))
    out_y = np.linspace(start_y, end_y, count, dtype=np.float32)
    out_y = np.clip(out_y, float(ys[0]), float(ys[-1]))
    out_x = np.interp(out_y, ys, xs).astype(np.float32)
    return np.column_stack([out_x, out_y]).astype(np.float32)


def smooth_centerline_geometry(
    points: np.ndarray,
    window: int = 9,
    polyorder: int = 2,
    strength: float = 0.7,
) -> np.ndarray:
    """Smooth lateral centerline motion while preserving y anchors."""
    resampled = resample_centerline_by_y(points)
    if resampled.shape[0] < 4:
        return resampled

    x_original = resampled[:, 0].astype(np.float32)
    n = x_original.shape[0]
    win = int(max(3, window))
    if win % 2 == 0:
        win += 1
    win = min(win, n if n % 2 == 1 else n - 1)

    if savgol_filter is not None and win > polyorder + 1:
        try:
            x_smooth = savgol_filter(x_original, window_length=win, polyorder=min(polyorder, win - 1)).astype(np.float32)
        except Exception:
            x_smooth = _moving_average(x_original, win)
    else:
        x_smooth = _moving_average(x_original, win)

    blend = float(np.clip(strength, 0.0, 1.0))
    x_refined = blend * x_smooth + (1.0 - blend) * x_original
    return np.column_stack([x_refined, resampled[:, 1]]).astype(np.float32)


def fit_polynomial_centerline(
    points: np.ndarray,
    degree: int = 2,
    num_samples: int = 60,
) -> np.ndarray:
    """Fit x(y) with a low-order polynomial and resample it."""
    pts = resample_centerline_by_y(points, num_samples=num_samples)
    if pts.shape[0] < max(3, degree + 1):
        return pts
    try:
        coeffs = np.polyfit(pts[:, 1], pts[:, 0], deg=min(int(degree), pts.shape[0] - 1))
        y = np.linspace(float(pts[:, 1].min()), float(pts[:, 1].max()), int(num_samples), dtype=np.float32)
        x = np.polyval(coeffs, y).astype(np.float32)
        return np.column_stack([x, y]).astype(np.float32)
    except Exception:
        return pts


def compute_lateral_derivatives(points: np.ndarray) -> dict:
    """Compute dx/dy, d2x/dy2, and d3x/dy3 for x(y)."""
    pts = resample_centerline_by_y(points)
    if pts.shape[0] < 2:
        empty = np.empty((0,), dtype=np.float32)
        return {"dx_dy": empty, "d2x_dy2": empty, "d3x_dy3": empty}

    y = pts[:, 1].astype(np.float32)
    x = pts[:, 0].astype(np.float32)
    if pts.shape[0] < 3 or float(np.max(y) - np.min(y)) < 1e-6:
        dx = np.gradient(x).astype(np.float32)
        return {"dx_dy": dx, "d2x_dy2": np.zeros_like(dx), "d3x_dy3": np.zeros_like(dx)}

    dx = np.gradient(x, y).astype(np.float32)
    d2 = np.gradient(dx, y).astype(np.float32)
    d3 = np.gradient(d2, y).astype(np.float32)
    return {"dx_dy": dx, "d2x_dy2": d2, "d3x_dy3": d3}


def centerline_lateral_jump_score(points: np.ndarray, image_w: int) -> float:
    """Return the largest adjacent lateral jump normalized by image width."""
    pts = resample_centerline_by_y(points)
    if pts.shape[0] < 2 or image_w <= 0:
        return 0.0
    return float(np.max(np.abs(np.diff(pts[:, 0]))) / max(1.0, float(image_w)))


def direction_change_count(points: np.ndarray, min_delta: float = 1e-3) -> int:
    """Count sign flips in lateral slope after suppressing tiny derivatives."""
    deriv = compute_lateral_derivatives(points)["dx_dy"]
    if deriv.size < 2:
        return 0
    significant = deriv[np.abs(deriv) > float(min_delta)]
    if significant.size < 2:
        return 0
    signs = np.sign(significant)
    return int(np.sum(signs[1:] != signs[:-1]))


def curvature_and_jerk_scores(
    points: np.ndarray,
    image_w: int,
    image_h: int,
) -> tuple[float, float, float]:
    """Return normalized mean/max curvature and mean jerk."""
    pts = resample_centerline_by_y(points)
    if pts.shape[0] < 4 or image_w <= 0 or image_h <= 0:
        return 0.0, 0.0, 0.0

    norm = pts.copy().astype(np.float32)
    norm[:, 0] /= max(1.0, float(image_w))
    norm[:, 1] /= max(1.0, float(image_h))
    deriv = compute_lateral_derivatives(norm)
    curvature = np.abs(deriv["d2x_dy2"])
    jerk = np.abs(deriv["d3x_dy3"])
    curvature = curvature[np.isfinite(curvature)]
    jerk = jerk[np.isfinite(jerk)]
    if curvature.size == 0:
        curvature = np.asarray([0.0], dtype=np.float32)
    if jerk.size == 0:
        jerk = np.asarray([0.0], dtype=np.float32)
    return float(np.mean(curvature)), float(np.max(curvature)), float(np.mean(jerk))


def mask_support_ratio(
    points: np.ndarray,
    mask: np.ndarray,
    radius: int = 5,
) -> float:
    """Measure how many centerline points lie on or near foreground mask pixels."""
    pts = _clean_points(points)
    if pts.shape[0] == 0 or mask is None:
        return 0.0
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if radius > 0:
        size = int(radius) * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        binary = cv2.dilate(binary, kernel)
    h, w = binary.shape[:2]
    xy = np.rint(pts).astype(np.int32)
    valid = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    if not np.any(valid):
        return 0.0
    inside = binary[xy[valid, 1], xy[valid, 0]] > 0
    return float(np.mean(inside))


def corridor_band_mask_from_centerline(
    points: np.ndarray,
    image_h: int,
    image_w: int,
    width_px: int = 40,
) -> np.ndarray:
    """Rasterize a centerline-centered corridor band."""
    band = np.zeros((int(image_h), int(image_w)), dtype=np.uint8)
    pts = _clean_points(points)
    if pts.shape[0] < 2:
        return band
    thickness = max(1, int(width_px))
    int_points = np.rint(pts).astype(np.int32)
    for p1, p2 in zip(int_points[:-1], int_points[1:]):
        cv2.line(band, tuple(p1), tuple(p2), 1, thickness, cv2.LINE_AA)
    return (band > 0).astype(np.uint8)


def corridor_mask_iou(
    points: np.ndarray,
    mask: np.ndarray,
    width_px: int = 40,
) -> float:
    """IoU between a centerline band and a predicted foreground mask."""
    if mask is None:
        return 0.0
    binary = (np.asarray(mask) > 0)
    band = corridor_band_mask_from_centerline(points, binary.shape[0], binary.shape[1], width_px=width_px) > 0
    union = np.logical_or(binary, band).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(binary, band).sum() / union)


def cleanup_binary_mask(
    mask: np.ndarray,
    close_kernel: int = 7,
    open_kernel: int = 3,
    min_area: int = 200,
) -> np.ndarray:
    """Convert to binary, close gaps, remove specks, and drop tiny components."""
    if mask is None:
        return np.zeros((0, 0), dtype=np.uint8)
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if binary.size == 0:
        return binary
    if close_kernel > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(close_kernel), int(close_kernel)))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    if open_kernel > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(open_kernel), int(open_kernel)))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary, dtype=np.uint8)
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area >= int(min_area):
            cleaned[labels == label_id] = 1
    return cleaned


def extract_track_components(
    mask: np.ndarray,
    image_w: int,
    image_h: int,
    target_x_ratio: float = 0.5,
    min_area: int = 300,
    bottom_roi_ratio: float = 0.65,
    straddle_tolerance_ratio: float = 0.04,
) -> list[TrackComponent]:
    """Rank connected mask components as possible ego-track corridor proposals."""
    cleaned = cleanup_binary_mask(mask, min_area=min_area)
    if cleaned.size == 0:
        return []
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    x_target = float(target_x_ratio) * float(image_w)
    tolerance = float(straddle_tolerance_ratio) * float(image_w)
    bottom_y = int(np.clip(round(float(bottom_roi_ratio) * image_h), 0, max(0, image_h - 1)))

    components: list[TrackComponent] = []
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < int(min_area):
            continue
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        component_mask = (labels == label_id).astype(np.uint8)
        ys, xs = np.where(component_mask > 0)
        if ys.size == 0:
            continue

        bottom_reach = float(np.clip(float(np.max(ys)) / max(1.0, float(image_h)), 0.0, 1.0))
        bottom_roi = component_mask[bottom_y:, :]
        roi_ys, roi_xs = np.where(bottom_roi > 0)
        if roi_xs.size:
            left = float(np.min(roi_xs))
            right = float(np.max(roi_xs))
            bottom_x_center = float(np.mean(roi_xs))
        else:
            left = float(np.min(xs))
            right = float(np.max(xs))
            bottom_x_center = float(np.mean(xs))
        straddles = bool((left - tolerance) <= x_target <= (right + tolerance))

        straddle_score = 1.0 if straddles else 0.0
        center_score = 1.0 - min(1.0, abs(bottom_x_center - x_target) / max(1.0, 0.5 * image_w))
        bottom_score = bottom_reach
        area_score = min(1.0, area / max(1.0, 0.15 * image_w * image_h))
        score = float(
            np.clip(
                0.40 * straddle_score
                + 0.25 * center_score
                + 0.20 * bottom_score
                + 0.15 * area_score,
                0.0,
                1.0,
            )
        )
        components.append(
            TrackComponent(
                component_id=int(label_id),
                mask=component_mask,
                area=area,
                bbox=(x, y, w, h),
                bottom_reach=bottom_reach,
                bottom_x_center=bottom_x_center,
                straddles_target=straddles,
                score=score,
            )
        )

    return sorted(components, key=lambda item: item.score, reverse=True)


def select_ego_component_mask(
    mask: np.ndarray,
    image_w: int,
    image_h: int,
    target_x_ratio: float = 0.5,
    previous_points: np.ndarray | None = None,
    max_components: int = 3,
) -> tuple[np.ndarray, list[TrackComponent]]:
    """Select a single ego-track component, optionally biased by temporal support."""
    cleaned = cleanup_binary_mask(mask)
    components = extract_track_components(cleaned, image_w, image_h, target_x_ratio=target_x_ratio)
    if not components:
        return cleaned, []

    if previous_points is not None:
        adjusted = []
        for component in components:
            support = mask_support_ratio(previous_points, component.mask, radius=8)
            component.score = float(np.clip(0.75 * component.score + 0.25 * support, 0.0, 1.0))
            adjusted.append(component)
        components = sorted(adjusted, key=lambda item: item.score, reverse=True)

    selected = components[0].mask.astype(np.uint8)
    return selected, components[: max(1, int(max_components))]


def row_segment_centerline_from_mask(
    mask: np.ndarray,
    image_w: int,
    image_h: int,
    target_x_ratio: float = 0.5,
    num_rows: int = 60,
    y_min_ratio: float = 0.15,
    y_max_ratio: float = 0.98,
    min_segment_width: int = 5,
) -> np.ndarray | None:
    """Extract a corridor centerline by choosing one foreground segment per row."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if binary.size == 0:
        return None
    x_target = float(target_x_ratio) * float(image_w)
    y0 = int(np.clip(round(y_min_ratio * image_h), 0, max(0, image_h - 1)))
    y1 = int(np.clip(round(y_max_ratio * image_h), 0, max(0, image_h - 1)))
    if y1 <= y0:
        return None

    rows = np.unique(np.rint(np.linspace(y0, y1, max(2, int(num_rows)))).astype(np.int32))
    points: list[tuple[float, float]] = []
    prev_center: float | None = None
    for y in rows:
        xs = np.flatnonzero(binary[int(y)] > 0)
        segments = _split_row_segments(xs)
        options = []
        for segment in segments:
            left = float(segment[0])
            right = float(segment[-1])
            width = right - left + 1.0
            if width < float(min_segment_width):
                continue
            center = 0.5 * (left + right)
            straddle_penalty = 0.0 if left <= x_target <= right else 1.0
            continuity = 0.0 if prev_center is None else abs(center - prev_center) / max(1.0, image_w)
            target_dist = abs(center - x_target) / max(1.0, image_w)
            cost = 0.60 * straddle_penalty + 0.25 * target_dist + 0.15 * continuity
            options.append((cost, center))
        if not options:
            continue
        _, center = min(options, key=lambda item: item[0])
        points.append((float(center), float(y)))
        prev_center = float(center)

    if len(points) < max(6, int(num_rows * 0.20)):
        return None
    return resample_centerline_by_y(np.asarray(points, dtype=np.float32), num_samples=num_rows)


def score_physical_plausibility(
    points: np.ndarray,
    mask: np.ndarray,
    image_w: int,
    image_h: int,
    target_x_ratio: float = 0.5,
) -> GeometryScores:
    """Score whether a centerline is physically plausible for rail navigation."""
    pts = resample_centerline_by_y(points)
    if pts.shape[0] < 2 or image_w <= 0 or image_h <= 0:
        return GeometryScores(0.0, 0.0, 0.0, 1.0, 0.0, float("inf"), 1.0, 0.0, 0.0, 0.0, 0, 0.0, "too_few_points")

    deltas = np.diff(pts, axis=0)
    length = float(np.linalg.norm(deltas, axis=1).sum())
    straight = float(np.linalg.norm(pts[-1] - pts[0]))
    zigzag_ratio = float(length / max(1e-6, straight))
    y_coverage = float(np.clip((np.max(pts[:, 1]) - np.min(pts[:, 1])) / max(1.0, image_h), 0.0, 1.0))
    bottom_idx = int(np.argmax(pts[:, 1]))
    bottom_reach = float(np.clip(pts[bottom_idx, 1] / max(1.0, image_h), 0.0, 1.0))
    bottom_center_error = float(abs(pts[bottom_idx, 0] - target_x_ratio * image_w) / max(1.0, image_w))
    support = mask_support_ratio(pts, mask)
    jump = centerline_lateral_jump_score(pts, image_w)
    mean_curv, max_curv, mean_jerk = curvature_and_jerk_scores(pts, image_w, image_h)
    dir_changes = direction_change_count(pts, min_delta=1e-3)

    min_y_coverage = 0.25
    min_bottom_reach = 0.70
    min_mask_support = 0.60
    max_zigzag_ratio = 1.80
    max_lateral_jump = 0.14
    max_abs_curvature = 0.080
    mean_abs_jerk_max = 0.050
    max_direction_changes = 3

    y_coverage_score = min(1.0, y_coverage / min_y_coverage)
    bottom_reach_score = min(1.0, bottom_reach / min_bottom_reach)
    smoothness_score = 1.0 / max(1.0, zigzag_ratio)
    jump_score = 1.0 - min(1.0, jump / max_lateral_jump)
    curvature_score = 1.0 - min(1.0, max_curv / max_abs_curvature)
    direction_score = 1.0 - min(1.0, dir_changes / max(1, max_direction_changes))
    bottom_center_score = 1.0 - min(1.0, bottom_center_error / 0.5)
    physical_score = float(
        np.clip(
            0.18 * y_coverage_score
            + 0.18 * bottom_reach_score
            + 0.18 * support
            + 0.14 * smoothness_score
            + 0.12 * jump_score
            + 0.10 * curvature_score
            + 0.05 * direction_score
            + 0.05 * bottom_center_score,
            0.0,
            1.0,
        )
    )

    reasons = []
    if y_coverage < min_y_coverage:
        reasons.append("low_y_coverage")
    if bottom_reach < min_bottom_reach:
        reasons.append("low_bottom_reach")
    if support < min_mask_support:
        reasons.append("low_mask_support")
    if zigzag_ratio > max_zigzag_ratio:
        reasons.append("zigzag")
    if jump > max_lateral_jump:
        reasons.append("lateral_jump")
    if max_curv > max_abs_curvature:
        reasons.append("high_curvature")
    if mean_jerk > mean_abs_jerk_max:
        reasons.append("high_jerk")
    if dir_changes > max_direction_changes:
        reasons.append("direction_changes")

    return GeometryScores(
        length=length,
        y_coverage=y_coverage,
        bottom_reach=bottom_reach,
        bottom_center_error=bottom_center_error,
        mask_support=support,
        zigzag_ratio=zigzag_ratio,
        max_lateral_jump=jump,
        mean_abs_curvature=mean_curv,
        max_abs_curvature=max_curv,
        mean_abs_jerk=mean_jerk,
        direction_change_count=dir_changes,
        physical_score=physical_score,
        reject_reason=";".join(reasons),
    )


def refine_candidate_geometry(
    candidate,
    mask: np.ndarray,
    image_w: int,
    image_h: int,
    target_x_ratio: float = 0.5,
    smoothing_strength: float = 0.75,
):
    """Smooth and rescore a CenterlineCandidate using railway geometry priors."""
    raw_points = resample_centerline_by_y(getattr(candidate, "points", np.empty((0, 2), dtype=np.float32)))
    before = score_physical_plausibility(raw_points, mask, image_w, image_h, target_x_ratio)
    smoothed = smooth_centerline_geometry(raw_points, strength=smoothing_strength)
    after = score_physical_plausibility(smoothed, mask, image_w, image_h, target_x_ratio)
    chosen_points = smoothed if after.physical_score >= before.physical_score else raw_points
    chosen = after if after.physical_score >= before.physical_score else before
    widths = _align_widths(getattr(candidate, "widths", np.ones((0,), dtype=np.float32)), getattr(candidate, "points", raw_points), chosen_points)
    original_score = float(np.clip(getattr(candidate, "score", 0.0), 0.0, 1.0))
    score = float(np.clip(0.55 * original_score + 0.45 * chosen.physical_score, 0.0, 1.0))
    metadata = dict(getattr(candidate, "metadata", {}) or {})
    metadata.update(
        {
            "physical_score": chosen.physical_score,
            "geometry_score": chosen.physical_score,
            "reject_reason": chosen.reject_reason,
            "mask_support": chosen.mask_support,
            "zigzag_ratio": chosen.zigzag_ratio,
            "max_lateral_jump": chosen.max_lateral_jump,
            "mean_abs_curvature": chosen.mean_abs_curvature,
            "max_abs_curvature": chosen.max_abs_curvature,
            "mean_abs_jerk": chosen.mean_abs_jerk,
            "direction_change_count": chosen.direction_change_count,
            "physical_score_before": before.physical_score,
            "physical_score_after": after.physical_score,
        }
    )
    source = f"{getattr(candidate, 'source', 'candidate')}_geom_refined"
    return _clone_candidate(candidate, chosen_points, widths, score, source, metadata)


def filter_and_refine_candidates_geometry(
    candidates: list,
    mask: np.ndarray,
    image_w: int,
    image_h: int,
    target_x_ratio: float = 0.5,
    max_candidates: int = 5,
    allow_fallback: bool = True,
) -> list:
    """Refine, reject invalid geometry, and rank candidates by combined score."""
    refined = []
    rejected = []
    for candidate in candidates:
        refined_candidate = refine_candidate_geometry(candidate, mask, image_w, image_h, target_x_ratio)
        metadata = getattr(refined_candidate, "metadata", {}) or {}
        physical_score = float(metadata.get("physical_score", 0.0))
        reject_reason = str(metadata.get("reject_reason", ""))
        original_score = float(np.clip(getattr(candidate, "score", 0.0), 0.0, 1.0))
        combined_score = float(np.clip(0.55 * original_score + 0.45 * physical_score, 0.0, 1.0))
        refined_candidate.score = combined_score
        if reject_reason:
            rejected.append(refined_candidate)
        else:
            refined.append(refined_candidate)

    selected = refined
    if not selected and allow_fallback:
        selected = sorted(rejected, key=lambda item: item.score, reverse=True)[:1]
    selected = sorted(selected, key=lambda item: item.score, reverse=True)
    return selected[: max(1, int(max_candidates))]


def _clean_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float32)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    return pts[np.argsort(pts[:, 1])].astype(np.float32)


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0:
        return values.astype(np.float32)
    win = max(1, int(window))
    if win <= 1:
        return values.astype(np.float32)
    pad = win // 2
    padded = np.pad(values.astype(np.float32), (pad, pad), mode="edge")
    kernel = np.ones((win,), dtype=np.float32) / float(win)
    return np.convolve(padded, kernel, mode="valid")[: values.shape[0]].astype(np.float32)


def _split_row_segments(xs: np.ndarray, gap_thr: int = 8) -> list[np.ndarray]:
    xs = np.sort(np.asarray(xs, dtype=np.int32))
    if xs.size == 0:
        return []
    gaps = np.flatnonzero(np.diff(xs) > int(gap_thr)) + 1
    return [segment for segment in np.split(xs, gaps) if segment.size > 0]


def _align_widths(widths: np.ndarray, source_points: np.ndarray, target_points: np.ndarray) -> np.ndarray:
    target = _clean_points(target_points)
    source = _clean_points(source_points)
    values = np.asarray(widths, dtype=np.float32)
    if target.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)
    if values.shape[0] != source.shape[0] or source.shape[0] < 2:
        fill = float(np.nanmedian(values)) if values.size else 1.0
        if not np.isfinite(fill):
            fill = 1.0
        return np.full((target.shape[0],), fill, dtype=np.float32)
    order = np.argsort(source[:, 1])
    return np.interp(target[:, 1], source[order, 1], values[order]).astype(np.float32)


def _clone_candidate(candidate, points, widths, score, source, metadata):
    try:
        return candidate.__class__(
            points=points.astype(np.float32),
            widths=widths.astype(np.float32),
            score=float(score),
            source=str(source),
            metadata=metadata,
        )
    except TypeError:
        cloned = candidate.__class__(
            points.astype(np.float32),
            widths.astype(np.float32),
            float(score),
            str(source),
        )
        try:
            setattr(cloned, "metadata", metadata)
        except Exception:
            pass
        return cloned


__all__ = [
    "GeometryScores",
    "TrackComponent",
    "Path",
    "resample_centerline_by_y",
    "smooth_centerline_geometry",
    "fit_polynomial_centerline",
    "compute_lateral_derivatives",
    "centerline_lateral_jump_score",
    "direction_change_count",
    "curvature_and_jerk_scores",
    "mask_support_ratio",
    "corridor_band_mask_from_centerline",
    "corridor_mask_iou",
    "cleanup_binary_mask",
    "extract_track_components",
    "select_ego_component_mask",
    "row_segment_centerline_from_mask",
    "score_physical_plausibility",
    "refine_candidate_geometry",
    "filter_and_refine_candidates_geometry",
]
