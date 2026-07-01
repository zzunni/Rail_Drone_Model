"""Temporal centerline tracking for preserving railway track identity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from latrack.centerline import (
    CenterlineCandidate,
    candidate_bottom_x,
    candidate_bottom_reach,
    candidate_zigzag_ratio,
)


@dataclass
class TrackingResult:
    selected: Optional[CenterlineCandidate]
    raw_selected: Optional[CenterlineCandidate]
    predicted_points: Optional[np.ndarray]
    costs: dict[int, float]
    status: str
    frame_index: int
    debug: dict[str, Any]


class TrackIdentityTracker:
    """Select centerline candidates over time with switching resistance."""

    def __init__(
        self,
        image_h: int,
        image_w: int,
        target_x_ratio: float = 0.5,
        alpha: float = 0.65,
        lambda_d: float = 1.2,
        lambda_a: float = 0.5,
        lambda_k: float = 0.25,
        lambda_b: float = 0.25,
        lambda_z: float = 0.20,
        lambda_s: float = 0.45,
        lambda_sw: float = 0.35,
        use_geometry_score: bool = True,
        lambda_geom: float = 0.35,
        switch_margin: float = 0.10,
        max_missing: int = 8,
    ):
        self.image_h = int(image_h)
        self.image_w = int(image_w)
        self.target_x_ratio = float(target_x_ratio)
        self.alpha = float(alpha)
        self.lambda_d = float(lambda_d)
        self.lambda_a = float(lambda_a)
        self.lambda_k = float(lambda_k)
        self.lambda_b = float(lambda_b)
        self.lambda_z = float(lambda_z)
        self.lambda_s = float(lambda_s)
        self.lambda_sw = float(lambda_sw)
        self.use_geometry_score = bool(use_geometry_score)
        self.lambda_geom = float(lambda_geom)
        self.switch_margin = float(switch_margin)
        self.max_missing = int(max_missing)

        self.prev_points: Optional[np.ndarray] = None
        self.prev_prev_points: Optional[np.ndarray] = None
        self.prev_velocity: Optional[np.ndarray] = None
        self.prev_source: str = ""
        self.prev_score: float = 0.0
        self.missing_count: int = 0
        self.initialized: bool = False
        self.lost: bool = False

    def reset(self) -> None:
        """Clear temporal state before starting a new image sequence."""
        self.prev_points = None
        self.prev_prev_points = None
        self.prev_velocity = None
        self.prev_source = ""
        self.prev_score = 0.0
        self.missing_count = 0
        self.initialized = False
        self.lost = False

    def update(
        self,
        candidates: list[CenterlineCandidate],
        frame_index: int,
    ) -> TrackingResult:
        valid_candidates = [candidate for candidate in candidates if _is_valid_candidate(candidate)]
        predicted_points = self.predict_points()

        if not self.initialized or self.lost:
            if valid_candidates:
                selected_index = _initial_candidate_index(
                    valid_candidates,
                    self.image_h,
                    self.image_w,
                    self.target_x_ratio,
                )
                raw_selected = valid_candidates[selected_index]
                selected = self._initialize_from_candidate(raw_selected)
                status = "reinitialized" if self.lost else "initialized"
                return TrackingResult(
                    selected=selected,
                    raw_selected=raw_selected,
                    predicted_points=predicted_points,
                    costs={selected_index: 0.0},
                    status=status,
                    frame_index=frame_index,
                    debug={"selected_index": selected_index, "components": {}},
                )

            return TrackingResult(
                selected=None,
                raw_selected=None,
                predicted_points=predicted_points,
                costs={},
                status="lost",
                frame_index=frame_index,
                debug={"reason": "not_initialized_no_candidates"},
            )

        if not valid_candidates:
            return self._handle_missing(frame_index, predicted_points)

        if predicted_points is None or self.prev_points is None:
            selected_index = _initial_candidate_index(
                valid_candidates,
                self.image_h,
                self.image_w,
                self.target_x_ratio,
            )
            raw_selected = valid_candidates[selected_index]
            selected = self.smooth_selected(raw_selected)
            return TrackingResult(
                selected=selected,
                raw_selected=raw_selected,
                predicted_points=predicted_points,
                costs={selected_index: 0.0},
                status="tracked",
                frame_index=frame_index,
                debug={"selected_index": selected_index, "components": {}},
            )

        costs: dict[int, float] = {}
        component_debug: dict[int, dict[str, float]] = {}
        for index, candidate in enumerate(valid_candidates):
            energy, components = self.compute_candidate_energy(candidate, predicted_points, self.prev_points)
            costs[index] = energy
            component_debug[index] = components

        selected_index = self.apply_hysteresis(valid_candidates, costs, predicted_points)
        raw_selected = valid_candidates[selected_index]
        selected = self.smooth_selected(raw_selected)
        self.missing_count = 0
        self.lost = False

        return TrackingResult(
            selected=selected,
            raw_selected=raw_selected,
            predicted_points=predicted_points,
            costs=costs,
            status="tracked",
            frame_index=frame_index,
            debug={
                "selected_index": selected_index,
                "components": component_debug.get(selected_index, {}),
                "all_components": component_debug,
            },
        )

    def predict_points(self) -> Optional[np.ndarray]:
        if self.prev_points is None:
            return None
        if self.prev_velocity is None:
            return self.prev_points.copy()
        return (self.prev_points + self.prev_velocity).astype(np.float32)

    def compute_candidate_energy(
        self,
        candidate: CenterlineCandidate,
        predicted_points: np.ndarray,
        previous_points: np.ndarray,
    ) -> tuple[float, dict[str, float]]:
        aligned_candidate = align_points_to_reference(candidate.points, predicted_points)
        aligned_previous = align_points_to_reference(previous_points, predicted_points)
        if aligned_candidate.size == 0 or aligned_previous.size == 0:
            return float("inf"), {"invalid": 1.0}

        distance = mean_distance(aligned_candidate, predicted_points) / max(1.0, self.image_w)
        angle = angle_cost(aligned_candidate, predicted_points)
        curvature = curvature_cost(aligned_candidate, predicted_points) / max(1.0, self.image_w)
        bottom = bottom_center_cost(candidate, self.image_w, self.target_x_ratio)
        bottom_reach = candidate_bottom_reach(candidate, self.image_h)
        bottom_reach_penalty = max(0.0, 0.75 - bottom_reach)
        zigzag = max(0.0, candidate_zigzag_ratio(candidate) - 1.0)
        score_reward = float(np.clip(candidate.score, 0.0, 1.0))
        geometry_score = geometry_score_from_candidate(candidate) if self.use_geometry_score else 0.0
        geometry_penalty = 0.20 if candidate_reject_reason(candidate) else 0.0
        switch = switching_penalty(candidate, previous_points, predicted_points, self.image_w)
        if self.prev_source and candidate.source != self.prev_source:
            switch += 0.20
        source_penalty = source_prior_penalty(candidate.source)

        total = (
            self.lambda_d * distance
            + self.lambda_a * angle
            + self.lambda_k * curvature
            + self.lambda_b * bottom
            + 0.35 * bottom_reach_penalty
            + self.lambda_z * zigzag
            - self.lambda_s * score_reward
            - self.lambda_geom * geometry_score
            + geometry_penalty
            + self.lambda_sw * switch
            + source_penalty
        )
        components = {
            "distance_cost": float(distance),
            "angle_cost": float(angle),
            "curvature_cost": float(curvature),
            "bottom_cost": float(bottom),
            "bottom_reach": float(bottom_reach),
            "bottom_reach_penalty": float(bottom_reach_penalty),
            "zigzag_cost": float(zigzag),
            "score_reward": float(score_reward),
            "geometry_score": float(geometry_score),
            "geometry_penalty": float(geometry_penalty),
            "switching_penalty": float(switch),
            "source_penalty": float(source_penalty),
            "energy": float(total),
        }
        return float(total), components

    def apply_hysteresis(
        self,
        candidates: list[CenterlineCandidate],
        costs: dict[int, float],
        predicted_points: np.ndarray,
    ) -> int:
        if not costs:
            return 0

        best_index = min(costs, key=costs.get)
        continuity_index = min(
            range(len(candidates)),
            key=lambda index: mean_distance(
                align_points_to_reference(candidates[index].points, predicted_points),
                predicted_points,
            ),
        )

        best_cost = costs[best_index]
        continuity_cost = costs.get(continuity_index, float("inf"))
        if best_index != continuity_index and (continuity_cost - best_cost) <= self.switch_margin:
            return continuity_index
        return best_index

    def smooth_selected(
        self,
        selected: CenterlineCandidate,
    ) -> CenterlineCandidate:
        points = _sanitize_points(selected.points)
        if points.size == 0:
            return selected

        if self.prev_points is not None:
            aligned = align_points_to_reference(points, self.prev_points)
            smoothed_points = self.alpha * self.prev_points + (1.0 - self.alpha) * aligned
        else:
            smoothed_points = points.astype(np.float32)

        smoothed = CenterlineCandidate(
            points=smoothed_points.astype(np.float32),
            widths=_align_widths(selected.widths, points, smoothed_points),
            score=selected.score,
            source=selected.source,
            metadata=dict(getattr(selected, "metadata", {}) or {}),
        )
        self._update_state(smoothed)
        self.prev_source = selected.source
        self.prev_score = float(selected.score)
        return smoothed

    def _initialize_from_candidate(self, candidate: CenterlineCandidate) -> CenterlineCandidate:
        points = _sanitize_points(candidate.points)
        initialized = CenterlineCandidate(
            points=points.astype(np.float32),
            widths=_align_widths(candidate.widths, candidate.points, points),
            score=candidate.score,
            source=candidate.source,
            metadata=dict(getattr(candidate, "metadata", {}) or {}),
        )
        self.prev_points = initialized.points.copy()
        self.prev_prev_points = None
        self.prev_velocity = np.zeros_like(initialized.points, dtype=np.float32)
        self.prev_source = candidate.source
        self.prev_score = float(candidate.score)
        self.missing_count = 0
        self.initialized = True
        self.lost = False
        return initialized

    def _handle_missing(
        self,
        frame_index: int,
        predicted_points: Optional[np.ndarray],
    ) -> TrackingResult:
        self.missing_count += 1
        if predicted_points is not None and self.missing_count <= self.max_missing:
            predicted = CenterlineCandidate(
                points=predicted_points.astype(np.float32),
                widths=np.ones((predicted_points.shape[0],), dtype=np.float32),
                score=max(0.0, self.prev_score * 0.8),
                source="prediction",
                metadata={"source": "temporal_prediction"},
            )
            self._update_state(predicted)
            return TrackingResult(
                selected=predicted,
                raw_selected=None,
                predicted_points=predicted_points,
                costs={},
                status="missing",
                frame_index=frame_index,
                debug={"missing_count": self.missing_count},
            )

        self.lost = True
        return TrackingResult(
            selected=None,
            raw_selected=None,
            predicted_points=predicted_points,
            costs={},
            status="lost",
            frame_index=frame_index,
            debug={"missing_count": self.missing_count},
        )

    def _update_state(self, selected: CenterlineCandidate) -> None:
        if self.prev_points is not None:
            aligned_previous = align_points_to_reference(self.prev_points, selected.points)
            self.prev_prev_points = aligned_previous.astype(np.float32)
            self.prev_velocity = (selected.points - aligned_previous).astype(np.float32)
        else:
            self.prev_prev_points = None
            self.prev_velocity = np.zeros_like(selected.points, dtype=np.float32)
        self.prev_points = selected.points.astype(np.float32)


def align_points_to_reference(points: np.ndarray, ref_points: np.ndarray) -> np.ndarray:
    """Interpolate points to reference y locations."""
    points = _sanitize_points(points)
    ref = _sanitize_points(ref_points)
    if points.shape[0] == 0 or ref.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32)

    unique = _unique_by_y(points)
    if unique.shape[0] < 2:
        x = np.full((ref.shape[0],), float(unique[0, 0]), dtype=np.float32)
    else:
        x = np.interp(ref[:, 1], unique[:, 1], unique[:, 0]).astype(np.float32)
    return np.column_stack([x, ref[:, 1]]).astype(np.float32)


def mean_distance(points_a: np.ndarray, points_b: np.ndarray) -> float:
    a = _sanitize_points(points_a)
    b = _sanitize_points(points_b)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return float("inf")
    if a.shape[0] != b.shape[0]:
        a = align_points_to_reference(a, b)
    return float(np.linalg.norm(a - b, axis=1).mean())


def angle_cost(points_a: np.ndarray, points_b: np.ndarray) -> float:
    a = _sanitize_points(points_a)
    b = _sanitize_points(points_b)
    if a.shape[0] < 2 or b.shape[0] < 2:
        return 1.0
    va = a[-1] - a[0]
    vb = b[-1] - b[0]
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb) + 1e-6)
    cosine = abs(float(np.dot(va, vb)) / denom)
    return float(np.clip(1.0 - cosine, 0.0, 1.0))


def curvature_profile(points: np.ndarray) -> np.ndarray:
    pts = _sanitize_points(points)
    if pts.shape[0] < 3:
        return np.zeros((pts.shape[0],), dtype=np.float32)
    second = pts[:-2] - 2.0 * pts[1:-1] + pts[2:]
    profile = np.linalg.norm(second, axis=1)
    return profile.astype(np.float32)


def curvature_cost(points_a: np.ndarray, points_b: np.ndarray) -> float:
    a = _sanitize_points(points_a)
    b = _sanitize_points(points_b)
    if a.shape[0] < 3 or b.shape[0] < 3:
        return 0.0
    if a.shape[0] != b.shape[0]:
        a = align_points_to_reference(a, b)
    ka = curvature_profile(a)
    kb = curvature_profile(b)
    count = min(ka.shape[0], kb.shape[0])
    if count == 0:
        return 0.0
    return float(np.mean(np.abs(ka[:count] - kb[:count])))


def bottom_center_cost(
    candidate: CenterlineCandidate,
    image_w: int,
    target_x_ratio: float,
) -> float:
    if image_w <= 0:
        return 1.0
    try:
        x_bottom = candidate_bottom_x(candidate)
    except Exception:
        return 1.0
    return float(np.clip(abs(x_bottom - target_x_ratio * image_w) / image_w, 0.0, 1.0))


def switching_penalty(
    candidate: CenterlineCandidate,
    previous_points: np.ndarray,
    predicted_points: np.ndarray,
    image_w: int,
) -> float:
    aligned_candidate = align_points_to_reference(candidate.points, predicted_points)
    if aligned_candidate.size == 0:
        return 1.0
    pred_dist = mean_distance(aligned_candidate, predicted_points) / max(1.0, image_w)
    prev_dist = mean_distance(align_points_to_reference(candidate.points, previous_points), previous_points)
    prev_dist = prev_dist / max(1.0, image_w)
    bottom_jump = 0.0
    if previous_points is not None and len(previous_points) > 0:
        try:
            previous_bottom_x = float(previous_points[np.argmax(previous_points[:, 1]), 0])
            bottom_jump = abs(candidate_bottom_x(candidate) - previous_bottom_x) / max(1.0, image_w)
        except Exception:
            bottom_jump = 0.0
    return float(np.clip(0.45 * pred_dist + 0.35 * prev_dist + 0.20 * bottom_jump, 0.0, 2.0))


def source_prior_penalty(source: str) -> float:
    """Penalty for candidate sources, favoring navigation midlines over components."""
    normalized = str(source).replace("_geom_refined", "")
    penalties = {
        "row_anchor_primary_midline": 0.0,
        "row_anchor_alt_midline": 0.05,
        "row_segment_component": 0.05,
        "rail_pair_midline": 0.10,
        "corridor_edges": 0.10,
        "component_line": 0.40,
        "prediction": 0.0,
    }
    return float(penalties.get(normalized, 0.20))


def geometry_score_from_candidate(candidate: CenterlineCandidate) -> float:
    metadata = getattr(candidate, "metadata", {}) or {}
    value = metadata.get("geometry_score", metadata.get("physical_score", None))
    if value is None:
        return 0.0
    try:
        return float(np.clip(float(value), 0.0, 1.0))
    except (TypeError, ValueError):
        return 0.0


def candidate_reject_reason(candidate: CenterlineCandidate) -> str:
    metadata = getattr(candidate, "metadata", {}) or {}
    return str(metadata.get("reject_reason", "") or "")


def _initial_candidate_index(
    candidates: list[CenterlineCandidate],
    image_h: int,
    image_w: int,
    target_x_ratio: float,
) -> int:
    if not candidates:
        return 0
    return min(
        range(len(candidates)),
        key=lambda index: (
            source_prior_penalty(candidates[index].source),
            max(0.0, 0.75 - candidate_bottom_reach(candidates[index], image_h)),
            -float(candidates[index].score),
            bottom_center_cost(candidates[index], image_w, target_x_ratio),
        ),
    )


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
    unique_points = [(float(np.median(pts[pts[:, 1] == y, 0])), float(y)) for y in unique_y]
    return np.asarray(unique_points, dtype=np.float32)


def _align_widths(widths: np.ndarray, source_points: np.ndarray, target_points: np.ndarray) -> np.ndarray:
    widths = np.asarray(widths, dtype=np.float32)
    source = _sanitize_points(source_points)
    target = _sanitize_points(target_points)
    if target.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)
    if widths.shape[0] != source.shape[0] or source.shape[0] == 0:
        value = float(np.nanmedian(widths)) if widths.size else 1.0
        if not np.isfinite(value):
            value = 1.0
        return np.full((target.shape[0],), value, dtype=np.float32)
    unique_source = _unique_by_y(source)
    if unique_source.shape[0] != source.shape[0]:
        return np.full((target.shape[0],), float(np.nanmedian(widths)), dtype=np.float32)
    if unique_source.shape[0] == 1:
        return np.full((target.shape[0],), float(widths[0]), dtype=np.float32)
    order = np.argsort(source[:, 1])
    return np.interp(target[:, 1], source[order, 1], widths[order]).astype(np.float32)


def _is_valid_candidate(candidate: CenterlineCandidate) -> bool:
    points = _sanitize_points(candidate.points)
    return points.shape[0] >= 4
