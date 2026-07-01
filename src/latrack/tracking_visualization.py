"""Visualization helpers for temporal centerline tracking previews."""

from __future__ import annotations

import cv2
import numpy as np

from latrack.centerline import CenterlineCandidate
from latrack.tracker import TrackingResult


def draw_tracking_result(
    image: np.ndarray,
    candidates: list[CenterlineCandidate],
    result: TrackingResult,
    dataset_name: str = "",
    extra_status: dict[str, object] | None = None,
) -> np.ndarray:
    """Draw candidates, prediction, selected line, and status text."""
    output = image.copy()

    for candidate in candidates:
        _draw_polyline(output, candidate.points, color=(160, 160, 160), thickness=1)

    if result.predicted_points is not None:
        output = draw_polyline_dashed(
            output,
            result.predicted_points,
            color=(220, 80, 220),
            thickness=2,
            dash_every=2,
        )

    if result.raw_selected is not None:
        _draw_polyline(output, result.raw_selected.points, color=(0, 220, 80), thickness=2)

    if result.selected is not None:
        _draw_polyline(output, result.selected.points, color=(0, 190, 255), thickness=4)

    _draw_status_text(output, result, len(candidates), dataset_name, extra_status)
    return output


def draw_polyline_dashed(
    image: np.ndarray,
    points: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_every: int = 2,
) -> np.ndarray:
    """Draw a dashed polyline by skipping alternating segments."""
    output = image.copy()
    pts = _valid_int_points(points)
    if pts.shape[0] < 2:
        return output

    for index, (p1, p2) in enumerate(zip(pts[:-1], pts[1:])):
        if index % max(1, dash_every) == 0:
            cv2.line(output, tuple(p1), tuple(p2), color, thickness, cv2.LINE_AA)
    return output


def _draw_polyline(
    image: np.ndarray,
    points: np.ndarray,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    pts = _valid_int_points(points)
    if pts.shape[0] < 2:
        return
    for p1, p2 in zip(pts[:-1], pts[1:]):
        cv2.line(image, tuple(p1), tuple(p2), color, thickness, cv2.LINE_AA)
    bottom = pts[np.argmax(pts[:, 1])]
    cv2.circle(image, tuple(bottom), max(2, thickness), color, -1, cv2.LINE_AA)


def _draw_status_text(
    image: np.ndarray,
    result: TrackingResult,
    num_candidates: int,
    dataset_name: str,
    extra_status: dict[str, object] | None = None,
) -> None:
    selected_source = result.selected.source if result.selected is not None else "none"
    selected_index = result.debug.get("selected_index")
    best_energy = ""
    if result.costs:
        best_energy = f"{min(result.costs.values()):.3f}"

    lines = [
        f"dataset={dataset_name} frame={result.frame_index} status={result.status}",
        f"candidates={num_candidates} selected={selected_source} index={selected_index}",
        f"best_energy={best_energy}",
    ]
    if extra_status:
        reset_value = extra_status.get("reset", "")
        sequence_id = extra_status.get("sequence_id", "")
        tracking_mode = extra_status.get("tracking_mode", "")
        lines.append(f"reset={reset_value} sequence_id={sequence_id}")
        lines.append(f"tracking_mode={tracking_mode}")
        for key, value in extra_status.items():
            if key in {"reset", "sequence_id", "tracking_mode"}:
                continue
            lines.append(f"{key}={value}")
    for index, line in enumerate(lines):
        origin = (10, 20 + 18 * index)
        cv2.putText(
            image,
            line,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            line,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 190, 255),
            1,
            cv2.LINE_AA,
        )


def _valid_int_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        return np.empty((0, 2), dtype=np.int32)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.int32)
    return np.rint(pts).astype(np.int32)
