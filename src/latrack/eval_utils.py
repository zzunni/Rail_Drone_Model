"""Shared helpers for Step 4 evaluation scripts."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from latrack.centerline import CenterlineCandidate, candidate_bottom_x
from latrack.metrics import (
    bottom_center_error,
    centerline_error_to_gt,
    centerline_jitter,
    direction_change,
    mean_curvature,
    track_switch_proxy,
    zigzag_ratio,
)
from latrack.sequence_utils import infer_sequence_id, is_scene_change
from latrack.tracker import TrackIdentityTracker, TrackingResult


METHODS = ("center_nearest", "score_best", "navigation_ranked", "temporal_tracker")

FRAME_FIELDS = [
    "frame_index",
    "file_name",
    "method",
    "num_candidates",
    "has_selected",
    "status",
    "selected_source",
    "selected_score",
    "bottom_center_error",
    "jitter",
    "direction_change",
    "mean_curvature",
    "zigzag_ratio",
    "switch_proxy",
    "missing",
    "runtime_ms",
    "gt_error",
]

SUMMARY_FIELDS = [
    "dataset",
    "split",
    "method",
    "num_frames",
    "valid_candidate_rate",
    "selected_rate",
    "missing_rate",
    "mean_bottom_center_error",
    "mean_jitter",
    "mean_direction_change",
    "mean_curvature",
    "mean_zigzag_ratio",
    "switch_proxy_rate",
    "mean_runtime_ms",
    "fps",
    "mean_gt_error",
]


@dataclass
class MethodState:
    tracker: TrackIdentityTracker | None = None
    previous_points: np.ndarray | None = None


def resolve_methods(method: str) -> list[str]:
    if method == "all":
        return list(METHODS)
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    return [method]


def resolve_tracking_mode(reset_each_image: bool, reset_on_scene_change: bool, true_sequence: bool) -> str:
    if reset_each_image:
        return "reset_each_image"
    if true_sequence and not reset_on_scene_change:
        return "true_sequence"
    return "scene_change_reset"


def should_reset(
    reset_each_image: bool,
    reset_on_scene_change: bool,
    true_sequence: bool,
    previous_image,
    image,
    previous_sequence_id: str | None,
    sequence_id: str,
    scene_threshold: float,
) -> bool:
    if reset_each_image:
        return True
    if true_sequence and not reset_on_scene_change:
        return False
    if previous_sequence_id is not None and sequence_id != previous_sequence_id:
        return True
    return is_scene_change(previous_image, image, threshold=scene_threshold)


def reset_method_states(states: dict[str, MethodState], reset_now: bool) -> None:
    if not reset_now:
        return
    for state in states.values():
        state.previous_points = None
        if state.tracker is not None:
            state.tracker.reset()


def evaluate_method_frame(
    method: str,
    candidates: list[CenterlineCandidate],
    state: MethodState,
    image_h: int,
    image_w: int,
    target_x_ratio: float,
) -> tuple[CenterlineCandidate | None, str, float]:
    """Select a centerline for one method and return selected/status/runtime."""
    start = time.perf_counter()
    if method == "temporal_tracker":
        if state.tracker is None:
            state.tracker = TrackIdentityTracker(image_h=image_h, image_w=image_w, target_x_ratio=target_x_ratio)
        result = state.tracker.update(candidates, frame_index=0)
        runtime_ms = (time.perf_counter() - start) * 1000.0
        return result.selected, result.status, runtime_ms

    selected = select_framewise_candidate(method, candidates, image_w, target_x_ratio)
    runtime_ms = (time.perf_counter() - start) * 1000.0
    return selected, "selected" if selected is not None else "missing", runtime_ms


def select_framewise_candidate(
    method: str,
    candidates: list[CenterlineCandidate],
    image_w: int,
    target_x_ratio: float,
) -> CenterlineCandidate | None:
    if not candidates:
        return None
    if method == "navigation_ranked":
        return candidates[0]
    if method == "score_best":
        return max(candidates, key=lambda candidate: float(candidate.score))
    if method == "center_nearest":
        x_target = target_x_ratio * image_w
        return min(candidates, key=lambda candidate: abs(candidate_bottom_x(candidate) - x_target))
    raise ValueError(f"Unsupported frame-wise method: {method}")


def build_frame_row(
    frame_index: int,
    file_name: str,
    method: str,
    candidates: list[CenterlineCandidate],
    selected: CenterlineCandidate | None,
    status: str,
    previous_points: np.ndarray | None,
    image_w: int,
    target_x_ratio: float,
    runtime_ms: float,
    gt_points: np.ndarray | None = None,
) -> dict[str, object]:
    has_selected = selected is not None
    points = selected.points if selected is not None else np.empty((0, 2), dtype=np.float32)
    has_previous = previous_points is not None and previous_points.size > 0 and has_selected

    jitter = centerline_jitter(points, previous_points) / image_w if has_previous and image_w > 0 else float("nan")
    direction = direction_change(points, previous_points) if has_previous else float("nan")
    switch = track_switch_proxy(points, previous_points, image_w) if has_previous else False
    gt_error = centerline_error_to_gt(points, gt_points) if gt_points is not None and has_selected else float("nan")

    return {
        "frame_index": frame_index,
        "file_name": file_name,
        "method": method,
        "num_candidates": len(candidates),
        "has_selected": has_selected,
        "status": status,
        "selected_source": selected.source if selected is not None else "",
        "selected_score": _fmt(selected.score if selected is not None else float("nan")),
        "bottom_center_error": _fmt(bottom_center_error(points, image_w, target_x_ratio)),
        "jitter": _fmt(jitter),
        "direction_change": _fmt(direction),
        "mean_curvature": _fmt(mean_curvature(points)),
        "zigzag_ratio": _fmt(zigzag_ratio(points)),
        "switch_proxy": switch,
        "missing": not has_selected,
        "runtime_ms": _fmt(runtime_ms),
        "gt_error": _fmt(gt_error),
    }


def summarize_rows(dataset: str, split: str, method: str, rows: list[dict[str, object]]) -> dict[str, object]:
    num_frames = len(rows)
    if num_frames == 0:
        return {field: "" for field in SUMMARY_FIELDS} | {"dataset": dataset, "split": split, "method": method, "num_frames": 0}

    valid_candidates = [int(row["num_candidates"]) > 0 for row in rows]
    selected = [_as_bool(row["has_selected"]) for row in rows]
    missing = [_as_bool(row["missing"]) for row in rows]
    switches = [_as_bool(row["switch_proxy"]) for row in rows]
    runtimes = [_as_float(row["runtime_ms"]) for row in rows]
    mean_runtime = _nanmean(runtimes)

    return {
        "dataset": dataset,
        "split": split,
        "method": method,
        "num_frames": num_frames,
        "valid_candidate_rate": _fmt(np.mean(valid_candidates)),
        "selected_rate": _fmt(np.mean(selected)),
        "missing_rate": _fmt(np.mean(missing)),
        "mean_bottom_center_error": _fmt(_nanmean([_as_float(row["bottom_center_error"]) for row in rows])),
        "mean_jitter": _fmt(_nanmean([_as_float(row["jitter"]) for row in rows])),
        "mean_direction_change": _fmt(_nanmean([_as_float(row["direction_change"]) for row in rows])),
        "mean_curvature": _fmt(_nanmean([_as_float(row["mean_curvature"]) for row in rows])),
        "mean_zigzag_ratio": _fmt(_nanmean([_as_float(row["zigzag_ratio"]) for row in rows])),
        "switch_proxy_rate": _fmt(np.mean(switches)),
        "mean_runtime_ms": _fmt(mean_runtime),
        "fps": _fmt(1000.0 / mean_runtime if mean_runtime and np.isfinite(mean_runtime) else float("nan")),
        "mean_gt_error": _fmt(_nanmean([_as_float(row["gt_error"]) for row in rows])),
    }


def write_frame_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FRAME_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def gt_points_for_file(gt: dict, file_name: str) -> np.ndarray | None:
    frames = gt.get("frames") if isinstance(gt, dict) else None
    if not isinstance(frames, dict):
        return None
    points = frames.get(file_name) or frames.get(Path(file_name).name)
    if points is None:
        return None
    arr = np.asarray(points, dtype=np.float32)
    return arr if arr.ndim == 2 and arr.shape[1] == 2 else None


def timed_extract(extract_fn: Callable[[], list[CenterlineCandidate]]) -> tuple[list[CenterlineCandidate], float]:
    start = time.perf_counter()
    candidates = extract_fn()
    return candidates, (time.perf_counter() - start) * 1000.0


def _fmt(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return "" if not np.isfinite(number) else f"{number:.6f}"


def _as_float(value) -> float:
    if value in ("", None):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() in {"true", "1", "yes"}


def _nanmean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.mean(arr))
