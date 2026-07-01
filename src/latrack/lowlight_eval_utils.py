"""Shared low-light robustness evaluation helpers."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from latrack.centerline import CenterlineCandidate
from latrack.eval_utils import MethodState, evaluate_method_frame
from latrack.lowlight import apply_clahe_bgr, compute_luminance_score, simulate_lowlight
from latrack.metrics import (
    bottom_center_error,
    bottom_x,
    centerline_jitter,
    track_switch_proxy,
    zigzag_ratio,
)


LOWLIGHT_FRAME_FIELDS = [
    "frame_index",
    "file_name",
    "dataset",
    "split",
    "method",
    "variant",
    "severity",
    "luminance_original",
    "luminance_variant",
    "num_candidates",
    "has_selected",
    "status",
    "selected_source",
    "selected_score",
    "bottom_center_error",
    "jitter",
    "zigzag_ratio",
    "switch_proxy",
    "runtime_ms",
    "paired_centerline_delta",
    "paired_bottom_delta",
]

LOWLIGHT_SUMMARY_FIELDS = [
    "dataset",
    "split",
    "method",
    "variant",
    "severity",
    "num_frames",
    "selected_rate",
    "missing_rate",
    "mean_luminance",
    "mean_bottom_center_error",
    "mean_zigzag_ratio",
    "switch_proxy_rate",
    "mean_paired_centerline_delta",
    "mean_paired_bottom_delta",
    "mean_runtime_ms",
    "fps",
]


def make_variant_images(
    image: np.ndarray,
    severities: list[int],
    use_clahe: bool,
    seed: int,
) -> list[tuple[str, int, np.ndarray]]:
    """Return original, low-light, and optional CLAHE variants."""
    variants = [("original", 0, image.copy())]
    for severity in severities:
        lowlight = simulate_lowlight(image, severity=int(severity), seed=seed + int(severity))
        variants.append((f"lowlight_s{int(severity)}", int(severity), lowlight))
        if use_clahe:
            variants.append((f"lowlight_s{int(severity)}_clahe", int(severity), apply_clahe_bgr(lowlight)))
    return variants


def evaluate_lowlight_method_variant(
    dataset: str,
    split: str,
    frame_index: int,
    file_name: str,
    method: str,
    variant: str,
    severity: int,
    image_w: int,
    image_h: int,
    target_x_ratio: float,
    luminance_original: float,
    luminance_variant: float,
    candidates: list[CenterlineCandidate],
    state: MethodState,
    original_selected: CenterlineCandidate | None,
    runtime_ms: float,
) -> tuple[dict[str, object], CenterlineCandidate | None]:
    previous_points = state.previous_points
    selected, status, method_ms = evaluate_method_frame(
        method,
        candidates,
        state,
        image_h,
        image_w,
        target_x_ratio,
    )
    runtime_ms += method_ms

    points = selected.points if selected is not None else np.empty((0, 2), dtype=np.float32)
    has_previous = previous_points is not None and previous_points.size > 0 and selected is not None
    jitter = centerline_jitter(points, previous_points) / image_w if has_previous and image_w > 0 else float("nan")
    switch = track_switch_proxy(points, previous_points, image_w) if has_previous else False
    paired_centerline_delta = _paired_centerline_delta(selected, original_selected, image_w)
    paired_bottom_delta = _paired_bottom_delta(selected, original_selected, image_w)

    row = {
        "frame_index": frame_index,
        "file_name": file_name,
        "dataset": dataset,
        "split": split,
        "method": method,
        "variant": variant,
        "severity": severity,
        "luminance_original": _fmt(luminance_original),
        "luminance_variant": _fmt(luminance_variant),
        "num_candidates": len(candidates),
        "has_selected": selected is not None,
        "status": status,
        "selected_source": selected.source if selected is not None else "",
        "selected_score": _fmt(selected.score if selected is not None else float("nan")),
        "bottom_center_error": _fmt(bottom_center_error(points, image_w, target_x_ratio)),
        "jitter": _fmt(jitter),
        "zigzag_ratio": _fmt(zigzag_ratio(points)),
        "switch_proxy": switch,
        "runtime_ms": _fmt(runtime_ms),
        "paired_centerline_delta": _fmt(paired_centerline_delta),
        "paired_bottom_delta": _fmt(paired_bottom_delta),
    }
    if selected is not None:
        state.previous_points = selected.points.copy()
    return row, selected


def summarize_lowlight_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str, str, int], list[dict[str, object]]] = {}
    for row in rows:
        key = (
            str(row["dataset"]),
            str(row["split"]),
            str(row["method"]),
            str(row["variant"]),
            int(row["severity"]),
        )
        grouped.setdefault(key, []).append(row)

    summaries = []
    for (dataset, split, method, variant, severity), group in sorted(grouped.items()):
        num_frames = len(group)
        selected = [_as_bool(row["has_selected"]) for row in group]
        missing = [not item for item in selected]
        switches = [_as_bool(row["switch_proxy"]) for row in group]
        runtimes = [_as_float(row["runtime_ms"]) for row in group]
        mean_runtime = _nanmean(runtimes)
        summaries.append(
            {
                "dataset": dataset,
                "split": split,
                "method": method,
                "variant": variant,
                "severity": severity,
                "num_frames": num_frames,
                "selected_rate": _fmt(np.mean(selected)),
                "missing_rate": _fmt(np.mean(missing)),
                "mean_luminance": _fmt(_nanmean([_as_float(row["luminance_variant"]) for row in group])),
                "mean_bottom_center_error": _fmt(_nanmean([_as_float(row["bottom_center_error"]) for row in group])),
                "mean_zigzag_ratio": _fmt(_nanmean([_as_float(row["zigzag_ratio"]) for row in group])),
                "switch_proxy_rate": _fmt(np.mean(switches)),
                "mean_paired_centerline_delta": _fmt(_nanmean([_as_float(row["paired_centerline_delta"]) for row in group])),
                "mean_paired_bottom_delta": _fmt(_nanmean([_as_float(row["paired_bottom_delta"]) for row in group])),
                "mean_runtime_ms": _fmt(mean_runtime),
                "fps": _fmt(1000.0 / mean_runtime if mean_runtime and np.isfinite(mean_runtime) else float("nan")),
            }
        )
    return summaries


def write_lowlight_frame_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=LOWLIGHT_FRAME_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_lowlight_summary_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=LOWLIGHT_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _paired_centerline_delta(
    selected: CenterlineCandidate | None,
    original_selected: CenterlineCandidate | None,
    image_w: int,
) -> float:
    if selected is None or original_selected is None or image_w <= 0:
        return float("nan")
    delta = centerline_jitter(selected.points, original_selected.points)
    return float(delta / image_w) if np.isfinite(delta) else float("nan")


def _paired_bottom_delta(
    selected: CenterlineCandidate | None,
    original_selected: CenterlineCandidate | None,
    image_w: int,
) -> float:
    if selected is None or original_selected is None or image_w <= 0:
        return float("nan")
    return float(abs(bottom_x(selected.points) - bottom_x(original_selected.points)) / image_w)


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
