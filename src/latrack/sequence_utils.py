"""Sequence helpers for dataset-debug tracking previews."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


def infer_sequence_id(file_name: str | Path) -> str:
    """Infer a conservative sequence id from a Roboflow-style image filename."""
    stem = Path(str(file_name)).stem
    stem = stem.split(".rf.", 1)[0]
    stem = re.sub(r"[_-](?:jpg|jpeg|png)$", "", stem, flags=re.IGNORECASE)

    video_match = re.search(r"([A-Za-z0-9_-]*?(?:MP4|MOV|AVI|MTS|MKV)[-_]?\d+)", stem, re.IGNORECASE)
    if video_match:
        return _clean_id(video_match.group(1))

    semantic_clip_match = re.match(r"(.+?_\d{4,}_\d{4,})(?:[_-]|$)", stem)
    if semantic_clip_match:
        return _clean_id(semantic_clip_match.group(1))

    prefix_match = re.match(r"(.+?)(?:[_-](?:frame|img|image)?\d{3,})$", stem, re.IGNORECASE)
    if prefix_match:
        return _clean_id(prefix_match.group(1))

    numbered_tail = re.match(r"(.+?)[_-]\d{4,}(?:[_-].*)?$", stem)
    if numbered_tail:
        return _clean_id(numbered_tail.group(1))

    return _clean_id(stem)


def group_files_by_sequence(items: Iterable[Any]) -> dict[str, list[Any]]:
    """Group image-like objects by inferred sequence id."""
    groups: dict[str, list[Any]] = {}
    for item in items:
        file_name = _item_file_name(item)
        sequence_id = infer_sequence_id(file_name)
        groups.setdefault(sequence_id, []).append(item)
    return groups


def compute_frame_histogram(image: np.ndarray) -> np.ndarray:
    """Compute a compact color histogram for scene-change detection."""
    if image is None or image.size == 0:
        return np.empty((0,), dtype=np.float32)

    resized = cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    hist = cv2.normalize(hist, None).flatten()
    return hist.astype(np.float32)


def histogram_similarity(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
    """Return normalized histogram correlation in the range 0..1."""
    if hist_a is None or hist_b is None or hist_a.size == 0 or hist_b.size == 0:
        return 0.0
    if hist_a.shape != hist_b.shape:
        return 0.0
    corr = float(cv2.compareHist(hist_a.astype(np.float32), hist_b.astype(np.float32), cv2.HISTCMP_CORREL))
    if not np.isfinite(corr):
        return 0.0
    return float(np.clip((corr + 1.0) * 0.5, 0.0, 1.0))


def is_scene_change(
    previous_image: np.ndarray | None,
    current_image: np.ndarray | None,
    threshold: float = 0.45,
) -> bool:
    """Return True when two adjacent debug frames appear to be different scenes."""
    if previous_image is None or current_image is None:
        return False
    previous_hist = compute_frame_histogram(previous_image)
    current_hist = compute_frame_histogram(current_image)
    return histogram_similarity(previous_hist, current_hist) < float(threshold)


def _item_file_name(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("file_name", ""))
    if isinstance(item, Path):
        return item.name
    return str(getattr(item, "name", item))


def _clean_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._-")
    return cleaned or "unknown"
