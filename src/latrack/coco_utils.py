"""Utilities for inspecting and previewing COCO segmentation masks."""

from __future__ import annotations

import json
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_coco_json(annotation_path: str | Path) -> dict[str, Any]:
    """Load a COCO JSON annotation file."""
    path = Path(annotation_path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_category_map(coco: dict[str, Any]) -> dict[int, str]:
    """Return a mapping from COCO category id to category name."""
    return {
        int(category["id"]): str(category.get("name", category["id"]))
        for category in coco.get("categories", [])
        if "id" in category
    }


def build_annotations_by_image(coco: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    """Group COCO annotations by image id."""
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in coco.get("annotations", []):
        image_id = annotation.get("image_id")
        if image_id is not None:
            annotations_by_image[int(image_id)].append(annotation)
    return dict(annotations_by_image)


def find_image_path(split_dir: str | Path, file_name: str) -> Path | None:
    """Find an image path for a COCO image file name in common Roboflow layouts."""
    split_path = Path(split_dir)
    file_path = Path(file_name)

    candidates = [
        split_path / file_path,
        split_path / "images" / file_path,
        split_path / file_path.name,
        split_path / "images" / file_path.name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    matches = [
        path
        for path in split_path.rglob(file_path.name)
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return matches[0] if matches else None


def segmentation_to_mask(segmentation: Any, height: int, width: int) -> np.ndarray:
    """Convert COCO polygon or RLE segmentation to a binary uint8 mask."""
    import numpy as np

    mask = np.zeros((height, width), dtype=np.uint8)
    if not segmentation:
        return mask

    if isinstance(segmentation, list):
        _fill_polygon_segmentation(mask, segmentation)
        return (mask > 0).astype(np.uint8)

    if isinstance(segmentation, dict):
        decoded = _decode_rle_segmentation(segmentation, height, width)
        if decoded is not None:
            return (decoded > 0).astype(np.uint8)
        return mask

    warnings.warn(
        f"Unsupported segmentation type: {type(segmentation).__name__}",
        RuntimeWarning,
        stacklevel=2,
    )
    return mask


def make_combined_mask_for_image(
    image_info: dict[str, Any],
    annotations: list[dict[str, Any]],
    height: int | None = None,
    width: int | None = None,
) -> np.ndarray:
    """Build a combined binary mask for all annotations on one COCO image."""
    import numpy as np

    mask_height = int(height or image_info.get("height", 0))
    mask_width = int(width or image_info.get("width", 0))
    combined = np.zeros((mask_height, mask_width), dtype=np.uint8)

    for annotation in annotations:
        annotation_mask = segmentation_to_mask(
            annotation.get("segmentation"),
            mask_height,
            mask_width,
        )
        combined = np.maximum(combined, annotation_mask)

    return (combined > 0).astype(np.uint8)


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (0, 255, 0),
    alpha: float = 0.45,
) -> np.ndarray:
    """Overlay a binary mask on a BGR image."""
    import cv2
    import numpy as np

    if image.ndim == 2:
        base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        base = image.copy()

    mask_bool = mask.astype(bool)
    if mask_bool.shape[:2] != base.shape[:2]:
        mask_bool = cv2.resize(
            mask.astype(np.uint8),
            (base.shape[1], base.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    color_layer = np.zeros_like(base, dtype=np.uint8)
    color_layer[:, :] = color
    blended = cv2.addWeighted(base, 1.0 - alpha, color_layer, alpha, 0)
    output = base.copy()
    output[mask_bool] = blended[mask_bool]
    return output


def _fill_polygon_segmentation(mask: np.ndarray, segmentation: list[Any]) -> None:
    import cv2
    import numpy as np

    for polygon in segmentation:
        if not polygon or len(polygon) < 6:
            continue

        points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        if points.shape[0] < 3:
            continue

        points[:, 0] = np.clip(points[:, 0], 0, mask.shape[1] - 1)
        points[:, 1] = np.clip(points[:, 1], 0, mask.shape[0] - 1)
        cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)


def _decode_rle_segmentation(
    segmentation: dict[str, Any],
    height: int,
    width: int,
) -> np.ndarray | None:
    import numpy as np

    try:
        from pycocotools import mask as mask_utils
    except ImportError:
        warnings.warn(
            "pycocotools is unavailable; cannot decode COCO RLE segmentation.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    try:
        rle = segmentation
        if isinstance(rle.get("counts"), list):
            rle = mask_utils.frPyObjects(rle, height, width)
        decoded = mask_utils.decode(rle)
        if decoded.ndim == 3:
            decoded = np.any(decoded, axis=2)
        return decoded.astype(np.uint8)
    except Exception as exc:  # pragma: no cover - depends on external RLE shapes.
        warnings.warn(
            f"Failed to decode COCO RLE segmentation: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
