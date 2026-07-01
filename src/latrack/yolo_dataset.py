"""Utilities for building a one-class YOLO rail segmentation dataset."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from latrack.coco_utils import (
    build_annotations_by_image,
    build_category_map,
    find_image_path,
    load_coco_json,
    make_combined_mask_for_image,
)
from latrack.lowlight import simulate_lowlight
from latrack.semantic_mask_utils import (
    binarize_semantic_mask,
    find_image_dir,
    find_mask_dir,
    list_images,
    list_masks,
    match_image_to_mask,
    read_semantic_mask,
)


SPLIT_MAP = {"train": "train", "valid": "val", "val": "val", "test": "test"}
SPLIT_NAMES = ("train", "valid", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def normalize_polygon(points: np.ndarray, image_w: int, image_h: int) -> list[float]:
    """Normalize polygon points to YOLO segmentation coordinates."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if image_w <= 0 or image_h <= 0 or pts.shape[0] < 3:
        return []
    pts[:, 0] = np.clip(pts[:, 0], 0, image_w - 1) / float(image_w)
    pts[:, 1] = np.clip(pts[:, 1], 0, image_h - 1) / float(image_h)
    return pts.reshape(-1).astype(float).tolist()


def mask_to_polygons(
    mask: np.ndarray,
    min_area: int = 50,
    epsilon_ratio: float = 0.002,
) -> list[np.ndarray]:
    """Convert a binary mask to simplified OpenCV contour polygons."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_h, image_w = binary.shape[:2]
    polygons: list[np.ndarray] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        epsilon = max(1.0, epsilon_ratio * perimeter)
        approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2).astype(np.float32)
        if approx.shape[0] < 3:
            continue
        approx[:, 0] = np.clip(approx[:, 0], 0, image_w - 1)
        approx[:, 1] = np.clip(approx[:, 1], 0, image_h - 1)
        polygons.append(approx)

    return polygons


def write_yolo_seg_label(
    label_path: Path,
    polygons: list[np.ndarray],
    image_w: int,
    image_h: int,
    class_id: int = 0,
) -> None:
    """Write YOLO segmentation label file."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for polygon in polygons:
        normalized = normalize_polygon(polygon, image_w, image_h)
        if len(normalized) < 6:
            continue
        coords = " ".join(f"{value:.6f}" for value in normalized)
        lines.append(f"{class_id} {coords}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def create_data_yaml(
    output_root: Path,
    class_names: list[str] | None = None,
) -> None:
    """Create YOLO data.yaml for one-class rail segmentation."""
    output_root = Path(output_root)
    class_names = class_names or ["rail"]
    payload = {
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: name for index, name in enumerate(class_names)},
    }
    with (output_root / "data.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(payload, file, sort_keys=False)


def convert_coco_segmentation_to_yolo(
    dataset_root: Path,
    output_root: Path,
    dataset_prefix: str,
    include_keywords: tuple[str, ...] = ("rail", "track", "line"),
    exclude_keywords: tuple[str, ...] = ("person", "human"),
    split_map: dict[str, str] | None = None,
    max_images: int | None = None,
) -> dict[str, Any]:
    """Convert rail-like COCO segmentations into one-class YOLO labels."""
    dataset_root = Path(dataset_root)
    output_root = Path(output_root)
    split_map = split_map or SPLIT_MAP
    stats = _empty_stats(dataset_prefix)

    for source_split in SPLIT_NAMES:
        split_dir = dataset_root / source_split
        if not split_dir.is_dir():
            continue
        yolo_split = split_map.get(source_split, source_split)
        annotation_path = split_dir / "_annotations.coco.json"
        if not annotation_path.is_file():
            stats["skipped_splits"].append(source_split)
            continue

        coco = load_coco_json(annotation_path)
        category_map = build_category_map(coco)
        rail_category_ids = _category_ids_by_keywords(category_map, include_keywords, exclude_keywords)
        annotations_by_image = build_annotations_by_image(coco)
        images = sorted(coco.get("images", []), key=lambda item: str(item.get("file_name", "")))
        if max_images:
            images = images[:max_images]

        for image_info in images:
            image_path = find_image_path(split_dir, str(image_info.get("file_name", "")))
            if image_path is None:
                stats["skipped_images"] += 1
                continue

            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                stats["skipped_images"] += 1
                continue

            annotations = [
                annotation
                for annotation in annotations_by_image.get(int(image_info.get("id")), [])
                if int(annotation.get("category_id", -1)) in rail_category_ids
            ]
            mask = make_combined_mask_for_image(image_info, annotations, *image.shape[:2])
            polygons = mask_to_polygons(mask)
            out_image = copy_image_to_yolo(image_path, output_root, yolo_split, dataset_prefix)
            label_path = output_root / "labels" / yolo_split / f"{out_image.stem}.txt"
            write_yolo_seg_label(label_path, polygons, image.shape[1], image.shape[0])
            _update_stats(stats, polygons)

    return stats


def convert_semantic_masks_to_yolo(
    dataset_root: Path,
    output_root: Path,
    dataset_prefix: str,
    split_map: dict[str, str] | None = None,
    max_images: int | None = None,
) -> dict[str, Any]:
    """Convert semantic binary rail masks into one-class YOLO labels."""
    dataset_root = Path(dataset_root)
    output_root = Path(output_root)
    split_map = split_map or SPLIT_MAP
    stats = _empty_stats(dataset_prefix)

    for source_split in SPLIT_NAMES:
        split_dir = dataset_root / source_split
        if not split_dir.is_dir():
            continue
        yolo_split = split_map.get(source_split, source_split)
        image_dir = find_image_dir(split_dir)
        mask_dir = find_mask_dir(split_dir)
        if image_dir is None or mask_dir is None:
            stats["skipped_splits"].append(source_split)
            continue

        images = sorted(list_images(image_dir), key=lambda path: path.name)
        if max_images:
            images = images[:max_images]
        masks = list_masks(mask_dir)

        for image_path in images:
            mask_path = match_image_to_mask(image_path, masks)
            if mask_path is None:
                stats["skipped_images"] += 1
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                stats["skipped_images"] += 1
                continue
            mask = binarize_semantic_mask(read_semantic_mask(mask_path))
            if mask.shape[:2] != image.shape[:2]:
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            polygons = mask_to_polygons(mask)
            out_image = copy_image_to_yolo(image_path, output_root, yolo_split, dataset_prefix)
            label_path = output_root / "labels" / yolo_split / f"{out_image.stem}.txt"
            write_yolo_seg_label(label_path, polygons, image.shape[1], image.shape[0])
            _update_stats(stats, polygons)

    return stats


def copy_image_to_yolo(
    image_path: Path,
    output_root: Path,
    split: str,
    dataset_prefix: str,
) -> Path:
    """Copy an image into YOLO structure with a collision-resistant prefix."""
    image_path = Path(image_path)
    out_dir = Path(output_root) / "images" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = safe_output_name(dataset_prefix, image_path)
    out_path = out_dir / out_name
    if image_path.resolve() != out_path.resolve():
        shutil.copy2(image_path, out_path)
    (Path(output_root) / "labels" / split).mkdir(parents=True, exist_ok=True)
    return out_path


def add_lowlight_train_augmentations(
    output_root: Path,
    severities: list[int],
    seed: int = 42,
) -> dict[str, int]:
    """Create low-light image copies for train split and copy existing labels."""
    output_root = Path(output_root)
    image_dir = output_root / "images" / "train"
    label_dir = output_root / "labels" / "train"
    stats = {"augmented_images": 0}
    if not image_dir.is_dir():
        return stats

    originals = [
        path
        for path in sorted(image_dir.iterdir())
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and "_lowlight_s" not in path.stem
    ]
    for index, image_path in enumerate(originals):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        for severity in severities:
            aug = simulate_lowlight(image, severity=int(severity), seed=seed + index * 31 + int(severity))
            aug_name = f"{image_path.stem}_lowlight_s{int(severity)}{image_path.suffix}"
            aug_path = image_dir / aug_name
            cv2.imwrite(str(aug_path), aug)
            aug_label = label_dir / f"{Path(aug_name).stem}.txt"
            if label_path.is_file():
                shutil.copy2(label_path, aug_label)
            else:
                aug_label.write_text("", encoding="utf-8")
            stats["augmented_images"] += 1
    return stats


def validate_yolo_labels(output_root: Path) -> dict[str, int]:
    """Validate YOLO label coordinate ranges and polygon lengths."""
    output_root = Path(output_root)
    stats = {"label_files": 0, "empty_labels": 0, "invalid_lines": 0, "valid_lines": 0}
    for label_path in sorted((output_root / "labels").rglob("*.txt")):
        stats["label_files"] += 1
        lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            stats["empty_labels"] += 1
            continue
        for line in lines:
            parts = line.split()
            try:
                values = [float(value) for value in parts[1:]]
                valid = len(values) >= 6 and len(values) % 2 == 0 and all(0.0 <= value <= 1.0 for value in values)
            except ValueError:
                valid = False
            if valid:
                stats["valid_lines"] += 1
            else:
                stats["invalid_lines"] += 1
    return stats


def ensure_yolo_dirs(output_root: Path) -> None:
    for split in ("train", "val", "test"):
        (Path(output_root) / "images" / split).mkdir(parents=True, exist_ok=True)
        (Path(output_root) / "labels" / split).mkdir(parents=True, exist_ok=True)


def safe_output_name(dataset_prefix: str, image_path: Path) -> str:
    safe_prefix = _safe_stem(dataset_prefix)
    safe_stem = _safe_stem(image_path.stem)
    return f"{safe_prefix}_{safe_stem}{image_path.suffix.lower()}"


def _category_ids_by_keywords(
    category_map: dict[int, str],
    include_keywords: tuple[str, ...],
    exclude_keywords: tuple[str, ...],
) -> set[int]:
    category_ids = set()
    for category_id, name in category_map.items():
        lower = name.lower()
        if any(keyword in lower for keyword in exclude_keywords):
            continue
        if any(keyword in lower for keyword in include_keywords):
            category_ids.add(category_id)
    return category_ids


def _empty_stats(dataset_prefix: str) -> dict[str, Any]:
    return {
        "dataset_prefix": dataset_prefix,
        "images_copied": 0,
        "images_with_labels": 0,
        "polygons": 0,
        "skipped_images": 0,
        "skipped_splits": [],
    }


def _update_stats(stats: dict[str, Any], polygons: list[np.ndarray]) -> None:
    stats["images_copied"] += 1
    stats["polygons"] += len(polygons)
    if polygons:
        stats["images_with_labels"] += 1


def _safe_stem(value: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in str(value)).strip("_")
