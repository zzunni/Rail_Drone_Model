"""Build YOLO segmentation datasets from ego-track hard-case labels."""

from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from latrack.ego_utils import ego_label_to_polygon, is_completed_ego_label, load_ego_labels
from latrack.yolo_dataset import create_data_yaml, ensure_yolo_dirs, write_yolo_seg_label


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def convert_ego_labels_to_yolo(
    labels_json: Path,
    output_root: Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    default_width_px: float = 80.0,
) -> dict[str, int]:
    """Convert ego-track label JSON into a one-class YOLO segmentation dataset."""
    labels_json = resolve_path(Path(labels_json))
    output_root = resolve_path(Path(output_root))
    ensure_yolo_dirs(output_root)
    create_data_yaml(output_root, class_names=["ego_track"])

    payload = load_ego_labels(labels_json)
    labels = payload.get("labels", {})
    completed_items = [
        (str(case_id), label)
        for case_id, label in labels.items()
        if isinstance(label, dict) and is_completed_ego_label(label)
    ]

    stats = {
        "total_labels": len(labels),
        "completed_labels": len(completed_items),
        "skipped_labels": len(labels) - len(completed_items),
        "train_images": 0,
        "val_images": 0,
        "test_images": 0,
        "polygons_written": 0,
    }

    if not completed_items:
        print_stats(stats)
        print("No completed ego labels found. Please label ego_corridor or ego_centerline first.")
        return stats

    rng = random.Random(seed)
    rng.shuffle(completed_items)
    split_items = split_completed_items(completed_items, train_ratio, val_ratio, test_ratio)
    used_names: set[str] = set()

    for split, items in split_items.items():
        for case_id, label in items:
            image_path = resolve_path(Path(str(label.get("image_path", ""))))
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                stats["skipped_labels"] += 1
                stats["completed_labels"] -= 1
                print(f"WARNING: skipping {case_id}; image not readable: {display_path(image_path)}")
                continue

            image_h, image_w = image.shape[:2]
            polygon = ego_label_to_polygon(
                label,
                image_w=image_w,
                image_h=image_h,
                default_width_px=default_width_px,
            )
            if len(polygon) < 3:
                stats["skipped_labels"] += 1
                stats["completed_labels"] -= 1
                print(f"WARNING: skipping {case_id}; ego polygon could not be created")
                continue

            out_image_path = copy_image_to_split(image_path, output_root, split, case_id, used_names)
            label_path = output_root / "labels" / split / f"{out_image_path.stem}.txt"
            write_yolo_seg_label(
                label_path,
                [np.asarray(polygon, dtype=np.float32)],
                image_w=image_w,
                image_h=image_h,
                class_id=0,
            )

            stats[f"{split}_images"] += 1
            stats["polygons_written"] += 1

    print_stats(stats)
    return stats


def split_completed_items(
    items: list[tuple[str, dict[str, Any]]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, list[tuple[str, dict[str, Any]]]]:
    """Split completed labels into train/val/test lists."""
    total = len(items)
    train_ratio, val_ratio, test_ratio = normalize_ratios(train_ratio, val_ratio, test_ratio)
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)

    if total > 0 and train_ratio > 0 and train_count == 0:
        train_count = 1
    if total >= 3 and val_ratio > 0 and val_count == 0:
        val_count = 1

    if train_count + val_count > total:
        val_count = max(0, total - train_count)
    test_count = total - train_count - val_count

    if total >= 3 and test_ratio > 0 and test_count == 0:
        if val_count > 1:
            val_count -= 1
        elif train_count > 1:
            train_count -= 1
        test_count = total - train_count - val_count

    train_end = train_count
    val_end = train_end + val_count
    return {
        "train": items[:train_end],
        "val": items[train_end:val_end],
        "test": items[val_end:],
    }


def normalize_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> tuple[float, float, float]:
    ratios = [max(0.0, float(train_ratio)), max(0.0, float(val_ratio)), max(0.0, float(test_ratio))]
    total = sum(ratios)
    if total <= 0:
        raise ValueError("At least one split ratio must be greater than zero")
    return ratios[0] / total, ratios[1] / total, ratios[2] / total


def copy_image_to_split(
    image_path: Path,
    output_root: Path,
    split: str,
    case_id: str,
    used_names: set[str],
) -> Path:
    """Copy one image to a YOLO split with a collision-resistant case-id name."""
    suffix = image_path.suffix.lower() if image_path.suffix.lower() in IMAGE_EXTENSIONS else ".jpg"
    safe_case_id = safe_stem(case_id) or safe_stem(image_path.stem)
    out_dir = output_root / "images" / split
    out_dir.mkdir(parents=True, exist_ok=True)

    candidate_name = f"{safe_case_id}{suffix}"
    candidate_path = out_dir / candidate_name
    index = 1
    while candidate_name in used_names or (candidate_path.exists() and image_path.resolve() != candidate_path.resolve()):
        candidate_name = f"{safe_case_id}_{index:03d}{suffix}"
        candidate_path = out_dir / candidate_name
        index += 1

    used_names.add(candidate_name)
    if image_path.resolve() != candidate_path.resolve():
        shutil.copy2(image_path, candidate_path)
    (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    return candidate_path


def print_stats(stats: dict[str, int]) -> None:
    print(f"total labels: {stats['total_labels']}")
    print(f"completed labels: {stats['completed_labels']}")
    print(f"skipped labels: {stats['skipped_labels']}")
    print(f"train images: {stats['train_images']}")
    print(f"val images: {stats['val_images']}")
    print(f"test images: {stats['test_images']}")
    print(f"polygons written: {stats['polygons_written']}")


def safe_stem(value: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in str(value)).strip("_")


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()
