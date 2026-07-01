"""Inspect expected raw segmentation datasets for LATRack Step 1."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from latrack.coco_utils import IMAGE_EXTENSIONS, load_coco_json  # noqa: E402
from latrack.semantic_mask_utils import (  # noqa: E402
    find_image_dir,
    find_mask_dir,
    find_split_dirs,
    list_images,
    list_masks,
)


COCO_DATASETS = {
    "erdc_rail_line_coco": PROJECT_ROOT / "data" / "raw" / "erdc_rail_line_coco",
    "track_and_human_coco": PROJECT_ROOT / "data" / "raw" / "track_and_human_coco",
}
SEMANTIC_DATASETS = {
    "railway_seg_v2_masks": PROJECT_ROOT / "data" / "raw" / "railway_seg_v2_masks",
}
SPLIT_NAMES = ("train", "valid", "val", "test")


def main() -> None:
    print("LATRack Step 1 dataset inspection")
    print(f"Project root: {PROJECT_ROOT}")

    for dataset_name, dataset_root in COCO_DATASETS.items():
        inspect_coco_dataset(dataset_name, dataset_root)

    for dataset_name, dataset_root in SEMANTIC_DATASETS.items():
        inspect_semantic_dataset(dataset_name, dataset_root)


def inspect_coco_dataset(dataset_name: str, dataset_root: Path) -> None:
    print_section(f"COCO dataset: {dataset_name}")
    if not dataset_root.exists():
        print(f"[missing] {dataset_root}")
        return

    split_dirs = [dataset_root / split for split in SPLIT_NAMES if (dataset_root / split).is_dir()]
    if not split_dirs:
        print("[warning] No split folders found among train, valid, val, test.")
        return

    for split_dir in split_dirs:
        print(f"\nSplit: {split_dir.name}")
        annotation_path = split_dir / "_annotations.coco.json"
        if not annotation_path.is_file():
            print("  [warning] _annotations.coco.json not found.")
            print(f"  actual image files: {count_image_files(split_dir)}")
            continue

        try:
            coco = load_coco_json(annotation_path)
        except Exception as exc:
            print(f"  [error] Could not read {annotation_path}: {exc}")
            continue

        images = coco.get("images", [])
        annotations = coco.get("annotations", [])
        categories = coco.get("categories", [])
        print(f"  annotation file: {annotation_path.relative_to(PROJECT_ROOT)}")
        print(f"  images in JSON: {len(images)}")
        print(f"  annotations in JSON: {len(annotations)}")
        print(f"  categories in JSON: {len(categories)}")
        print(f"  actual image files: {count_image_files(split_dir)}")

        if categories:
            print("  categories:")
            for category in categories:
                print(f"    id={category.get('id')} name={category.get('name')}")

        print(f"  segmentation type: {describe_segmentation_type(annotations)}")


def inspect_semantic_dataset(dataset_name: str, dataset_root: Path) -> None:
    print_section(f"Semantic mask dataset: {dataset_name}")
    if not dataset_root.exists():
        print(f"[missing] {dataset_root}")
        return

    split_dirs = find_split_dirs(dataset_root)
    if not split_dirs:
        print("[warning] No split folders found.")
        return

    for split_dir in split_dirs:
        image_dir = find_image_dir(split_dir)
        mask_dir = find_mask_dir(split_dir)
        images = list_images(image_dir) if image_dir else []
        masks = list_masks(mask_dir) if mask_dir else []

        print(f"\nSplit: {split_dir.name}")
        print(f"  image dir: {relative_or_missing(image_dir)}")
        print(f"  mask dir: {relative_or_missing(mask_dir)}")
        print(f"  image count: {len(images)}")
        print(f"  mask count: {len(masks)}")
        print(f"  sample images: {format_samples(images)}")
        print(f"  sample masks: {format_samples(masks)}")


def count_image_files(split_dir: Path) -> int:
    image_dir = split_dir / "images"
    search_dir = image_dir if image_dir.is_dir() else split_dir
    return sum(
        1
        for path in search_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def describe_segmentation_type(annotations: list[dict[str, Any]]) -> str:
    polygon_count = 0
    rle_count = 0
    empty_count = 0
    other_count = 0

    for annotation in annotations:
        segmentation = annotation.get("segmentation")
        if not segmentation:
            empty_count += 1
        elif isinstance(segmentation, list):
            polygon_count += 1
        elif isinstance(segmentation, dict):
            rle_count += 1
        else:
            other_count += 1

    parts = []
    if polygon_count:
        parts.append(f"polygon list ({polygon_count})")
    if rle_count:
        parts.append(f"RLE dict ({rle_count})")
    if empty_count:
        parts.append(f"empty ({empty_count})")
    if other_count:
        parts.append(f"other ({other_count})")
    return ", ".join(parts) if parts else "no annotations"


def format_samples(paths: list[Path], limit: int = 5) -> str:
    if not paths:
        return "none"
    return ", ".join(path.name for path in paths[:limit])


def relative_or_missing(path: Path | None) -> str:
    if path is None:
        return "not found"
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def print_section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


if __name__ == "__main__":
    main()
