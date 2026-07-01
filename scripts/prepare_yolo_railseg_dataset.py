"""Prepare a one-class YOLO rail segmentation dataset from existing masks."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from latrack.yolo_dataset import (  # noqa: E402
    add_lowlight_train_augmentations,
    convert_coco_segmentation_to_yolo,
    convert_semantic_masks_to_yolo,
    create_data_yaml,
    ensure_yolo_dirs,
    validate_yolo_labels,
)


DATA_ROOT = PROJECT_ROOT / "data" / "raw"


def main() -> None:
    args = parse_args()
    output_root = resolve_path(args.output)
    ensure_yolo_dirs(output_root)

    max_images = None if args.max_images_per_dataset <= 0 else args.max_images_per_dataset
    stats = []

    if args.include_track_human:
        stats.append(
            convert_coco_segmentation_to_yolo(
                DATA_ROOT / "track_and_human_coco",
                output_root,
                dataset_prefix="trackhuman",
                max_images=max_images,
            )
        )

    if args.include_railway_seg:
        stats.append(
            convert_semantic_masks_to_yolo(
                DATA_ROOT / "railway_seg_v2_masks",
                output_root,
                dataset_prefix="railwayseg",
                max_images=max_images,
            )
        )

    if args.include_erdc:
        stats.append(
            convert_coco_segmentation_to_yolo(
                DATA_ROOT / "erdc_rail_line_coco",
                output_root,
                dataset_prefix="erdc",
                max_images=max_images,
            )
        )

    if args.include_lowlight:
        aug_stats = add_lowlight_train_augmentations(output_root, args.lowlight_severities, seed=args.seed)
        print(f"Low-light train augmentation: {aug_stats}")

    create_data_yaml(output_root, class_names=["rail"])
    validation = validate_yolo_labels(output_root)

    print(f"\nYOLO dataset prepared: {output_root.relative_to(PROJECT_ROOT) if output_root.is_relative_to(PROJECT_ROOT) else output_root}")
    for item in stats:
        print(
            f"  {item['dataset_prefix']}: images={item['images_copied']} "
            f"with_labels={item['images_with_labels']} polygons={item['polygons']} "
            f"skipped_images={item['skipped_images']} skipped_splits={item['skipped_splits']}"
        )
    print(f"  validation: {validation}")
    print(f"  data.yaml: {(output_root / 'data.yaml').relative_to(PROJECT_ROOT) if (output_root / 'data.yaml').is_relative_to(PROJECT_ROOT) else output_root / 'data.yaml'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare YOLO rail segmentation dataset.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "processed" / "yolo_railseg_v1")
    parser.add_argument("--include-track-human", action="store_true", default=True)
    parser.add_argument("--include-railway-seg", action="store_true", default=True)
    parser.add_argument("--include-erdc", action="store_true")
    parser.add_argument("--include-lowlight", action="store_true")
    parser.add_argument("--lowlight-severities", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--max-images-per-dataset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


if __name__ == "__main__":
    main()
