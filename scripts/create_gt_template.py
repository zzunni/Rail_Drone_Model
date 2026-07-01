"""Create an empty manual centerline GT JSON template for a dataset split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from latrack.coco_utils import load_coco_json  # noqa: E402
from latrack.semantic_mask_utils import find_image_dir, list_images  # noqa: E402


DATASETS = {
    "erdc_rail_line_coco": {
        "root": PROJECT_ROOT / "data" / "raw" / "erdc_rail_line_coco",
        "kind": "coco",
    },
    "track_and_human_coco": {
        "root": PROJECT_ROOT / "data" / "raw" / "track_and_human_coco",
        "kind": "coco",
    },
    "railway_seg_v2_masks": {
        "root": PROJECT_ROOT / "data" / "raw" / "railway_seg_v2_masks",
        "kind": "semantic",
    },
}


def main() -> None:
    args = parse_args()
    config = DATASETS[args.dataset]
    split_dir = Path(config["root"]) / args.split
    if not split_dir.is_dir():
        print(f"Split not found: {split_dir}")
        return

    file_names = list_file_names(split_dir, str(config["kind"]))
    if args.max_frames:
        file_names = file_names[: args.max_frames]

    payload = {
        "dataset": args.dataset,
        "split": args.split,
        "frames": {file_name: [] for file_name in file_names},
    }

    output_path = args.output or PROJECT_ROOT / "data" / "eval" / f"centerline_gt_{args.dataset}_{args.split}.json"
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")

    print(f"Wrote GT template: {output_path.relative_to(PROJECT_ROOT)}")
    print("Fill each frame with [[x, y], ...] centerline points when manual GT is available.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create an empty centerline GT annotation template.")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="erdc_rail_line_coco")
    parser.add_argument("--split", default="valid")
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def list_file_names(split_dir: Path, kind: str) -> list[str]:
    if kind == "coco":
        annotation_path = split_dir / "_annotations.coco.json"
        if not annotation_path.is_file():
            print(f"Missing annotation file: {annotation_path}")
            return []
        coco = load_coco_json(annotation_path)
        return sorted(str(image.get("file_name", "")) for image in coco.get("images", []) if image.get("file_name"))

    image_dir = find_image_dir(split_dir)
    if image_dir is None:
        print(f"Could not find image directory under {split_dir}")
        return []
    return [path.name for path in sorted(list_images(image_dir), key=lambda path: path.name)]


if __name__ == "__main__":
    main()
