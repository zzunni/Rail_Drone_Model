"""Evaluate LATRack centerline selection methods on COCO segmentation datasets."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    import cv2
except ImportError as exc:  # pragma: no cover - environment setup guard.
    venv_python = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_python.is_file() and Path(sys.executable).resolve() != venv_python.resolve():
        os.execv(str(venv_python), [str(venv_python), *sys.argv])
    raise SystemExit("OpenCV is required. Activate the project virtual environment first.") from exc

from latrack.coco_utils import (  # noqa: E402
    build_annotations_by_image,
    build_category_map,
    find_image_path,
    load_coco_json,
    make_combined_mask_for_image,
)
from latrack.centerline import extract_centerline_candidates  # noqa: E402
from latrack.eval_utils import (  # noqa: E402
    MethodState,
    build_frame_row,
    evaluate_method_frame,
    gt_points_for_file,
    reset_method_states,
    resolve_methods,
    resolve_tracking_mode,
    should_reset,
    summarize_rows,
    timed_extract,
    write_frame_csv,
    write_summary_csv,
)
from latrack.metrics import load_centerline_gt  # noqa: E402
from latrack.sequence_utils import infer_sequence_id  # noqa: E402


DATASETS = {
    "erdc_rail_line_coco": PROJECT_ROOT / "data" / "raw" / "erdc_rail_line_coco",
    "track_and_human_coco": PROJECT_ROOT / "data" / "raw" / "track_and_human_coco",
}
DATASET_MODES = {
    "erdc_rail_line_coco": {"mode": "erdc", "max_candidates": 5},
    "track_and_human_coco": {"mode": "track_human", "max_candidates": 3},
}
SPLITS = ("valid", "val", "train", "test")
RAIL_CATEGORY_KEYWORDS = ("rail", "track", "line")
EXCLUDED_CATEGORY_KEYWORDS = ("person", "human")


def main() -> None:
    args = parse_args()
    methods = resolve_methods(args.method)
    dataset_root = DATASETS[args.dataset]
    split_dir = resolve_split(dataset_root, args.split)

    print("\nCOCO centerline evaluation")
    print(f"  dataset={args.dataset} split={split_dir.name} methods={', '.join(methods)}")
    print(
        "  warning: sorted Roboflow images may be static/pseudo-sequence data; "
        "temporal metrics are proxies unless --true-sequence is valid for this split."
    )

    if not dataset_root.exists():
        print(f"  [missing] {dataset_root}")
        return
    if split_dir is None or not split_dir.is_dir():
        print(f"  [warning] split not found: {args.split}")
        return

    annotation_path = split_dir / "_annotations.coco.json"
    if not annotation_path.is_file():
        print(f"  [warning] missing annotation file: {annotation_path}")
        return

    coco = load_coco_json(annotation_path)
    category_map = build_category_map(coco)
    rail_category_ids = find_rail_category_ids(category_map)
    annotations_by_image = build_annotations_by_image(coco)
    images = sorted(coco.get("images", []), key=lambda item: str(item.get("file_name", "")))
    if args.max_frames:
        images = images[: args.max_frames]

    gt = load_centerline_gt(args.gt) if args.gt else {}
    if not gt:
        print("  GT: unavailable, gt_error will be blank.")

    config = DATASET_MODES[args.dataset]
    states = {method: MethodState() for method in methods}
    rows_by_method = {method: [] for method in methods}
    previous_image = None
    previous_sequence_id: str | None = None
    tracking_mode = resolve_tracking_mode(args.reset_each_image, args.reset_on_scene_change, args.true_sequence)
    print(f"  tracking_mode={tracking_mode} scene_threshold={args.scene_threshold:.2f}")

    for frame_index, image_info in enumerate(images):
        file_name = str(image_info.get("file_name", ""))
        image_path = find_image_path(split_dir, file_name)
        if image_path is None:
            print(f"  [warning] image not found: {file_name}")
            continue

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"  [warning] could not read image: {image_path}")
            continue

        sequence_id = infer_sequence_id(file_name)
        reset_now = should_reset(
            args.reset_each_image,
            args.reset_on_scene_change,
            args.true_sequence,
            previous_image,
            image,
            previous_sequence_id,
            sequence_id,
            args.scene_threshold,
        )
        reset_method_states(states, reset_now)

        annotations = annotations_by_image.get(int(image_info.get("id")), [])
        if rail_category_ids:
            annotations = [
                annotation
                for annotation in annotations
                if int(annotation.get("category_id", -1)) in rail_category_ids
            ]
        mask = make_combined_mask_for_image(image_info, annotations, *image.shape[:2])
        candidates, extraction_ms = timed_extract(
            lambda: extract_centerline_candidates(
                mask,
                mode=str(config["mode"]),
                image_shape=image.shape,
                max_candidates=int(config["max_candidates"]),
                target_x_ratio=args.target_x_ratio,
            )
        )

        for method in methods:
            state = states[method]
            selected, status, method_ms = evaluate_method_frame(
                method,
                candidates,
                state,
                image.shape[0],
                image.shape[1],
                args.target_x_ratio,
            )
            row = build_frame_row(
                frame_index,
                image_path.name,
                method,
                candidates,
                selected,
                status,
                state.previous_points,
                image.shape[1],
                args.target_x_ratio,
                extraction_ms + method_ms,
                gt_points_for_file(gt, image_path.name),
            )
            rows_by_method[method].append(row)
            if selected is not None:
                state.previous_points = selected.points.copy()

        previous_image = image.copy()
        previous_sequence_id = sequence_id

    output_dir = PROJECT_ROOT / "outputs" / "logs"
    summary_rows = []
    for method, rows in rows_by_method.items():
        frame_csv = output_dir / f"eval_coco_{args.dataset}_{split_dir.name}_{method}.csv"
        write_frame_csv(frame_csv, rows)
        summary_rows.append(summarize_rows(args.dataset, split_dir.name, method, rows))
        print(f"  wrote: {frame_csv.relative_to(PROJECT_ROOT)}")

    summary_csv = output_dir / f"eval_coco_{args.dataset}_{split_dir.name}_summary.csv"
    write_summary_csv(summary_csv, summary_rows)
    print(f"  summary: {summary_csv.relative_to(PROJECT_ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate centerline methods on COCO segmentation datasets.")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="erdc_rail_line_coco")
    parser.add_argument("--split", default="valid")
    parser.add_argument("--method", default="all")
    parser.add_argument("--reset-each-image", action="store_true")
    parser.add_argument("--reset-on-scene-change", action="store_true")
    parser.add_argument("--scene-threshold", type=float, default=0.45)
    parser.add_argument("--true-sequence", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--target-x-ratio", type=float, default=0.5)
    parser.add_argument("--gt", type=Path, default=PROJECT_ROOT / "data" / "eval" / "centerline_gt_template.json")
    return parser.parse_args()


def resolve_split(dataset_root: Path, requested_split: str) -> Path | None:
    candidate = dataset_root / requested_split
    if candidate.is_dir():
        return candidate
    for split in SPLITS:
        fallback = dataset_root / split
        if fallback.is_dir():
            return fallback
    return None


def find_rail_category_ids(category_map: dict[int, str]) -> set[int]:
    rail_ids = set()
    for category_id, name in category_map.items():
        lower_name = name.lower()
        if any(keyword in lower_name for keyword in EXCLUDED_CATEGORY_KEYWORDS):
            continue
        if any(keyword in lower_name for keyword in RAIL_CATEGORY_KEYWORDS):
            rail_ids.add(category_id)
    return rail_ids


if __name__ == "__main__":
    main()
