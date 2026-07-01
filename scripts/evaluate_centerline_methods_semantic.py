"""Evaluate LATRack centerline selection methods on semantic mask datasets."""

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
from latrack.semantic_mask_utils import (  # noqa: E402
    binarize_semantic_mask,
    find_image_dir,
    find_mask_dir,
    list_images,
    list_masks,
    match_image_to_mask,
    read_semantic_mask,
)
from latrack.sequence_utils import infer_sequence_id  # noqa: E402


DATASET_NAME = "railway_seg_v2_masks"
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / DATASET_NAME
SPLITS = ("valid", "val", "train", "test")
MODE = "semantic"
MAX_CANDIDATES = 3


def main() -> None:
    args = parse_args()
    methods = resolve_methods(args.method)
    split_dir = resolve_split(DATASET_ROOT, args.split)

    print("\nSemantic centerline evaluation")
    print(f"  dataset={DATASET_NAME} split={split_dir.name if split_dir else args.split} methods={', '.join(methods)}")
    print(
        "  warning: sorted Roboflow images may be static/pseudo-sequence data; "
        "temporal metrics are proxies unless --true-sequence is valid for this split."
    )

    if not DATASET_ROOT.exists():
        print(f"  [missing] {DATASET_ROOT}")
        return
    if split_dir is None or not split_dir.is_dir():
        print(f"  [warning] split not found: {args.split}")
        return

    image_dir = find_image_dir(split_dir)
    mask_dir = find_mask_dir(split_dir)
    if image_dir is None or mask_dir is None:
        print(f"  [warning] could not find image/mask directories under {split_dir}")
        return

    images = sorted(list_images(image_dir), key=lambda path: path.name)
    if args.max_frames:
        images = images[: args.max_frames]
    masks = list_masks(mask_dir)

    gt = load_centerline_gt(args.gt) if args.gt else {}
    if not gt:
        print("  GT: unavailable, gt_error will be blank.")

    states = {method: MethodState() for method in methods}
    rows_by_method = {method: [] for method in methods}
    previous_image = None
    previous_sequence_id: str | None = None
    tracking_mode = resolve_tracking_mode(args.reset_each_image, args.reset_on_scene_change, args.true_sequence)
    print(f"  tracking_mode={tracking_mode} scene_threshold={args.scene_threshold:.2f}")

    for frame_index, image_path in enumerate(images):
        mask_path = match_image_to_mask(image_path, masks)
        if mask_path is None:
            print(f"  [warning] no mask match for image: {image_path.name}")
            continue

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"  [warning] could not read image: {image_path}")
            continue

        sequence_id = infer_sequence_id(image_path.name)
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

        raw_mask = read_semantic_mask(mask_path)
        mask = binarize_semantic_mask(raw_mask)
        candidates, extraction_ms = timed_extract(
            lambda: extract_centerline_candidates(
                mask,
                mode=MODE,
                image_shape=image.shape,
                max_candidates=MAX_CANDIDATES,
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
        frame_csv = output_dir / f"eval_semantic_{DATASET_NAME}_{split_dir.name}_{method}.csv"
        write_frame_csv(frame_csv, rows)
        summary_rows.append(summarize_rows(DATASET_NAME, split_dir.name, method, rows))
        print(f"  wrote: {frame_csv.relative_to(PROJECT_ROOT)}")

    summary_csv = output_dir / f"eval_semantic_{DATASET_NAME}_{split_dir.name}_summary.csv"
    write_summary_csv(summary_csv, summary_rows)
    print(f"  summary: {summary_csv.relative_to(PROJECT_ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate centerline methods on semantic masks.")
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


if __name__ == "__main__":
    main()
