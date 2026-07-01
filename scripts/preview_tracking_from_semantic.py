"""Preview temporal centerline tracking on semantic segmentation masks."""

from __future__ import annotations

import argparse
import csv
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
    raise SystemExit(
        "OpenCV is required for tracking previews. Activate the project "
        "virtual environment or install requirements.txt, then rerun this script."
    ) from exc

from latrack.centerline import extract_centerline_candidates  # noqa: E402
from latrack.semantic_mask_utils import (  # noqa: E402
    binarize_semantic_mask,
    find_image_dir,
    find_mask_dir,
    list_images,
    list_masks,
    match_image_to_mask,
    overlay_mask,
    read_semantic_mask,
)
from latrack.sequence_utils import infer_sequence_id, is_scene_change  # noqa: E402
from latrack.tracker import TrackIdentityTracker, TrackingResult  # noqa: E402
from latrack.tracking_visualization import draw_tracking_result  # noqa: E402


DATASET_NAME = "railway_seg_v2_masks"
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / DATASET_NAME
SPLIT_PRIORITY = ("valid", "val", "train", "test")
MODE = "semantic"
MAX_CANDIDATES = 3
TARGET_X_RATIO = 0.5
CSV_FIELDS = [
    "frame_index",
    "file_name",
    "num_candidates",
    "status",
    "selected_source",
    "selected_score",
    "best_energy",
    "distance_cost",
    "angle_cost",
    "curvature_cost",
    "bottom_cost",
    "bottom_reach",
    "bottom_reach_penalty",
    "zigzag_cost",
    "score_reward",
    "switching_penalty",
    "source_penalty",
    "reset",
    "sequence_id",
    "tracking_mode",
]


def main() -> None:
    args = parse_args()
    print(f"\nSemantic tracking preview: {DATASET_NAME}")
    if not DATASET_ROOT.exists():
        print(f"  [missing] {DATASET_ROOT}")
        return

    split_dir = choose_split(DATASET_ROOT)
    if split_dir is None:
        print("  [warning] No split found among valid, val, train, test.")
        return

    image_dir = find_image_dir(split_dir)
    mask_dir = find_mask_dir(split_dir)
    if image_dir is None or mask_dir is None:
        print(f"  [warning] Could not find image/mask directories under {split_dir}")
        return

    images = sorted(list_images(image_dir), key=lambda path: path.name)
    masks = list_masks(mask_dir)
    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "images"
        / "tracking_preview"
        / "semantic"
        / DATASET_NAME
        / split_dir.name
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "outputs" / "videos").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "outputs" / "logs").mkdir(parents=True, exist_ok=True)
    csv_path = PROJECT_ROOT / "outputs" / "logs" / f"tracking_{DATASET_NAME}_{split_dir.name}.csv"
    video_path = PROJECT_ROOT / "outputs" / "videos" / f"tracking_preview_{DATASET_NAME}_{split_dir.name}.mp4"

    tracker: TrackIdentityTracker | None = None
    writer = None
    video_size: tuple[int, int] | None = None
    previous_image = None
    previous_sequence_id: str | None = None
    tracking_mode = resolve_tracking_mode(args)
    saved = 0
    print(f"  tracking_mode={tracking_mode} scene_threshold={args.scene_threshold:.2f}")

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        log_writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        log_writer.writeheader()

        for frame_index, image_path in enumerate(images):
            try:
                mask_path = match_image_to_mask(image_path, masks)
                if mask_path is None:
                    print(f"  [warning] No mask match for image: {image_path.name}")
                    continue

                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    print(f"  [warning] Could not read image: {image_path}")
                    continue

                if tracker is None:
                    tracker = TrackIdentityTracker(
                        image_h=image.shape[0],
                        image_w=image.shape[1],
                        target_x_ratio=TARGET_X_RATIO,
                    )

                sequence_id = infer_sequence_id(image_path.name)
                reset_now = should_reset_tracker(
                    args,
                    previous_image,
                    image,
                    previous_sequence_id,
                    sequence_id,
                    tracker,
                )
                if reset_now:
                    tracker.reset()

                raw_mask = read_semantic_mask(mask_path)
                mask = binarize_semantic_mask(raw_mask)
                candidates = extract_centerline_candidates(
                    mask,
                    mode=MODE,
                    image_shape=image.shape,
                    max_candidates=MAX_CANDIDATES,
                    target_x_ratio=TARGET_X_RATIO,
                )
                result = tracker.update(candidates, frame_index)
                preview = overlay_mask(image, mask, color=(0, 255, 0), alpha=0.18)
                status = {
                    "reset": reset_now,
                    "sequence_id": sequence_id,
                    "tracking_mode": tracking_mode,
                }
                preview = draw_tracking_result(
                    preview,
                    candidates,
                    result,
                    dataset_name=DATASET_NAME,
                    extra_status=status,
                )

                output_path = output_dir / readable_output_name(frame_index, image_path)
                if cv2.imwrite(str(output_path), preview):
                    saved += 1
                    print(
                        f"  saved: {output_path.relative_to(PROJECT_ROOT)} "
                        f"status={result.status} reset={reset_now} sequence_id={sequence_id}"
                    )

                log_writer.writerow(make_log_row(frame_index, image_path.name, candidates, result, status))
                writer, video_size = write_video_frame(writer, video_path, preview, video_size)
                previous_image = image.copy()
                previous_sequence_id = sequence_id
            except Exception as exc:
                print(f"  [warning] Failed on frame {frame_index} ({image_path.name}): {exc}")

    if writer is not None:
        writer.release()
    print(f"  done: saved {saved} frame preview(s)")
    print(f"  log: {csv_path.relative_to(PROJECT_ROOT)}")
    if video_path.exists():
        print(f"  video: {video_path.relative_to(PROJECT_ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview temporal tracking on semantic segmentation masks.")
    parser.add_argument(
        "--reset-each-image",
        action="store_true",
        help="Reset tracker state before every frame for independent-image debugging.",
    )
    parser.add_argument(
        "--reset-on-scene-change",
        action="store_true",
        help="Reset tracker state when filenames or image histograms suggest a new scene.",
    )
    parser.add_argument(
        "--scene-threshold",
        type=float,
        default=0.45,
        help="Histogram similarity threshold below which adjacent frames are treated as a scene change.",
    )
    parser.add_argument(
        "--true-sequence",
        action="store_true",
        help="Treat sorted images as one true temporal sequence unless an explicit reset flag is used.",
    )
    return parser.parse_args()


def choose_split(dataset_root: Path) -> Path | None:
    for split in SPLIT_PRIORITY:
        candidate = dataset_root / split
        if candidate.is_dir():
            return candidate
    return None


def resolve_tracking_mode(args: argparse.Namespace) -> str:
    if args.reset_each_image:
        return "reset_each_image"
    if args.true_sequence and not args.reset_on_scene_change:
        return "true_sequence"
    return "scene_change_reset"


def should_reset_tracker(
    args: argparse.Namespace,
    previous_image,
    image,
    previous_sequence_id: str | None,
    sequence_id: str,
    tracker: TrackIdentityTracker | None,
) -> bool:
    if tracker is None:
        return False
    if args.reset_each_image:
        return True
    if args.true_sequence and not args.reset_on_scene_change:
        return False
    if previous_sequence_id is not None and sequence_id != previous_sequence_id:
        return True
    return is_scene_change(previous_image, image, threshold=args.scene_threshold)


def write_video_frame(writer, video_path: Path, frame, video_size: tuple[int, int] | None):
    if writer is None:
        video_size = (frame.shape[1], frame.shape[0])
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, 8.0, video_size)
    if video_size is not None and (frame.shape[1], frame.shape[0]) != video_size:
        frame = cv2.resize(frame, video_size, interpolation=cv2.INTER_AREA)
    writer.write(frame)
    return writer, video_size


def make_log_row(
    frame_index: int,
    file_name: str,
    candidates,
    result: TrackingResult,
    status: dict[str, object],
) -> dict[str, object]:
    components = result.debug.get("components", {})
    best_energy = min(result.costs.values()) if result.costs else ""
    selected = result.selected
    return {
        "frame_index": frame_index,
        "file_name": file_name,
        "num_candidates": len(candidates),
        "status": result.status,
        "selected_source": selected.source if selected is not None else "",
        "selected_score": f"{selected.score:.6f}" if selected is not None else "",
        "best_energy": f"{best_energy:.6f}" if best_energy != "" else "",
        "distance_cost": _fmt(components.get("distance_cost")),
        "angle_cost": _fmt(components.get("angle_cost")),
        "curvature_cost": _fmt(components.get("curvature_cost")),
        "bottom_cost": _fmt(components.get("bottom_cost")),
        "bottom_reach": _fmt(components.get("bottom_reach")),
        "bottom_reach_penalty": _fmt(components.get("bottom_reach_penalty")),
        "zigzag_cost": _fmt(components.get("zigzag_cost")),
        "score_reward": _fmt(components.get("score_reward")),
        "switching_penalty": _fmt(components.get("switching_penalty")),
        "source_penalty": _fmt(components.get("source_penalty")),
        "reset": status.get("reset", ""),
        "sequence_id": status.get("sequence_id", ""),
        "tracking_mode": status.get("tracking_mode", ""),
    }


def _fmt(value) -> str:
    return "" if value is None else f"{float(value):.6f}"


def readable_output_name(index: int, image_path: Path) -> str:
    safe_stem = "".join(
        char if char.isalnum() or char in ("-", "_") else "_"
        for char in image_path.stem
    )
    return f"{index:05d}_{safe_stem}_tracking.jpg"


if __name__ == "__main__":
    main()
