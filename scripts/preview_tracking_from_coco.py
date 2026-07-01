"""Preview temporal centerline tracking on COCO segmentation datasets."""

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
from latrack.coco_utils import (  # noqa: E402
    build_annotations_by_image,
    build_category_map,
    find_image_path,
    load_coco_json,
    make_combined_mask_for_image,
    overlay_mask,
)
from latrack.sequence_utils import infer_sequence_id, is_scene_change  # noqa: E402
from latrack.tracker import TrackIdentityTracker, TrackingResult  # noqa: E402
from latrack.tracking_visualization import draw_tracking_result  # noqa: E402


DATASETS = {
    "erdc_rail_line_coco": PROJECT_ROOT / "data" / "raw" / "erdc_rail_line_coco",
    "track_and_human_coco": PROJECT_ROOT / "data" / "raw" / "track_and_human_coco",
}
DATASET_MODES = {
    "erdc_rail_line_coco": {"mode": "erdc", "max_candidates": 5, "target_x_ratio": 0.5},
    "track_and_human_coco": {"mode": "track_human", "max_candidates": 3, "target_x_ratio": 0.5},
}
SPLIT_PRIORITY = ("valid", "val", "train", "test")
RAIL_CATEGORY_KEYWORDS = ("rail", "track", "line")
EXCLUDED_CATEGORY_KEYWORDS = ("person", "human")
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
    for dataset_name, dataset_root in DATASETS.items():
        preview_dataset(dataset_name, dataset_root, args)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview temporal tracking on COCO segmentation datasets.")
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


def preview_dataset(dataset_name: str, dataset_root: Path, args: argparse.Namespace) -> None:
    print(f"\nCOCO tracking preview: {dataset_name}")
    if not dataset_root.exists():
        print(f"  [missing] {dataset_root}")
        return

    split_dir = choose_split(dataset_root)
    if split_dir is None:
        print("  [warning] No split found among valid, val, train, test.")
        return

    annotation_path = split_dir / "_annotations.coco.json"
    if not annotation_path.is_file():
        print(f"  [warning] Missing annotation file: {annotation_path}")
        return

    try:
        coco = load_coco_json(annotation_path)
    except Exception as exc:
        print(f"  [error] Could not read {annotation_path}: {exc}")
        return

    config = DATASET_MODES[dataset_name]
    if dataset_name == "erdc_rail_line_coco":
        print("  ERDC mode: row-anchor candidates + temporal identity tracking.")

    category_map = build_category_map(coco)
    rail_category_ids = find_rail_category_ids(category_map)
    if rail_category_ids:
        names = ", ".join(category_map[category_id] for category_id in sorted(rail_category_ids))
        print(f"  using rail-like categories: {names}")
    else:
        print("  [warning] No rail-like category found; using all masks.")

    annotations_by_image = build_annotations_by_image(coco)
    images = sorted(coco.get("images", []), key=lambda item: str(item.get("file_name", "")))
    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "images"
        / "tracking_preview"
        / "coco"
        / dataset_name
        / split_dir.name
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "outputs" / "videos").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "outputs" / "logs").mkdir(parents=True, exist_ok=True)
    csv_path = PROJECT_ROOT / "outputs" / "logs" / f"tracking_{dataset_name}_{split_dir.name}.csv"
    video_path = PROJECT_ROOT / "outputs" / "videos" / f"tracking_preview_{dataset_name}_{split_dir.name}.mp4"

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

        for frame_index, image_info in enumerate(images):
            try:
                image_path = find_image_path(split_dir, str(image_info.get("file_name", "")))
                if image_path is None:
                    print(f"  [warning] Image not found: {image_info.get('file_name')}")
                    continue

                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    print(f"  [warning] Could not read image: {image_path}")
                    continue

                if tracker is None:
                    tracker = TrackIdentityTracker(
                        image_h=image.shape[0],
                        image_w=image.shape[1],
                        target_x_ratio=float(config["target_x_ratio"]),
                    )

                sequence_id = infer_sequence_id(str(image_info.get("file_name", image_path.name)))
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

                annotations = annotations_by_image.get(int(image_info.get("id")), [])
                if rail_category_ids:
                    annotations = [
                        annotation
                        for annotation in annotations
                        if int(annotation.get("category_id", -1)) in rail_category_ids
                    ]

                mask = make_combined_mask_for_image(image_info, annotations, *image.shape[:2])
                candidates = extract_centerline_candidates(
                    mask,
                    mode=str(config["mode"]),
                    image_shape=image.shape,
                    max_candidates=int(config["max_candidates"]),
                    target_x_ratio=float(config["target_x_ratio"]),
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
                    dataset_name=dataset_name,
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
                print(f"  [warning] Failed on frame {frame_index} ({image_info.get('file_name')}): {exc}")

    if writer is not None:
        writer.release()
    print(f"  done: saved {saved} frame preview(s)")
    print(f"  log: {csv_path.relative_to(PROJECT_ROOT)}")
    if video_path.exists():
        print(f"  video: {video_path.relative_to(PROJECT_ROOT)}")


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


def find_rail_category_ids(category_map: dict[int, str]) -> set[int]:
    rail_ids = set()
    for category_id, name in category_map.items():
        lower_name = name.lower()
        if any(keyword in lower_name for keyword in EXCLUDED_CATEGORY_KEYWORDS):
            continue
        if any(keyword in lower_name for keyword in RAIL_CATEGORY_KEYWORDS):
            rail_ids.add(category_id)
    return rail_ids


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
