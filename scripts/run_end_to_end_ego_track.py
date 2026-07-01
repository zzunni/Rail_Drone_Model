"""Run ego-track YOLO prediction through LATRack centerline tracking."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    venv_python = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_python.is_file() and Path(sys.executable).resolve() != venv_python.resolve():
        os.execv(str(venv_python), [str(venv_python), *sys.argv])
    raise SystemExit("OpenCV is required. Activate the project virtual environment first.") from exc

import numpy as np  # noqa: E402

from latrack.centerline import CenterlineCandidate, draw_centerline_candidates, extract_centerline_candidates  # noqa: E402
from latrack.coco_utils import overlay_mask  # noqa: E402
from latrack.geometry_constraints import cleanup_binary_mask  # noqa: E402
from latrack.segmentation_model import RailSegmentationModel  # noqa: E402
from latrack.tracker import TrackIdentityTracker, TrackingResult  # noqa: E402
from latrack.tracking_visualization import draw_tracking_result  # noqa: E402


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
CSV_FIELDS = [
    "frame_index",
    "file_name",
    "has_pred_mask",
    "num_candidates",
    "status",
    "selected_source",
    "selected_score",
    "runtime_ms",
    "segmentation_ms",
    "centerline_ms",
    "tracking_ms",
]


def main() -> int:
    args = parse_args()
    weights = resolve_path(Path(args.weights))
    source = resolve_path(args.source)
    out = resolve_path(args.out)

    if not weights.is_file():
        print(f"ERROR: YOLO weights not found: {display_path(weights)}")
        return 1
    if not source.exists():
        print(f"ERROR: source not found: {display_path(source)}")
        return 1

    model = RailSegmentationModel(str(weights), device=args.device, conf=args.conf, imgsz=args.imgsz, iou=args.iou)
    if source.is_file() and source.suffix.lower() in VIDEO_EXTENSIONS:
        return run_video(source, out, model, args)
    return run_images(source, out, model, args)


def run_images(source: Path, out_dir: Path, model: RailSegmentationModel, args: argparse.Namespace) -> int:
    image_paths = list_source_images(source)
    if args.max_frames:
        image_paths = image_paths[: args.max_frames]
    if not image_paths:
        print(f"ERROR: no images found in source: {display_path(source)}")
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = out_dir / "masks"
    if args.save_masks:
        mask_dir.mkdir(parents=True, exist_ok=True)

    tracker: TrackIdentityTracker | None = None
    tracker_shape: tuple[int, int] | None = None
    rows: list[dict[str, object]] = []

    for frame_index, image_path in enumerate(image_paths):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[warning] could not read: {display_path(image_path)}")
            continue
        if tracker is None or tracker_shape != image.shape[:2] or args.reset_each_image:
            tracker = TrackIdentityTracker(image_h=image.shape[0], image_w=image.shape[1])
            tracker_shape = image.shape[:2]

        preview, row, pred_mask = process_frame(frame_index, image_path.name, image, model, tracker, args)
        safe = safe_stem(image_path)
        output_path = out_dir / f"{frame_index:05d}_{safe}_ego_track.jpg"
        cv2.imwrite(str(output_path), preview)
        if args.save_masks:
            cv2.imwrite(str(mask_dir / f"{frame_index:05d}_{safe}_mask.png"), (pred_mask > 0).astype(np.uint8))
        rows.append(row)
        print(f"saved: {display_path(output_path)} status={row['status']}")

    write_log(rows, out_dir.name)
    print(f"output folder: {display_path(out_dir)}")
    return 0


def run_video(source: Path, out_path: Path, model: RailSegmentationModel, args: argparse.Namespace) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        print(f"ERROR: could not open video: {display_path(source)}")
        return 1

    fps = capture.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    tracker = TrackIdentityTracker(image_h=height, image_w=width)
    rows: list[dict[str, object]] = []
    mask_dir = PROJECT_ROOT / "outputs" / "images" / "end_to_end_ego_track_masks" / safe_name(out_path.stem)
    if args.save_masks:
        mask_dir.mkdir(parents=True, exist_ok=True)

    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if args.max_frames and frame_index >= args.max_frames:
            break
        if args.reset_each_image:
            tracker.reset()

        preview, row, pred_mask = process_frame(frame_index, f"{source.name}:{frame_index}", frame, model, tracker, args)
        writer.write(preview)
        if args.save_masks:
            cv2.imwrite(str(mask_dir / f"{frame_index:05d}_mask.png"), (pred_mask > 0).astype(np.uint8))
        rows.append(row)
        frame_index += 1

    capture.release()
    writer.release()
    write_log(rows, out_path.stem)
    print(f"video: {display_path(out_path)}")
    return 0


def process_frame(
    frame_index: int,
    file_name: str,
    image: np.ndarray,
    model: RailSegmentationModel,
    tracker: TrackIdentityTracker,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, object], np.ndarray]:
    total_start = time.perf_counter()

    start = time.perf_counter()
    pred_mask = model.predict_mask(image)
    segmentation_ms = elapsed_ms(start)
    has_pred_mask = pred_mask is not None and bool(np.any(pred_mask))
    if pred_mask is None:
        pred_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    work_mask = cleanup_binary_mask(pred_mask) if (args.geometry_refine or args.component_aware) else pred_mask

    start = time.perf_counter()
    candidates = extract_centerline_candidates(
        work_mask,
        mode="ego_track",
        image_shape=image.shape,
        max_candidates=5,
        target_x_ratio=0.5,
        apply_geometry_refinement=args.geometry_refine,
        component_aware=args.component_aware,
    )
    centerline_ms = elapsed_ms(start)

    start = time.perf_counter()
    result = tracker.update(candidates, frame_index)
    tracking_ms = elapsed_ms(start)
    runtime_ms = elapsed_ms(total_start)

    selected = result.selected
    preview = draw_preview(image, work_mask, candidates, result, args.show_candidates, has_pred_mask)
    row = {
        "frame_index": frame_index,
        "file_name": file_name,
        "has_pred_mask": has_pred_mask,
        "num_candidates": len(candidates),
        "status": result.status,
        "selected_source": selected.source if selected is not None else "",
        "selected_score": f"{selected.score:.6f}" if selected is not None else "",
        "runtime_ms": f"{runtime_ms:.6f}",
        "segmentation_ms": f"{segmentation_ms:.6f}",
        "centerline_ms": f"{centerline_ms:.6f}",
        "tracking_ms": f"{tracking_ms:.6f}",
    }
    return preview, row, pred_mask


def draw_preview(
    image: np.ndarray,
    mask: np.ndarray,
    candidates: list[CenterlineCandidate],
    result: TrackingResult,
    show_candidates: bool,
    has_pred_mask: bool,
) -> np.ndarray:
    preview = overlay_mask(image, mask, color=(0, 255, 0), alpha=0.25)
    if show_candidates:
        preview = draw_centerline_candidates(preview, candidates, max_draw=5)
    preview = draw_tracking_result(
        preview,
        candidates if show_candidates else [],
        result,
        dataset_name="ego_track",
        extra_status={"tracking_mode": "ego_track", "has_pred_mask": str(bool(has_pred_mask)).lower()},
    )
    if not has_pred_mask:
        draw_text(preview, "no ego-track prediction", (12, image.shape[0] - 18), (0, 190, 255))
    return preview


def write_log(rows: list[dict[str, object]], name: str) -> None:
    log_dir = PROJECT_ROOT / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = log_dir / f"end_to_end_ego_track_{safe_name(name)}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"log: {display_path(csv_path)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run end-to-end ego-track YOLO centerline tracking.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--reset-each-image", action="store_true")
    parser.add_argument("--true-sequence", action="store_true")
    parser.add_argument("--geometry-refine", dest="geometry_refine", action="store_true")
    parser.add_argument("--no-geometry-refine", dest="geometry_refine", action="store_false")
    parser.add_argument("--component-aware", dest="component_aware", action="store_true")
    parser.add_argument("--no-component-aware", dest="component_aware", action="store_false")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--save-masks", action="store_true")
    parser.add_argument("--show-candidates", action="store_true")
    parser.set_defaults(geometry_refine=True, component_aware=True)
    return parser.parse_args()


def list_source_images(source: Path) -> list[Path]:
    if source.is_file() and source.suffix.lower() in IMAGE_EXTENSIONS:
        return [source]
    if source.is_dir():
        direct = [path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
        if direct:
            return sorted(direct)
        return sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    return []


def elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def draw_text(image: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def safe_stem(path: Path) -> str:
    return safe_name(path.stem)


def safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in str(value)).strip("_")


if __name__ == "__main__":
    raise SystemExit(main())
