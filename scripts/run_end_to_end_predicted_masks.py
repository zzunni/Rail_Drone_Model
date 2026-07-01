"""Run end-to-end LATRack from predicted rail masks to tracked centerlines."""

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
except ImportError as exc:  # pragma: no cover - environment setup guard.
    venv_python = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_python.is_file() and Path(sys.executable).resolve() != venv_python.resolve():
        os.execv(str(venv_python), [str(venv_python), *sys.argv])
    raise SystemExit("OpenCV is required. Activate the project virtual environment first.") from exc

import numpy as np  # noqa: E402

from latrack.centerline import draw_centerline_candidates, extract_centerline_candidates  # noqa: E402
from latrack.coco_utils import overlay_mask  # noqa: E402
from latrack.eval_utils import should_reset  # noqa: E402
from latrack.geometry_constraints import cleanup_binary_mask  # noqa: E402
from latrack.segmentation_model import RailSegmentationModel  # noqa: E402
from latrack.sequence_utils import infer_sequence_id, is_scene_change  # noqa: E402
from latrack.tracker import TrackIdentityTracker  # noqa: E402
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
    "geometry_refine",
    "component_aware",
    "physical_score",
    "reject_reason",
    "mask_support",
    "zigzag_ratio",
    "max_lateral_jump",
    "mean_curvature",
]


def main() -> None:
    args = parse_args()
    source = resolve_path(args.source)
    out = resolve_path(args.out)
    model = RailSegmentationModel(args.weights, device=args.device, conf=args.conf, imgsz=args.imgsz)

    if source.is_file() and source.suffix.lower() in VIDEO_EXTENSIONS:
        run_video(source, out, model, args)
    else:
        run_images(source, out, model, args)


def run_images(source: Path, out_dir: Path, model: RailSegmentationModel, args: argparse.Namespace) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    tracker: TrackIdentityTracker | None = None
    tracker_shape: tuple[int, int] | None = None
    previous_image = None
    previous_sequence_id: str | None = None

    image_paths = list_source_images(source)
    if args.max_images:
        image_paths = image_paths[: args.max_images]

    for frame_index, image_path in enumerate(image_paths):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[warning] could not read: {image_path}")
            continue

        if tracker is None or tracker_shape != image.shape[:2]:
            tracker = TrackIdentityTracker(image_h=image.shape[0], image_w=image.shape[1], target_x_ratio=args.target_x_ratio)
            tracker_shape = image.shape[:2]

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
        if reset_now:
            tracker.reset()

        preview, row, comparison = process_frame(frame_index, image_path.name, image, model, tracker, args)
        output_path = out_dir / f"{frame_index:05d}_{safe_stem(image_path)}_predicted_latrack.jpg"
        cv2.imwrite(str(output_path), preview)
        if args.save_before_after and comparison is not None:
            compare_dir = PROJECT_ROOT / "outputs" / "images" / "geometry_refinement_compare" / out_dir.name
            compare_dir.mkdir(parents=True, exist_ok=True)
            compare_path = compare_dir / f"{frame_index:05d}_{safe_stem(image_path)}_geometry_compare.jpg"
            cv2.imwrite(str(compare_path), comparison)
        rows.append(row)
        previous_image = image.copy()
        previous_sequence_id = sequence_id
        print(f"saved: {output_path.relative_to(PROJECT_ROOT)} status={row['status']}")

    write_log(rows, out_dir.name)


def run_video(source: Path, out_path: Path, model: RailSegmentationModel, args: argparse.Namespace) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    tracker = TrackIdentityTracker(image_h=height, image_w=width, target_x_ratio=args.target_x_ratio)
    rows = []
    previous_image = None
    frame_index = 0

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if args.reset_each_image:
            tracker.reset()
        elif args.reset_on_scene_change and is_scene_change(previous_image, frame, threshold=args.scene_threshold):
            tracker.reset()

        preview, row, comparison = process_frame(frame_index, f"{source.name}:{frame_index}", frame, model, tracker, args)
        writer.write(preview)
        if args.save_before_after and comparison is not None:
            compare_dir = PROJECT_ROOT / "outputs" / "images" / "geometry_refinement_compare" / out_path.stem
            compare_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(compare_dir / f"{frame_index:05d}_geometry_compare.jpg"), comparison)
        rows.append(row)
        previous_image = frame.copy()
        frame_index += 1

    capture.release()
    writer.release()
    write_log(rows, out_path.stem)
    print(f"video: {out_path.relative_to(PROJECT_ROOT) if out_path.is_relative_to(PROJECT_ROOT) else out_path}")


def process_frame(
    frame_index: int,
    file_name: str,
    image: np.ndarray,
    model: RailSegmentationModel,
    tracker: TrackIdentityTracker,
    args: argparse.Namespace,
):
    start_total = time.perf_counter()

    start = time.perf_counter()
    mask = model.predict_mask(image)
    segmentation_ms = (time.perf_counter() - start) * 1000.0
    has_mask = mask is not None
    if mask is None:
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
    work_mask = cleanup_binary_mask(mask) if (args.geometry_refine or args.component_aware) else mask

    start = time.perf_counter()
    raw_candidates = []
    if args.save_before_after:
        raw_candidates = extract_centerline_candidates(
            mask,
            mode=args.mode,
            image_shape=image.shape,
            max_candidates=args.max_candidates,
            target_x_ratio=args.target_x_ratio,
            apply_geometry_refinement=False,
            component_aware=False,
        )
    candidates = extract_centerline_candidates(
        work_mask,
        mode=args.mode,
        image_shape=image.shape,
        max_candidates=args.max_candidates,
        target_x_ratio=args.target_x_ratio,
        apply_geometry_refinement=args.geometry_refine,
        component_aware=args.component_aware,
    )
    centerline_ms = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    result = tracker.update(candidates, frame_index)
    tracking_ms = (time.perf_counter() - start) * 1000.0
    runtime_ms = (time.perf_counter() - start_total) * 1000.0

    selected = result.selected
    metadata = getattr(selected, "metadata", {}) if selected is not None else {}
    physical_score = metadata.get("physical_score", "")
    reject_reason = metadata.get("reject_reason", "")
    preview = overlay_mask(image, work_mask, color=(0, 255, 0), alpha=0.20)
    preview = draw_tracking_result(
        preview,
        candidates,
        result,
        dataset_name="predicted_mask",
        extra_status={
            "reset": "",
            "sequence_id": "",
            "tracking_mode": "predicted",
            "geometry_refine": str(bool(args.geometry_refine)).lower(),
            "component_aware": str(bool(args.component_aware)).lower(),
            "physical_score": _fmt(physical_score),
            "reject_reason": reject_reason,
        },
    )

    row = {
        "frame_index": frame_index,
        "file_name": file_name,
        "has_pred_mask": has_mask,
        "num_candidates": len(candidates),
        "status": result.status,
        "selected_source": selected.source if selected is not None else "",
        "selected_score": f"{selected.score:.6f}" if selected is not None else "",
        "runtime_ms": f"{runtime_ms:.6f}",
        "segmentation_ms": f"{segmentation_ms:.6f}",
        "centerline_ms": f"{centerline_ms:.6f}",
        "tracking_ms": f"{tracking_ms:.6f}",
        "geometry_refine": bool(args.geometry_refine),
        "component_aware": bool(args.component_aware),
        "physical_score": _fmt(physical_score),
        "reject_reason": reject_reason,
        "mask_support": _fmt(metadata.get("mask_support", "")),
        "zigzag_ratio": _fmt(metadata.get("zigzag_ratio", "")),
        "max_lateral_jump": _fmt(metadata.get("max_lateral_jump", "")),
        "mean_curvature": _fmt(metadata.get("mean_abs_curvature", "")),
    }
    comparison = None
    if args.save_before_after:
        comparison = make_before_after_preview(image, mask, raw_candidates, work_mask, candidates, row)
    return preview, row, comparison


def write_log(rows: list[dict[str, object]], name: str) -> None:
    log_dir = PROJECT_ROOT / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = log_dir / f"end_to_end_predicted_{safe_name(name)}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"log: {csv_path.relative_to(PROJECT_ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run predicted-mask LATRack end-to-end.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--mode", default="track_human")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-candidates", type=int, default=5)
    parser.add_argument("--target-x-ratio", type=float, default=0.5)
    parser.add_argument("--reset-each-image", action="store_true")
    parser.add_argument("--reset-on-scene-change", action="store_true")
    parser.add_argument("--scene-threshold", type=float, default=0.45)
    parser.add_argument("--true-sequence", action="store_true")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--geometry-refine", dest="geometry_refine", action="store_true")
    parser.add_argument("--no-geometry-refine", dest="geometry_refine", action="store_false")
    parser.add_argument("--component-aware", dest="component_aware", action="store_true")
    parser.add_argument("--no-component-aware", dest="component_aware", action="store_false")
    parser.add_argument("--save-before-after", action="store_true")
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


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def safe_stem(path: Path) -> str:
    return safe_name(path.stem)


def safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in str(value)).strip("_")


def make_before_after_preview(
    image: np.ndarray,
    raw_mask: np.ndarray,
    raw_candidates,
    refined_mask: np.ndarray,
    refined_candidates,
    row: dict[str, object],
) -> np.ndarray:
    raw = overlay_mask(image, raw_mask, color=(0, 255, 0), alpha=0.18)
    refined = overlay_mask(image, refined_mask, color=(0, 255, 0), alpha=0.18)
    raw = draw_centerline_candidates(raw, raw_candidates, max_draw=5)
    refined = draw_centerline_candidates(refined, refined_candidates, max_draw=5)
    _draw_text(raw, "raw predicted-mask centerline", (10, 24), (0, 190, 255))
    _draw_text(
        refined,
        f"geometry refined physical={row.get('physical_score', '')} reject={row.get('reject_reason', '')}",
        (10, 24),
        (0, 190, 255),
    )
    return np.hstack([raw, refined])


def _draw_text(image: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def _fmt(value) -> str:
    if value in ("", None):
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "" if not np.isfinite(number) else f"{number:.4f}"


if __name__ == "__main__":
    main()
