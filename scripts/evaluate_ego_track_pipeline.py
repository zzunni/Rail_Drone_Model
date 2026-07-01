"""Evaluate ego-track YOLO predictions against manual ego-track labels."""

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

from latrack.centerline import CenterlineCandidate, extract_centerline_candidates  # noqa: E402
from latrack.ego_utils import ego_label_to_polygon, is_completed_ego_label, load_ego_labels  # noqa: E402
from latrack.geometry_constraints import cleanup_binary_mask  # noqa: E402
from latrack.metrics import bottom_center_error, centerline_jitter, zigzag_ratio  # noqa: E402
from latrack.segmentation_model import RailSegmentationModel  # noqa: E402


FRAME_FIELDS = [
    "case_id",
    "image_path",
    "has_gt",
    "has_pred",
    "mask_iou",
    "has_gt_centerline",
    "has_pred_centerline",
    "centerline_delta",
    "bottom_center_error",
    "zigzag_ratio",
    "runtime_ms",
]
SUMMARY_FIELDS = [
    "num_cases",
    "pred_available_rate",
    "mean_mask_iou",
    "mean_centerline_delta",
    "mean_bottom_center_error",
    "mean_zigzag_ratio",
    "mean_runtime_ms",
    "fps",
]


def main() -> int:
    args = parse_args()
    weights = resolve_path(Path(args.weights))
    labels_path = resolve_path(args.labels)
    out_csv = resolve_path(args.out)
    summary_csv = out_csv.with_name(f"{out_csv.stem}_summary{out_csv.suffix}")

    if not weights.is_file():
        print(f"ERROR: YOLO weights not found: {display_path(weights)}")
        return 1
    if not labels_path.is_file():
        print(f"ERROR: ego labels not found: {display_path(labels_path)}")
        return 1

    payload = load_ego_labels(labels_path)
    labels = payload.get("labels", {})
    completed = [
        (str(case_id), label)
        for case_id, label in labels.items()
        if isinstance(label, dict) and is_completed_ego_label(label)
    ]
    if args.max_frames:
        completed = completed[: args.max_frames]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not completed:
        write_csv(out_csv, FRAME_FIELDS, [])
        write_csv(summary_csv, SUMMARY_FIELDS, [empty_summary()])
        print("No completed ego labels found. Please label ego_corridor or ego_centerline first.")
        print(f"wrote: {display_path(out_csv)}")
        print(f"summary: {display_path(summary_csv)}")
        return 0

    model = RailSegmentationModel(str(weights), device=args.device, conf=args.conf, imgsz=args.imgsz, iou=args.iou)
    rows: list[dict[str, object]] = []

    for case_id, label in completed:
        image_path = resolve_path(Path(str(label.get("image_path", ""))))
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[warning] skipping {case_id}; image not readable: {display_path(image_path)}")
            continue

        start = time.perf_counter()
        polygon = ego_label_to_polygon(label, image_w=image.shape[1], image_h=image.shape[0])
        gt_mask = polygon_to_mask(polygon, image.shape[0], image.shape[1])
        pred_mask = model.predict_mask(image)
        has_pred = pred_mask is not None and bool(np.any(pred_mask))
        if pred_mask is None:
            pred_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        work_pred = cleanup_binary_mask(pred_mask)

        gt_candidates = extract_centerline_candidates(
            gt_mask,
            mode="ego_track",
            image_shape=image.shape,
            max_candidates=5,
            apply_geometry_refinement=True,
            component_aware=True,
        )
        pred_candidates = extract_centerline_candidates(
            work_pred,
            mode="ego_track",
            image_shape=image.shape,
            max_candidates=5,
            apply_geometry_refinement=True,
            component_aware=True,
        )
        gt_centerline = gt_candidates[0] if gt_candidates else None
        pred_centerline = pred_candidates[0] if pred_candidates else None
        runtime_ms = (time.perf_counter() - start) * 1000.0

        rows.append(
            {
                "case_id": case_id,
                "image_path": relative_posix(image_path),
                "has_gt": bool(np.any(gt_mask)),
                "has_pred": has_pred,
                "mask_iou": fmt(binary_mask_iou(gt_mask, pred_mask)),
                "has_gt_centerline": gt_centerline is not None,
                "has_pred_centerline": pred_centerline is not None,
                "centerline_delta": fmt(centerline_delta(pred_centerline, gt_centerline, image.shape[1])),
                "bottom_center_error": fmt(
                    bottom_center_error(pred_centerline.points, image.shape[1])
                    if pred_centerline is not None
                    else float("nan")
                ),
                "zigzag_ratio": fmt(zigzag_ratio(pred_centerline.points) if pred_centerline is not None else float("nan")),
                "runtime_ms": fmt(runtime_ms),
            }
        )

    write_csv(out_csv, FRAME_FIELDS, rows)
    write_csv(summary_csv, SUMMARY_FIELDS, [summarize(rows)])
    print(f"wrote: {display_path(out_csv)}")
    print(f"summary: {display_path(summary_csv)}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ego-track YOLO pipeline against manual labels.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--labels", type=Path, default=PROJECT_ROOT / "data" / "hard_cases" / "labels" / "ego_track_labels_labelstudio.json")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "logs" / "eval_ego_track_pipeline.csv")
    parser.add_argument("--device", default="0")
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    return parser.parse_args()


def polygon_to_mask(polygon: list[list[float]], image_h: int, image_w: int) -> np.ndarray:
    mask = np.zeros((int(image_h), int(image_w)), dtype=np.uint8)
    if len(polygon) < 3:
        return mask
    pts = np.rint(np.asarray(polygon, dtype=np.float32)).astype(np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, image_w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, image_h - 1)
    cv2.fillPoly(mask, [pts.reshape(-1, 1, 2)], 1)
    return mask


def binary_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a) > 0
    b = np.asarray(mask_b) > 0
    if a.shape != b.shape:
        b = cv2.resize(b.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return float("nan")
    return float(np.logical_and(a, b).sum() / union)


def centerline_delta(pred: CenterlineCandidate | None, gt: CenterlineCandidate | None, image_w: int) -> float:
    if pred is None or gt is None or image_w <= 0:
        return float("nan")
    delta = centerline_jitter(pred.points, gt.points)
    return float(delta / image_w) if np.isfinite(delta) else float("nan")


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    runtimes = [as_float(row["runtime_ms"]) for row in rows]
    mean_runtime = nanmean(runtimes)
    return {
        "num_cases": len(rows),
        "pred_available_rate": fmt(np.mean([as_bool(row["has_pred"]) for row in rows]) if rows else float("nan")),
        "mean_mask_iou": fmt(nanmean([as_float(row["mask_iou"]) for row in rows])),
        "mean_centerline_delta": fmt(nanmean([as_float(row["centerline_delta"]) for row in rows])),
        "mean_bottom_center_error": fmt(nanmean([as_float(row["bottom_center_error"]) for row in rows])),
        "mean_zigzag_ratio": fmt(nanmean([as_float(row["zigzag_ratio"]) for row in rows])),
        "mean_runtime_ms": fmt(mean_runtime),
        "fps": fmt(1000.0 / mean_runtime if mean_runtime and np.isfinite(mean_runtime) else float("nan")),
    }


def empty_summary() -> dict[str, object]:
    return {
        "num_cases": 0,
        "pred_available_rate": "",
        "mean_mask_iou": "",
        "mean_centerline_delta": "",
        "mean_bottom_center_error": "",
        "mean_zigzag_ratio": "",
        "mean_runtime_ms": "",
        "fps": "",
    }


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return "" if not np.isfinite(number) else f"{number:.6f}"


def as_float(value) -> float:
    if value in ("", None):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def as_bool(value) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def nanmean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def relative_posix(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def display_path(path: Path) -> str:
    return relative_posix(path)


if __name__ == "__main__":
    raise SystemExit(main())
