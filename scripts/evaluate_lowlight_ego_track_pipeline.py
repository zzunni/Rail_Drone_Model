"""Evaluate ego-track YOLO robustness under synthetic low-light transforms."""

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
from latrack.coco_utils import overlay_mask  # noqa: E402
from latrack.ego_utils import ego_label_to_polygon, is_completed_ego_label, load_ego_labels  # noqa: E402
from latrack.geometry_constraints import cleanup_binary_mask  # noqa: E402
from latrack.lowlight import apply_lowlight_transform, compute_lowlight_stats  # noqa: E402
from latrack.metrics import bottom_center_error, centerline_jitter, zigzag_ratio  # noqa: E402
from latrack.segmentation_model import RailSegmentationModel  # noqa: E402


FRAME_FIELDS = [
    "case_id",
    "image_path",
    "severity",
    "has_pred",
    "mask_iou",
    "pred_mask_area_ratio",
    "gt_mask_area_ratio",
    "centerline_available",
    "bottom_center_error",
    "centerline_delta",
    "zigzag_ratio",
    "runtime_ms",
    "mean_luminance",
    "std_luminance",
    "min_luminance",
    "max_luminance",
    "dark_pixel_ratio",
    "contrast_score",
]
SUMMARY_FIELDS = [
    "severity",
    "num_cases",
    "pred_available_rate",
    "mean_mask_iou",
    "mean_bottom_center_error",
    "mean_centerline_delta",
    "mean_zigzag_ratio",
    "mean_pred_mask_area_ratio",
    "mean_runtime_ms",
    "fps",
]


def main() -> int:
    args = parse_args()
    weights = resolve_path(Path(args.weights))
    labels_path = resolve_path(args.labels)
    out_csv = resolve_path(args.out)
    summary_csv = out_csv.with_name(f"{out_csv.stem}_summary{out_csv.suffix}")
    visual_root = PROJECT_ROOT / "outputs" / "images" / "step9_lowlight" / "eval_ego_track"

    if not weights.is_file():
        print(f"ERROR: YOLO weights not found: {display_path(weights)}")
        return 1
    if not labels_path.is_file():
        print(f"ERROR: ego labels not found: {display_path(labels_path)}")
        return 1

    payload = load_ego_labels(labels_path)
    completed = [
        (str(case_id), label)
        for case_id, label in payload.get("labels", {}).items()
        if isinstance(label, dict) and is_completed_ego_label(label)
    ]
    if args.max_frames:
        completed = completed[: args.max_frames]
    if not completed:
        print("No completed ego labels found. Please label ego_corridor or ego_centerline first.")
        write_csv(out_csv, FRAME_FIELDS, [])
        write_csv(summary_csv, SUMMARY_FIELDS, [])
        return 0

    model = RailSegmentationModel(str(weights), device=args.device, conf=args.conf, imgsz=args.imgsz, iou=args.iou)
    rows: list[dict[str, object]] = []

    for case_index, (case_id, label) in enumerate(completed):
        image_path = resolve_path(Path(str(label.get("image_path", ""))))
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[warning] skipping {case_id}; image not readable: {display_path(image_path)}")
            continue
        gt_polygon = ego_label_to_polygon(label, image.shape[1], image.shape[0])
        gt_mask = polygon_to_mask(gt_polygon, image.shape[0], image.shape[1])
        gt_candidates = extract_centerline_candidates(
            gt_mask,
            mode="ego_track",
            image_shape=image.shape,
            max_candidates=5,
            apply_geometry_refinement=True,
            component_aware=True,
        )
        gt_centerline = gt_candidates[0] if gt_candidates else None

        for severity in args.severities:
            lowlight_image = apply_lowlight_transform(
                image,
                severity=int(severity),
                seed=args.seed + case_index * 101 + int(severity),
                mode=args.mode,
            )
            start = time.perf_counter()
            pred_mask = model.predict_mask(lowlight_image)
            has_pred = pred_mask is not None and bool(np.any(pred_mask))
            if pred_mask is None:
                pred_mask = np.zeros(image.shape[:2], dtype=np.uint8)
            work_pred = cleanup_binary_mask(pred_mask)
            pred_candidates = extract_centerline_candidates(
                work_pred,
                mode="ego_track",
                image_shape=image.shape,
                max_candidates=5,
                apply_geometry_refinement=True,
                component_aware=True,
            )
            pred_centerline = pred_candidates[0] if pred_candidates else None
            runtime_ms = (time.perf_counter() - start) * 1000.0
            stats = compute_lowlight_stats(lowlight_image)
            row = {
                "case_id": case_id,
                "image_path": relative_posix(image_path),
                "severity": int(severity),
                "has_pred": has_pred,
                "mask_iou": fmt(binary_mask_iou(gt_mask, pred_mask)),
                "pred_mask_area_ratio": fmt(mask_area_ratio(pred_mask)),
                "gt_mask_area_ratio": fmt(mask_area_ratio(gt_mask)),
                "centerline_available": pred_centerline is not None,
                "bottom_center_error": fmt(
                    bottom_center_error(pred_centerline.points, image.shape[1])
                    if pred_centerline is not None
                    else float("nan")
                ),
                "centerline_delta": fmt(centerline_delta(pred_centerline, gt_centerline, image.shape[1])),
                "zigzag_ratio": fmt(zigzag_ratio(pred_centerline.points) if pred_centerline is not None else float("nan")),
                "runtime_ms": fmt(runtime_ms),
                **{key: fmt(value) for key, value in stats.items()},
            }
            rows.append(row)
            save_visual(visual_root, case_id, lowlight_image, gt_polygon, pred_mask, pred_centerline, row, int(severity))

    summary_rows = [summarize(severity, [row for row in rows if int(row["severity"]) == int(severity)]) for severity in args.severities]
    write_csv(out_csv, FRAME_FIELDS, rows)
    write_csv(summary_csv, SUMMARY_FIELDS, summary_rows)
    print(f"wrote: {display_path(out_csv)}")
    print(f"summary: {display_path(summary_csv)}")
    print(f"visuals: {display_path(visual_root)}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ego-track model under synthetic low light.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--labels", type=Path, default=PROJECT_ROOT / "data" / "hard_cases" / "labels" / "ego_track_labels_labelstudio.json")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "logs" / "eval_lowlight_ego_track_v1.csv")
    parser.add_argument("--device", default="0")
    parser.add_argument("--severities", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--mode", default="mixed", choices=["exposure", "gamma", "noise", "vignette", "glare", "blur", "mixed"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def save_visual(
    visual_root: Path,
    case_id: str,
    image: np.ndarray,
    gt_polygon: list[list[float]],
    pred_mask: np.ndarray,
    pred_centerline: CenterlineCandidate | None,
    row: dict[str, object],
    severity: int,
) -> None:
    out_dir = visual_root / f"severity_{severity}"
    out_dir.mkdir(parents=True, exist_ok=True)
    preview = overlay_mask(image, pred_mask, color=(0, 255, 0), alpha=0.28)
    if len(gt_polygon) >= 3:
        pts = np.rint(np.asarray(gt_polygon, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(preview, [pts], True, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.polylines(preview, [pts], True, (0, 255, 255), 1, cv2.LINE_AA)
    if pred_centerline is not None:
        draw_polyline(preview, pred_centerline.points, (0, 190, 255), 4)
    lines = [
        f"severity={severity} case={case_id}",
        f"has_pred={row['has_pred']} iou={row['mask_iou']} bce={row['bottom_center_error']}",
        f"delta={row['centerline_delta']} zigzag={row['zigzag_ratio']} runtime={row['runtime_ms']}ms",
    ]
    for index, text in enumerate(lines):
        draw_text(preview, text, (10, 22 + index * 19), (0, 190, 255))
    cv2.imwrite(str(out_dir / f"{case_id}_severity_{severity}.jpg"), preview)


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


def mask_area_ratio(mask: np.ndarray) -> float:
    if mask is None or mask.size == 0:
        return float("nan")
    return float(np.mean(np.asarray(mask) > 0))


def centerline_delta(pred: CenterlineCandidate | None, gt: CenterlineCandidate | None, image_w: int) -> float:
    if pred is None or gt is None or image_w <= 0:
        return float("nan")
    delta = centerline_jitter(pred.points, gt.points)
    return float(delta / image_w) if np.isfinite(delta) else float("nan")


def summarize(severity: int, rows: list[dict[str, object]]) -> dict[str, object]:
    runtimes = [as_float(row["runtime_ms"]) for row in rows]
    mean_runtime = nanmean(runtimes)
    return {
        "severity": severity,
        "num_cases": len(rows),
        "pred_available_rate": fmt(np.mean([as_bool(row["has_pred"]) for row in rows]) if rows else float("nan")),
        "mean_mask_iou": fmt(nanmean([as_float(row["mask_iou"]) for row in rows])),
        "mean_bottom_center_error": fmt(nanmean([as_float(row["bottom_center_error"]) for row in rows])),
        "mean_centerline_delta": fmt(nanmean([as_float(row["centerline_delta"]) for row in rows])),
        "mean_zigzag_ratio": fmt(nanmean([as_float(row["zigzag_ratio"]) for row in rows])),
        "mean_pred_mask_area_ratio": fmt(nanmean([as_float(row["pred_mask_area_ratio"]) for row in rows])),
        "mean_runtime_ms": fmt(mean_runtime),
        "fps": fmt(1000.0 / mean_runtime if mean_runtime and np.isfinite(mean_runtime) else float("nan")),
    }


def draw_polyline(image: np.ndarray, points: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return
    pts = np.rint(pts).astype(np.int32)
    for p1, p2 in zip(pts[:-1], pts[1:]):
        cv2.line(image, tuple(p1), tuple(p2), color, thickness, cv2.LINE_AA)


def draw_text(image: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)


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
