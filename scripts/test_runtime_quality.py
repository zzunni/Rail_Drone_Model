"""Test runtime mask and centerline quality scoring on YOLO predictions."""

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
except ImportError as exc:  # pragma: no cover
    venv_python = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_python.is_file() and Path(sys.executable).resolve() != venv_python.resolve():
        os.execv(str(venv_python), [str(venv_python), *sys.argv])
    raise SystemExit("OpenCV is required. Activate the project virtual environment first.") from exc

import numpy as np  # noqa: E402

from latrack.coco_utils import overlay_mask  # noqa: E402
from latrack.runtime_quality import compute_prediction_quality  # noqa: E402


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CSV_FIELDS = [
    "image_path",
    "has_mask",
    "conf",
    "area_ratio",
    "num_components",
    "largest_component_ratio",
    "vertical_extent_ratio",
    "bottom_support_ratio",
    "center_bottom_distance_norm",
    "has_centerline",
    "num_points",
    "zigzag_score",
    "curvature_score",
    "total_quality_score",
    "is_reliable",
    "failure_reasons",
]


def main() -> int:
    args = parse_args()
    source = resolve_path(args.source)
    weights = resolve_path(args.weights)
    out_path = resolve_path(args.out)
    preview_dir = resolve_path(args.preview_dir) if args.preview_dir else None

    if not weights.is_file():
        print(f"ERROR: weights not found: {display_path(weights)}")
        return 1
    if not source.exists():
        print(f"ERROR: source not found: {display_path(source)}")
        return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics is required to run this test script.")
        return 1

    image_paths = list_source_images(source)
    if args.max_images:
        image_paths = image_paths[: args.max_images]
    if not image_paths:
        print(f"ERROR: no images found: {display_path(source)}")
        return 1

    model = YOLO(str(weights))
    rows = []
    previous_centerline = None

    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[warning] could not read: {display_path(image_path)}")
            continue

        mask, conf = predict_best_mask(model, image, args)
        quality = compute_prediction_quality(mask, image.shape, confidence=conf, previous_centerline=previous_centerline)
        mask_quality = quality["mask_quality"]
        centerline = quality["centerline"]
        centerline_quality = quality["centerline_quality"]
        if centerline_quality.has_centerline:
            previous_centerline = centerline

        failure_reasons = sorted(set(mask_quality.failure_reasons + centerline_quality.failure_reasons))
        rows.append(
            {
                "image_path": relative_path(image_path),
                "has_mask": mask_quality.has_mask,
                "conf": fmt(conf),
                "area_ratio": fmt(mask_quality.area_ratio),
                "num_components": mask_quality.num_components,
                "largest_component_ratio": fmt(mask_quality.largest_component_ratio),
                "vertical_extent_ratio": fmt(mask_quality.vertical_extent_ratio),
                "bottom_support_ratio": fmt(mask_quality.bottom_support_ratio),
                "center_bottom_distance_norm": fmt(mask_quality.center_bottom_distance_norm),
                "has_centerline": centerline_quality.has_centerline,
                "num_points": centerline_quality.num_points,
                "zigzag_score": fmt(centerline_quality.zigzag_score),
                "curvature_score": fmt(centerline_quality.curvature_score),
                "total_quality_score": fmt(quality["total_quality_score"]),
                "is_reliable": quality["is_reliable"],
                "failure_reasons": ";".join(failure_reasons),
            }
        )

        if preview_dir is not None:
            save_preview(preview_dir, image_path, image, mask, centerline, quality, failure_reasons)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print_summary(rows)
    print(f"csv: {display_path(out_path)}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test runtime quality scoring on YOLO segmentation predictions.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "logs" / "runtime_quality_test.csv")
    parser.add_argument("--preview-dir", type=Path, default=None)
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=640)
    return parser.parse_args()


def predict_best_mask(model, image: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray | None, float | None]:
    results = model.predict(
        source=image,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        verbose=False,
    )
    if not results:
        return None, None
    result = results[0]
    if result.masks is None or result.masks.data is None or result.boxes is None:
        return None, None

    confidences = result.boxes.conf.detach().cpu().numpy() if result.boxes.conf is not None else np.empty((0,))
    masks = result.masks.data.detach().cpu().numpy()
    if masks.size == 0:
        return None, None
    best_index = int(np.argmax(confidences)) if confidences.size else 0
    raw_mask = (masks[best_index] > 0.5).astype(np.uint8)
    if raw_mask.shape[:2] != image.shape[:2]:
        raw_mask = cv2.resize(raw_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    conf = float(confidences[best_index]) if best_index < confidences.size else None
    return (raw_mask > 0).astype(np.uint8), conf


def save_preview(
    preview_dir: Path,
    image_path: Path,
    image: np.ndarray,
    mask: np.ndarray | None,
    centerline: np.ndarray,
    quality: dict,
    failure_reasons: list[str],
) -> None:
    preview_dir.mkdir(parents=True, exist_ok=True)
    mask_for_overlay = np.zeros(image.shape[:2], dtype=np.uint8) if mask is None else (np.asarray(mask) > 0).astype(np.uint8)
    preview = overlay_mask(image, mask_for_overlay, color=(0, 255, 0), alpha=0.30)
    draw_centerline(preview, centerline)
    lines = [
        f"quality={quality['total_quality_score']:.3f} reliable={quality['is_reliable']}",
        f"mask={quality['mask_quality'].score:.3f} centerline={quality['centerline_quality'].score:.3f}",
        "failures=" + (";".join(failure_reasons) if failure_reasons else "none"),
    ]
    for index, line in enumerate(lines):
        draw_text(preview, line, (10, 24 + 22 * index))
    out_path = preview_dir / f"{safe_stem(image_path)}_runtime_quality.jpg"
    cv2.imwrite(str(out_path), preview)


def draw_centerline(image: np.ndarray, centerline: np.ndarray) -> None:
    points = np.asarray(centerline, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 2:
        return
    points = np.rint(points).astype(np.int32)
    for p1, p2 in zip(points[:-1], points[1:]):
        cv2.line(image, tuple(p1), tuple(p2), (0, 190, 255), 4, cv2.LINE_AA)


def draw_text(image: np.ndarray, text: str, origin: tuple[int, int]) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 190, 255), 1, cv2.LINE_AA)


def print_summary(rows: list[dict[str, object]]) -> None:
    num_images = len(rows)
    mask_available_rate = mean_bool(rows, "has_mask")
    centerline_available_rate = mean_bool(rows, "has_centerline")
    reliable_rate = mean_bool(rows, "is_reliable")
    quality_scores = [float(row["total_quality_score"]) for row in rows] if rows else []
    area_ratios = [float(row["area_ratio"]) for row in rows] if rows else []
    print(f"num_images: {num_images}")
    print(f"mask_available_rate: {float(np.mean(mask_available_rate)):.6f}" if mask_available_rate else "mask_available_rate: nan")
    print(
        f"centerline_available_rate: {float(np.mean(centerline_available_rate)):.6f}"
        if centerline_available_rate
        else "centerline_available_rate: nan"
    )
    print(f"reliable_rate: {float(np.mean(reliable_rate)):.6f}" if reliable_rate else "reliable_rate: nan")
    print(f"mean_quality_score: {float(np.mean(quality_scores)):.6f}" if quality_scores else "mean_quality_score: nan")
    print(f"mean_area_ratio: {float(np.mean(area_ratios)):.6f}" if area_ratios else "mean_area_ratio: nan")


def mean_bool(rows: list[dict[str, object]], key: str) -> list[bool]:
    return [str(row[key]).lower() in {"true", "1"} for row in rows]


def list_source_images(source: Path) -> list[Path]:
    if source.is_file() and source.suffix.lower() in IMAGE_EXTENSIONS:
        return [source]
    if source.is_dir():
        direct = [path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
        if direct:
            return sorted(direct)
        return sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    return []


def fmt(value) -> str:
    if value is None:
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return "" if not np.isfinite(number) else f"{number:.6f}"


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def relative_path(path: Path) -> str:
    return display_path(path)


def safe_stem(path: Path) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in path.stem).strip("_")


if __name__ == "__main__":
    raise SystemExit(main())
