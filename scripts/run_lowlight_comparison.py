"""Compare original and low-light-augmented ego-track models side by side."""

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
except ImportError as exc:  # pragma: no cover
    venv_python = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_python.is_file() and Path(sys.executable).resolve() != venv_python.resolve():
        os.execv(str(venv_python), [str(venv_python), *sys.argv])
    raise SystemExit("OpenCV is required. Activate the project virtual environment first.") from exc

import numpy as np  # noqa: E402

from latrack.centerline import extract_centerline_candidates  # noqa: E402
from latrack.coco_utils import overlay_mask  # noqa: E402
from latrack.geometry_constraints import cleanup_binary_mask  # noqa: E402
from latrack.lowlight import apply_lowlight_transform  # noqa: E402
from latrack.segmentation_model import RailSegmentationModel  # noqa: E402


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main() -> int:
    args = parse_args()
    model_a_path = resolve_path(Path(args.model_a))
    model_b_path = resolve_path(Path(args.model_b))
    source = resolve_path(args.source)
    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not model_a_path.is_file():
        print(f"ERROR: model A weights not found: {display_path(model_a_path)}")
        return 1
    if not model_b_path.is_file():
        print(f"ERROR: model B weights not found: {display_path(model_b_path)}")
        return 1

    images = list_source_images(source)
    if args.max_images:
        images = images[: args.max_images]
    if not images:
        print(f"ERROR: no images found: {display_path(source)}")
        return 1

    model_a = RailSegmentationModel(str(model_a_path), device=args.device, conf=args.conf, imgsz=args.imgsz, iou=args.iou)
    model_b = RailSegmentationModel(str(model_b_path), device=args.device, conf=args.conf, imgsz=args.imgsz, iou=args.iou)

    saved = 0
    for index, image_path in enumerate(images):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[warning] could not read: {display_path(image_path)}")
            continue
        for severity in args.severities:
            low = apply_lowlight_transform(image, severity=int(severity), seed=args.seed + index * 53 + int(severity), mode=args.mode)
            panel_input = resize_panel(low)
            draw_text(panel_input, f"input severity={severity}", (10, 24), (0, 190, 255))
            panel_a = predict_panel(low, model_a, f"A {Path(args.model_a).parents[1].name}", severity)
            panel_b = predict_panel(low, model_b, f"B {Path(args.model_b).parents[1].name}", severity)
            comparison = np.hstack([panel_input, panel_a, panel_b])
            out_path = out_dir / f"{index:04d}_{safe_stem(image_path)}_s{int(severity)}_comparison.jpg"
            cv2.imwrite(str(out_path), comparison)
            saved += 1
            print(f"saved: {display_path(out_path)}")

    print(f"comparison images saved: {saved}")
    print(f"output folder: {display_path(out_dir)}")
    return 0


def predict_panel(image: np.ndarray, model: RailSegmentationModel, label: str, severity: int) -> np.ndarray:
    mask = model.predict_mask(image)
    has_pred = mask is not None and bool(np.any(mask))
    if mask is None:
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
    work = cleanup_binary_mask(mask)
    candidates = extract_centerline_candidates(
        work,
        mode="ego_track",
        image_shape=image.shape,
        max_candidates=5,
        apply_geometry_refinement=True,
        component_aware=True,
    )
    panel = overlay_mask(image, mask, color=(0, 255, 0), alpha=0.30)
    if candidates:
        draw_polyline(panel, candidates[0].points, (0, 190, 255), 4)
    area_ratio = float(np.mean(mask > 0)) if mask.size else 0.0
    draw_text(panel, f"{label} severity={severity}", (10, 24), (0, 190, 255))
    draw_text(panel, f"has_pred={has_pred} area={area_ratio:.4f}", (10, 45), (0, 190, 255))
    draw_text(panel, f"centerline={'yes' if candidates else 'no'}", (10, 66), (0, 190, 255))
    return resize_panel(panel)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare ego-track models under synthetic low light.")
    parser.add_argument("--model-a", required=True)
    parser.add_argument("--model-b", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "images" / "step9_lowlight" / "model_comparison")
    parser.add_argument("--device", default="0")
    parser.add_argument("--severities", nargs="+", type=int, default=[0, 2, 3])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-images", type=int, default=50)
    parser.add_argument("--mode", default="mixed", choices=["exposure", "gamma", "noise", "vignette", "glare", "blur", "mixed"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resize_panel(image: np.ndarray, target_h: int = 300) -> np.ndarray:
    scale = target_h / max(1, image.shape[0])
    target_w = max(1, int(round(image.shape[1] * scale)))
    return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)


def draw_polyline(image: np.ndarray, points: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return
    pts = np.rint(pts).astype(np.int32)
    for p1, p2 in zip(pts[:-1], pts[1:]):
        cv2.line(image, tuple(p1), tuple(p2), color, thickness, cv2.LINE_AA)


def draw_text(image: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)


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


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def safe_stem(path: Path) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in path.stem).strip("_")


if __name__ == "__main__":
    raise SystemExit(main())
