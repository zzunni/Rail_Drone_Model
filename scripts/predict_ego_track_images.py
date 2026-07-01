"""Predict ego-track YOLO masks for images and save previews."""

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

from latrack.coco_utils import overlay_mask  # noqa: E402
from latrack.segmentation_model import RailSegmentationModel  # noqa: E402


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main() -> int:
    args = parse_args()
    source = resolve_path(args.source)
    out_dir = resolve_path(args.out)
    mask_dir = out_dir / "masks"
    overlay_dir = out_dir / "overlays"
    mask_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    weights = resolve_path(Path(args.weights))
    if not weights.is_file():
        print(f"ERROR: YOLO weights not found: {display_path(weights)}")
        return 1

    image_paths = list_source_images(source)
    if not image_paths:
        print(f"ERROR: no images found in source: {display_path(source)}")
        return 1

    model = RailSegmentationModel(str(weights), device=args.device, conf=args.conf, imgsz=args.imgsz, iou=args.iou)
    total = 0
    with_prediction = 0

    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[warning] could not read: {display_path(image_path)}")
            continue

        mask = model.predict_mask(image)
        has_prediction = mask is not None and bool(np.any(mask))
        if has_prediction:
            with_prediction += 1
        else:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)

        preview = overlay_mask(image, mask, color=(0, 255, 0), alpha=0.35)
        if not has_prediction:
            draw_text(preview, "no prediction", (12, 28), (0, 190, 255))

        safe = safe_stem(image_path)
        cv2.imwrite(str(mask_dir / f"{safe}_mask.png"), (mask > 0).astype(np.uint8))
        cv2.imwrite(str(overlay_dir / f"{safe}_overlay.jpg"), preview)
        total += 1

    print(f"total images: {total}")
    print(f"images with prediction: {with_prediction}")
    print(f"images without prediction: {total - with_prediction}")
    print(f"output folder: {display_path(out_dir)}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict ego-track segmentation masks for images.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "images" / "ego_track_predictions")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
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


def draw_text(image: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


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
