"""Predict rail segmentation masks for images and save mask previews."""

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

import numpy as np  # noqa: E402

from latrack.coco_utils import overlay_mask  # noqa: E402
from latrack.segmentation_model import RailSegmentationModel  # noqa: E402


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main() -> None:
    args = parse_args()
    source = resolve_path(args.source)
    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)

    model = RailSegmentationModel(args.weights, device=args.device, conf=args.conf, imgsz=args.imgsz)
    image_paths = list_source_images(source)
    processed = 0
    with_masks = 0

    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[warning] could not read: {image_path}")
            continue
        mask = model.predict_mask(image)
        if mask is None:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
        else:
            with_masks += 1

        overlay = overlay_mask(image, mask, color=(0, 255, 0), alpha=0.35)
        safe = safe_stem(image_path)
        cv2.imwrite(str(out_dir / "overlays" / f"{safe}_overlay.jpg"), overlay)
        cv2.imwrite(str(out_dir / "masks" / f"{safe}_mask.png"), (mask > 0).astype(np.uint8) * 255)
        processed += 1

    print(f"Processed {processed} image(s); masks predicted for {with_masks}.")
    print(f"Outputs: {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict rail segmentation masks for images.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "images" / "predicted_masks")
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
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
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in path.stem)


if __name__ == "__main__":
    main()
