"""Preview raw versus geometry-constrained centerline refinement."""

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

from latrack.centerline import draw_centerline_candidates, extract_centerline_candidates  # noqa: E402
from latrack.coco_utils import overlay_mask  # noqa: E402
from latrack.geometry_constraints import cleanup_binary_mask, score_physical_plausibility  # noqa: E402
from latrack.segmentation_model import RailSegmentationModel  # noqa: E402


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main() -> None:
    args = parse_args()
    source = resolve_path(args.source)
    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = RailSegmentationModel(args.weights, device=args.device, conf=args.conf, imgsz=args.imgsz)
    image_paths = list_source_images(source)
    if args.max_images:
        image_paths = image_paths[: args.max_images]

    saved = 0
    for index, image_path in enumerate(image_paths):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[warning] could not read: {image_path}")
            continue

        mask = model.predict_mask(image)
        if mask is None:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cleaned = cleanup_binary_mask(mask)

        raw_candidates = extract_centerline_candidates(
            mask,
            mode=args.mode,
            image_shape=image.shape,
            max_candidates=args.max_candidates,
            target_x_ratio=args.target_x_ratio,
            apply_geometry_refinement=False,
            component_aware=False,
        )
        refined_candidates = extract_centerline_candidates(
            cleaned,
            mode=args.mode,
            image_shape=image.shape,
            max_candidates=args.max_candidates,
            target_x_ratio=args.target_x_ratio,
            apply_geometry_refinement=True,
            component_aware=True,
        )

        preview = make_preview(
            image,
            mask,
            cleaned,
            raw_candidates,
            refined_candidates,
            args.target_x_ratio,
            component_aware=True,
        )
        output_path = out_dir / f"{index:05d}_{safe_name(image_path.stem)}_geometry_refinement.jpg"
        cv2.imwrite(str(output_path), preview)
        saved += 1
        print(f"saved: {output_path.relative_to(PROJECT_ROOT)}")

    print(f"saved previews: {saved}")


def make_preview(
    image: np.ndarray,
    raw_mask: np.ndarray,
    refined_mask: np.ndarray,
    raw_candidates,
    refined_candidates,
    target_x_ratio: float,
    component_aware: bool,
) -> np.ndarray:
    raw = overlay_mask(image, raw_mask, color=(0, 255, 0), alpha=0.18)
    refined = overlay_mask(image, refined_mask, color=(0, 255, 0), alpha=0.18)
    raw = draw_centerline_candidates(raw, raw_candidates, max_draw=5)
    refined = draw_centerline_candidates(refined, refined_candidates, max_draw=5)

    raw_best = raw_candidates[0] if raw_candidates else None
    refined_best = refined_candidates[0] if refined_candidates else None
    raw_text = candidate_text("raw", raw_best, raw_mask, image.shape[1], image.shape[0], target_x_ratio)
    refined_text = candidate_text("refined", refined_best, refined_mask, image.shape[1], image.shape[0], target_x_ratio)
    _draw_text(raw, raw_text, (10, 24), (0, 190, 255))
    _draw_text(refined, refined_text, (10, 24), (0, 190, 255))
    _draw_text(refined, f"component_aware={str(component_aware).lower()}", (10, 48), (0, 190, 255))
    return np.hstack([raw, refined])


def candidate_text(prefix: str, candidate, mask: np.ndarray, image_w: int, image_h: int, target_x_ratio: float) -> str:
    if candidate is None:
        return f"{prefix}: no candidate"
    metadata = getattr(candidate, "metadata", {}) or {}
    if "physical_score" in metadata:
        physical = metadata.get("physical_score", "")
        reject = metadata.get("reject_reason", "")
    else:
        scores = score_physical_plausibility(candidate.points, mask, image_w, image_h, target_x_ratio)
        physical = scores.physical_score
        reject = scores.reject_reason
    return (
        f"{prefix}: {candidate.source} score={candidate.score:.2f} "
        f"physical={_fmt(physical)} reject={reject or 'none'}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview raw vs geometry-refined predicted-mask centerlines.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--mode", default="track_human")
    parser.add_argument("--out", type=Path, default=Path("outputs/images/geometry_refinement_preview"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-images", type=int, default=100)
    parser.add_argument("--max-candidates", type=int, default=5)
    parser.add_argument("--target-x-ratio", type=float, default=0.5)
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


def safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in str(value)).strip("_")


def _draw_text(image: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    cv2.putText(image, text[:150], origin, cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, text[:150], origin, cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)


def _fmt(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return "" if not np.isfinite(number) else f"{number:.3f}"


if __name__ == "__main__":
    main()
