"""Preview Step 9 synthetic low-light transforms for image folders."""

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

from latrack.lowlight import apply_lowlight_transform, compute_lowlight_stats, make_lowlight_grid  # noqa: E402


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main() -> int:
    args = parse_args()
    source = resolve_path(args.source)
    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list_source_images(source)
    if args.max_images:
        image_paths = image_paths[: args.max_images]
    if not image_paths:
        print(f"ERROR: no images found: {display_path(source)}")
        return 1

    saved = 0
    for index, image_path in enumerate(image_paths):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[warning] could not read: {display_path(image_path)}")
            continue
        grid = make_lowlight_grid(image, severities=[0, 1, 2, 3, 4], mode=args.mode)
        out_path = out_dir / f"{index:04d}_{safe_stem(image_path)}_lowlight_grid.jpg"
        cv2.imwrite(str(out_path), grid)
        saved += 1
        stats_text = []
        for severity in [0, 1, 2, 3, 4]:
            transformed = apply_lowlight_transform(image, severity=severity, seed=args.seed + index * 31 + severity, mode=args.mode)
            stats = compute_lowlight_stats(transformed)
            stats_text.append(f"s{severity}:mean={stats['mean_luminance']:.1f},dark={stats['dark_pixel_ratio']:.2f}")
        print(f"saved: {display_path(out_path)} | " + " | ".join(stats_text))

    print(f"preview images saved: {saved}")
    print(f"output folder: {display_path(out_dir)}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview synthetic low-light transformations.")
    parser.add_argument("--source", type=Path, default=PROJECT_ROOT / "data" / "hard_cases" / "images")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "images" / "step9_lowlight" / "preview_transforms")
    parser.add_argument("--max-images", type=int, default=30)
    parser.add_argument("--mode", default="mixed", choices=["exposure", "gamma", "noise", "vignette", "glare", "blur", "mixed"])
    parser.add_argument("--seed", type=int, default=42)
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


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def safe_stem(path: Path) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in path.stem).strip("_")


if __name__ == "__main__":
    raise SystemExit(main())
