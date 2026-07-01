"""Test the LATRack illumination router on images or video."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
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

from latrack.illumination_router import IlluminationRouter  # noqa: E402


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
CSV_FIELDS = [
    "frame_id",
    "source_path",
    "mean_y",
    "std_y",
    "dark_ratio",
    "bright_ratio",
    "contrast_score",
    "lowlight_score",
    "raw_label",
    "mode",
    "selected_model",
]


def main() -> int:
    args = parse_args()
    source = resolve_path(args.source)
    out_path = resolve_path(args.out)
    preview_dir = resolve_path(args.preview_dir) if args.preview_dir else None

    if not source.exists():
        print(f"ERROR: source not found: {display_path(source)}")
        return 1

    router = IlluminationRouter(use_hysteresis=parse_bool(args.use_hysteresis))
    rows = process_video(source, router, args, preview_dir) if is_video(source) else process_images(source, router, args, preview_dir)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print_summary(rows)
    print(f"csv: {display_path(out_path)}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test illumination router on images or video.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "logs" / "illumination_router_test.csv")
    parser.add_argument("--preview-dir", type=Path, default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--use-hysteresis", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    return parser.parse_args()


def process_images(
    source: Path,
    router: IlluminationRouter,
    args: argparse.Namespace,
    preview_dir: Path | None,
) -> list[dict[str, object]]:
    image_paths = list_source_images(source)
    stride = max(1, int(args.stride))
    image_paths = image_paths[::stride]
    if args.max_frames:
        image_paths = image_paths[: args.max_frames]

    rows = []
    for frame_id, image_path in enumerate(image_paths):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[warning] could not read: {display_path(image_path)}")
            continue
        state, stats = router.update(image)
        rows.append(make_row(frame_id, relative_or_name(image_path), stats, state))
        save_preview_if_requested(preview_dir, frame_id, image_path.stem, image, stats, state)
    return rows


def process_video(
    source: Path,
    router: IlluminationRouter,
    args: argparse.Namespace,
    preview_dir: Path | None,
) -> list[dict[str, object]]:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {display_path(source)}")

    rows = []
    stride = max(1, int(args.stride))
    frame_index = 0
    kept_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % stride != 0:
            frame_index += 1
            continue
        if args.max_frames and kept_index >= args.max_frames:
            break
        state, stats = router.update(frame)
        source_name = f"{relative_or_name(source)}:{frame_index}"
        rows.append(make_row(frame_index, source_name, stats, state))
        save_preview_if_requested(preview_dir, frame_index, f"{source.stem}_{frame_index:06d}", frame, stats, state)
        frame_index += 1
        kept_index += 1

    capture.release()
    return rows


def make_row(frame_id: int, source_path: str, stats, state) -> dict[str, object]:
    return {
        "frame_id": frame_id,
        "source_path": source_path,
        "mean_y": f"{stats.mean_y:.6f}",
        "std_y": f"{stats.std_y:.6f}",
        "dark_ratio": f"{stats.dark_ratio:.6f}",
        "bright_ratio": f"{stats.bright_ratio:.6f}",
        "contrast_score": f"{stats.contrast_score:.6f}",
        "lowlight_score": f"{stats.lowlight_score:.6f}",
        "raw_label": stats.raw_label,
        "mode": state.mode,
        "selected_model": state.selected_model,
    }


def save_preview_if_requested(
    preview_dir: Path | None,
    frame_id: int,
    stem: str,
    image: np.ndarray,
    stats,
    state,
) -> None:
    if preview_dir is None:
        return
    preview_dir.mkdir(parents=True, exist_ok=True)
    preview = image.copy()
    lines = [
        f"frame={frame_id} raw={stats.raw_label} mode={state.mode}",
        f"model={state.selected_model} score={stats.lowlight_score:.3f}",
        f"mean_y={stats.mean_y:.1f} dark={stats.dark_ratio:.2f} contrast={stats.contrast_score:.2f}",
    ]
    for index, text in enumerate(lines):
        draw_text(preview, text, (10, 24 + index * 22))
    out_path = preview_dir / f"{frame_id:06d}_{safe_stem(stem)}_illumination.jpg"
    cv2.imwrite(str(out_path), preview)


def print_summary(rows: list[dict[str, object]]) -> None:
    raw_counts = Counter(str(row["raw_label"]) for row in rows)
    mode_counts = Counter(str(row["mode"]) for row in rows)
    selected_counts = Counter(str(row["selected_model"]) for row in rows)
    switches = 0
    previous_mode = None
    for row in rows:
        mode = str(row["mode"])
        if previous_mode is not None and mode != previous_mode:
            switches += 1
        previous_mode = mode
    scores = [float(row["lowlight_score"]) for row in rows] if rows else []
    mean_score = float(np.mean(scores)) if scores else float("nan")

    print(f"num_frames: {len(rows)}")
    print(f"raw_label counts: {dict(raw_counts)}")
    print(f"mode counts: {dict(mode_counts)}")
    print(f"selected_model counts: {dict(selected_counts)}")
    print(f"mode_switch_count: {switches}")
    print(f"mean_lowlight_score: {mean_score:.6f}" if np.isfinite(mean_score) else "mean_lowlight_score: nan")


def list_source_images(source: Path) -> list[Path]:
    if source.is_file() and source.suffix.lower() in IMAGE_EXTENSIONS:
        return [source]
    if source.is_dir():
        direct = [path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
        if direct:
            return sorted(direct)
        return sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    return []


def draw_text(image: np.ndarray, text: str, origin: tuple[int, int]) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 190, 255), 1, cv2.LINE_AA)


def is_video(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS


def parse_bool(value: str) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def relative_or_name(path: Path) -> str:
    return display_path(path)


def safe_stem(value: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in str(value)).strip("_")


if __name__ == "__main__":
    raise SystemExit(main())
