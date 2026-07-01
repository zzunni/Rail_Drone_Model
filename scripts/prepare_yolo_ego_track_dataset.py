"""Prepare a one-class YOLO ego-track segmentation dataset."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from latrack.ego_dataset import convert_ego_labels_to_yolo  # noqa: E402


def main() -> int:
    args = parse_args()
    labels_path = resolve_path(args.labels)
    output_root = resolve_path(args.output)

    if not labels_path.is_file():
        print(f"ERROR: ego label JSON not found: {display_path(labels_path)}")
        return 1

    if args.overwrite and output_root.exists():
        if not is_safe_overwrite_target(output_root):
            print(f"ERROR: refusing to overwrite unsafe output path: {display_path(output_root)}")
            return 1
        shutil.rmtree(output_root)
        print(f"Removed existing output directory: {display_path(output_root)}")

    try:
        convert_ego_labels_to_yolo(
            labels_json=labels_path,
            output_root=output_root,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            default_width_px=args.default_width_px,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1

    print(f"YOLO ego-track dataset: {display_path(output_root)}")
    print(f"data.yaml: {display_path(output_root / 'data.yaml')}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare YOLO ego-track segmentation dataset.")
    parser.add_argument(
        "--labels",
        type=Path,
        default=PROJECT_ROOT / "data" / "hard_cases" / "labels" / "ego_track_labels_labelstudio.json",
        help="Path to ingested ego-track label JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "yolo_ego_track_v1",
        help="Output YOLO dataset root.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--default-width-px", type=float, default=80.0)
    parser.add_argument("--overwrite", action="store_true", help="Remove the output dataset directory before writing.")
    return parser.parse_args()


def is_safe_overwrite_target(path: Path) -> bool:
    resolved = path.resolve()
    project_root = PROJECT_ROOT.resolve()
    protected = {
        project_root,
        (project_root / "data").resolve(),
        (project_root / "data" / "raw").resolve(),
        (project_root / "data" / "hard_cases").resolve(),
        (project_root / "src").resolve(),
        (project_root / "scripts").resolve(),
    }
    if resolved in protected:
        return False
    try:
        resolved.relative_to(project_root)
    except ValueError:
        return False
    return True


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


if __name__ == "__main__":
    raise SystemExit(main())
