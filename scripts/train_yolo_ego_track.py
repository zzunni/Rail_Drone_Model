"""Train a YOLO segmentation model for ego-track masks."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    args = parse_args()
    yolo_config_root = PROJECT_ROOT / "outputs" / ".ultralytics"
    yolo_config_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_config_root))

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        print("ERROR: ultralytics is required. Install requirements.txt first.")
        return 1

    data_path = resolve_path(args.data)
    if not data_path.is_file():
        print(f"ERROR: data.yaml not found: {display_path(data_path)}")
        return 1

    project = resolve_path(args.project)
    expected_save_dir = project / args.name
    best_path = expected_save_dir / "weights" / "best.pt"
    last_path = expected_save_dir / "weights" / "last.pt"

    print(f"Training data: {display_path(data_path)}")
    print(f"Model: {args.model}")
    print(f"Device: {parse_device(args.device)!r}")
    print(f"Project: {display_path(project)}")
    print(f"Expected best weights: {display_path(best_path)}")
    print(f"Expected last weights: {display_path(last_path)}")

    try:
        model = YOLO(args.model)
        results = model.train(
            data=str(data_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=parse_device(args.device),
            name=args.name,
            project=str(project),
            patience=args.patience,
            workers=args.workers,
            cache=args.cache,
            amp=args.amp,
            resume=args.resume,
            exist_ok=args.exist_ok,
            task="segment",
        )
    except Exception as exc:
        print(f"ERROR: ego-track YOLO training failed: {exc}")
        if "out of memory" in str(exc).lower() or ("cuda" in str(exc).lower() and "memory" in str(exc).lower()):
            print("Try reducing --batch or --imgsz, using --device cpu, or lowering --workers.")
        return 1

    save_dir = Path(getattr(results, "save_dir", expected_save_dir))
    print(f"Training finished. save_dir={display_path(save_dir)}")
    print(f"Best weights: {display_path(save_dir / 'weights' / 'best.pt')}")
    print(f"Last weights: {display_path(save_dir / 'weights' / 'last.pt')}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO ego-track segmentation.")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "processed" / "yolo_ego_track_v1" / "data.yaml")
    parser.add_argument("--model", default="yolov8n-seg.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", default="ego_track_yolo_v1")
    parser.add_argument("--project", type=Path, default=PROJECT_ROOT / "runs" / "seg")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--cache", type=parse_cache, default=False)
    parser.add_argument("--amp", type=str_to_bool, default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--exist-ok", action="store_true")
    return parser.parse_args()


def parse_device(device: str):
    value = str(device).strip().lower()
    if value == "cpu":
        return "cpu"
    if "," in value:
        return [int(part.strip()) for part in value.split(",") if part.strip()]
    try:
        return int(value)
    except ValueError:
        return device


def str_to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    lower = str(value).strip().lower()
    if lower in {"1", "true", "yes", "y", "on"}:
        return True
    if lower in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {value!r}")


def parse_cache(value):
    if isinstance(value, bool):
        return value
    lower = str(value).strip().lower()
    if lower in {"1", "true", "yes", "y", "on"}:
        return True
    if lower in {"0", "false", "no", "n", "off"}:
        return False
    if lower in {"ram", "disk"}:
        return lower
    raise argparse.ArgumentTypeError("Expected cache value: True, False, ram, or disk")


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


if __name__ == "__main__":
    raise SystemExit(main())
