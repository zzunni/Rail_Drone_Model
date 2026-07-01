"""Train a lightweight YOLO segmentation model for rail masks."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    args = parse_args()
    yolo_config_root = PROJECT_ROOT / "outputs" / ".ultralytics"
    yolo_config_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_config_root))
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("ultralytics is required. Install requirements.txt first.") from exc

    data_path = resolve_path(args.data)
    if not data_path.is_file():
        raise SystemExit(f"data.yaml not found: {data_path}")

    model = YOLO(args.model)
    device = parse_device(args.device)
    project = resolve_path(args.project)
    expected_save_dir = project / args.name
    print(f"Training data: {data_path}")
    print(f"Model: {args.model}")
    print(f"Parsed device: {device!r}")
    print(f"Project: {project}")
    print(f"Expected best weights: {expected_save_dir / 'weights' / 'best.pt'}")
    print(f"Expected last weights: {expected_save_dir / 'weights' / 'last.pt'}")

    try:
        results = model.train(
            data=str(data_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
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
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() or "cuda" in str(exc).lower() and "memory" in str(exc).lower():
            print("\nCUDA memory error during training.")
            print("Try one or more of these:")
            print("  - reduce --batch, for example 32 -> 16 -> 8")
            print("  - reduce --imgsz, for example 640 -> 512")
            print("  - use yolov8n-seg.pt instead of a larger model")
            print("  - try single GPU first with --device 0")
            print("  - reduce --workers")
        raise

    save_dir = Path(getattr(results, "save_dir", expected_save_dir))
    best_path = save_dir / "weights" / "best.pt"
    last_path = save_dir / "weights" / "last.pt"
    print(f"Training finished. save_dir={save_dir}")
    print(f"Best weights: {best_path}")
    print(f"Last weights: {last_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO rail segmentation.")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "processed" / "yolo_railseg_v1" / "data.yaml")
    parser.add_argument("--model", default="yolov8n-seg.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", default="railseg_yolo_v1")
    parser.add_argument("--project", type=Path, default=PROJECT_ROOT / "runs" / "seg")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache", type=parse_cache, default=False)
    parser.add_argument("--amp", type=str_to_bool, default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--exist-ok", action="store_true")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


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


if __name__ == "__main__":
    main()
