"""Step 0 audit for the current LATRack project state."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "outputs" / "logs" / "latrack_state_audit.json"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_EXTENSIONS = {".txt"}

MODELS = [
    "runs/seg/railseg_yolo_v1_single_gpu/weights/best.pt",
    "runs/seg/ego_track_yolo_v1/weights/last.pt",
    "runs/seg/ego_track_yolo_v1/weights/best.pt",
    "runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt",
    "runs/seg/ego_track_yolo_lowlight_v1_ft/weights/best.pt",
]

DATA = [
    "data/processed/yolo_railseg_v1",
    "data/processed/yolo_ego_track_v1",
    "data/processed/yolo_ego_track_lowlight_v1",
    "data/hard_cases/images",
    "data/hard_cases/labels/ego_track_labels_labelstudio.json",
]

SOURCE_MODULES = [
    "src/latrack/lowlight.py",
    "src/latrack/centerline.py",
    "src/latrack/geometry_constraints.py",
    "src/latrack/tracker.py",
]

SCRIPTS = [
    "scripts/run_end_to_end_ego_track.py",
    "scripts/evaluate_ego_track_pipeline.py",
    "scripts/evaluate_lowlight_ego_track_pipeline.py",
    "scripts/run_lowlight_comparison.py",
]

COUNT_TARGETS = [
    "data/processed/yolo_railseg_v1",
    "data/processed/yolo_ego_track_v1",
    "data/processed/yolo_ego_track_lowlight_v1",
    "data/hard_cases/images",
]


def main() -> int:
    report = {
        "project_root": str(PROJECT_ROOT),
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "models": audit_paths(MODELS),
        "data": audit_paths(DATA),
        "source_modules": audit_paths(SOURCE_MODULES),
        "scripts": audit_paths(SCRIPTS),
        "counts": {target: count_files(PROJECT_ROOT / target) for target in COUNT_TARGETS},
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print_summary(report)
    return 0


def audit_paths(relative_paths: list[str]) -> list[dict[str, object]]:
    rows = []
    for relative in relative_paths:
        path = PROJECT_ROOT / relative
        row: dict[str, object] = {
            "path": relative,
            "exists": path.exists(),
            "kind": "missing",
        }
        if path.is_file():
            row["kind"] = "file"
            row["size_bytes"] = path.stat().st_size
        elif path.is_dir():
            row["kind"] = "directory"
            row["item_count"] = count_direct_items(path)
        rows.append(row)
    return rows


def count_direct_items(path: Path) -> int:
    try:
        return sum(1 for _ in path.iterdir())
    except OSError:
        return 0


def count_files(path: Path) -> dict[str, int | bool | str]:
    if not path.exists():
        return {
            "exists": False,
            "image_files": 0,
            "label_files": 0,
            "total_files": 0,
        }
    if not path.is_dir():
        return {
            "exists": True,
            "kind": "file",
            "image_files": int(path.suffix.lower() in IMAGE_EXTENSIONS),
            "label_files": int(path.suffix.lower() in LABEL_EXTENSIONS),
            "total_files": 1,
        }

    image_files = 0
    label_files = 0
    total_files = 0
    for item in path.rglob("*"):
        if not item.is_file():
            continue
        total_files += 1
        suffix = item.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            image_files += 1
        if suffix in LABEL_EXTENSIONS:
            label_files += 1
    return {
        "exists": True,
        "kind": "directory",
        "image_files": image_files,
        "label_files": label_files,
        "total_files": total_files,
    }


def print_summary(report: dict[str, object]) -> None:
    print("LATRack Step 0 State Audit")
    print(f"Project root: {report['project_root']}")
    print("")

    for section in ("models", "data", "source_modules", "scripts"):
        print(section.replace("_", " ").title())
        for row in report[section]:
            print(format_path_row(row))
        print("")

    print("File Counts")
    for target, counts in report["counts"].items():
        print(
            f"- {target}: "
            f"exists={counts.get('exists')} "
            f"images={counts.get('image_files')} "
            f"labels={counts.get('label_files')} "
            f"total_files={counts.get('total_files')}"
        )
    print("")
    print(f"JSON report: {relative_path(REPORT_PATH)}")


def format_path_row(row: dict[str, object]) -> str:
    status = "exists" if row.get("exists") else "missing"
    path = row.get("path")
    kind = row.get("kind")
    if kind == "file":
        return f"- {path}: {status}, file, size={row.get('size_bytes')} bytes"
    if kind == "directory":
        return f"- {path}: {status}, directory, items={row.get('item_count')}"
    return f"- {path}: {status}"


def relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


if __name__ == "__main__":
    raise SystemExit(main())
