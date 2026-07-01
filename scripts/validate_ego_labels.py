"""Validate manually filled ego-track labels."""

from __future__ import annotations

import argparse
import csv
import json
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

from latrack.hardcase_utils import FAILURE_TAGS, SCENE_TAGS, SEVERITY_LEVELS, ensure_hardcase_dirs  # noqa: E402


REPORT_FIELDS = [
    "case_id",
    "image_exists",
    "completed",
    "invalid_coordinates",
    "invalid_tags",
    "severity_valid",
    "notes",
]


def main() -> None:
    args = parse_args()
    label_path = resolve_path(args.labels)
    payload = json.loads(label_path.read_text(encoding="utf-8"))
    labels = payload.get("labels", {})
    report_rows = []
    missing_image_count = 0
    invalid_coordinate_count = 0
    invalid_tag_count = 0
    completed_count = 0

    for case_id, label in labels.items():
        image_path = resolve_path(Path(label.get("image_path", "")))
        image_exists = image_path.is_file()
        if not image_exists:
            missing_image_count += 1
        image_shape = read_image_shape(image_path) if image_exists else None

        centerline = label.get("ego_centerline", [])
        corridor = label.get("ego_corridor", [])
        completed = bool(centerline or corridor)
        if completed:
            completed_count += 1

        invalid_coordinates = 0
        invalid_coordinates += count_invalid_points(centerline, image_shape, min_points=2)
        invalid_coordinates += count_invalid_points(corridor, image_shape, min_points=3)
        invalid_coordinate_count += invalid_coordinates

        invalid_tags = []
        invalid_tags.extend(tag for tag in label.get("scene_tags", []) if tag not in SCENE_TAGS)
        invalid_tags.extend(tag for tag in label.get("failure_tags", []) if tag not in FAILURE_TAGS)
        invalid_tag_count += len(invalid_tags)

        severity_valid = int(label.get("severity", -1)) in SEVERITY_LEVELS
        report_rows.append(
            {
                "case_id": case_id,
                "image_exists": image_exists,
                "completed": completed,
                "invalid_coordinates": invalid_coordinates,
                "invalid_tags": ";".join(invalid_tags),
                "severity_valid": severity_valid,
                "notes": label.get("notes", ""),
            }
        )

    report_path = resolve_path(args.report)
    ensure_hardcase_dirs(report_path.parents[1])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(report_rows)

    print(f"total labels: {len(labels)}")
    print(f"completed labels: {completed_count}")
    print(f"missing image count: {missing_image_count}")
    print(f"invalid coordinate count: {invalid_coordinate_count}")
    print(f"invalid tag count: {invalid_tag_count}")
    print(f"report: {report_path.relative_to(PROJECT_ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate ego-track label JSON.")
    parser.add_argument("--labels", type=Path, default=PROJECT_ROOT / "data" / "hard_cases" / "labels" / "ego_track_labels_template.json")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "data" / "hard_cases" / "manifests" / "ego_label_validation_report.csv")
    return parser.parse_args()


def count_invalid_points(points, image_shape: tuple[int, int] | None, min_points: int) -> int:
    if not points:
        return 0
    if not isinstance(points, list) or len(points) < min_points:
        return 1
    invalid = 0
    height = width = None
    if image_shape is not None:
        height, width = image_shape
    for point in points:
        if not isinstance(point, list) or len(point) != 2:
            invalid += 1
            continue
        try:
            x = float(point[0])
            y = float(point[1])
        except (TypeError, ValueError):
            invalid += 1
            continue
        if x < 0 or y < 0:
            invalid += 1
        if width is not None and (x >= width or y >= height):
            invalid += 1
    return invalid


def read_image_shape(image_path: Path) -> tuple[int, int] | None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    return image.shape[:2]


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


if __name__ == "__main__":
    main()
