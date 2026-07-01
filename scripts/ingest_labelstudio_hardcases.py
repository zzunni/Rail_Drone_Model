"""Ingest Label Studio hard-case review exports into LATRack ego-track labels."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[1]


LABELS_FILE_NAME = "ego_track_labels_labelstudio.json"
MANIFEST_FILE_NAME = "labelstudio_hard_cases_manifest.csv"

MANIFEST_COLUMNS = [
    "case_id",
    "task_id",
    "annotation_id",
    "review_status",
    "kept",
    "skip_reason",
    "image_path",
    "source_image_path",
    "overlay_path",
    "labelstudio_image_path",
    "labelstudio_overlay_path",
    "scene_tags",
    "failure_tags",
    "severity",
    "has_ego_corridor",
    "ego_corridor_points",
    "notes",
    "created_at",
]


def main() -> int:
    args = parse_args()
    export_path = resolve_path(args.export)
    mapping_path = resolve_path(args.mapping)
    out_root = resolve_path(args.out)

    if not export_path.is_file():
        print(f"ERROR: Label Studio export not found: {display_path(export_path)}")
        return 1
    if not mapping_path.is_file():
        print(f"ERROR: hard-case mapping CSV not found: {display_path(mapping_path)}")
        return 1

    try:
        tasks = load_export(export_path)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: could not read Label Studio export: {exc}")
        return 1

    mapping_rows = read_mapping(mapping_path)
    mapping_by_case_id = {row.get("case_id", ""): row for row in mapping_rows if row.get("case_id")}
    mapping_by_image_stem = build_mapping_by_image_stem(mapping_rows)

    images_dir = out_root / "images"
    labels_dir = out_root / "labels"
    manifests_dir = out_root / "manifests"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    labels: dict[str, dict] = {}
    manifest_rows: list[dict] = []
    skipped = 0
    labels_with_corridor = 0
    polygon_results_found = 0
    hard_cases_without_polygon = 0

    for task in tasks:
        parsed = parse_task(task, mapping_by_case_id, mapping_by_image_stem, images_dir)
        case_id = parsed["case_id"]
        review_status = parsed["review_status"]
        keep = bool(case_id)
        skip_reason = ""

        if not case_id:
            keep = False
            skip_reason = "missing_case_id"
        elif args.only_hard_cases and review_status != "hard_case":
            keep = False
            skip_reason = f"review_status_is_{review_status or 'missing'}"

        polygon_results_found += int(parsed["polygon_results_found"])

        if keep:
            if parsed["polygon_points_found"] and not parsed["image_size_resolved"]:
                print(
                    "WARNING: polygon points exist but image size could not be resolved "
                    f"for {case_id or 'unknown_case'}"
                )
            if ensure_hardcase_image(parsed["source_image_path"], parsed["image_path"]):
                labels[case_id] = {
                    "image_path": relative_posix(parsed["image_path"]),
                    "ego_centerline": [],
                    "ego_corridor": parsed["ego_corridor"],
                    "scene_tags": parsed["scene_tags"],
                    "failure_tags": parsed["failure_tags"],
                    "severity": parsed["severity"],
                    "notes": parsed["notes"],
                }
                if parsed["ego_corridor"]:
                    labels_with_corridor += 1
                elif review_status == "hard_case":
                    hard_cases_without_polygon += 1
                    print(f"WARNING: hard_case has no parsed ego corridor polygon: {case_id}")
            else:
                keep = False
                skip_reason = "image_missing_or_unreadable"

        if not keep:
            skipped += 1

        manifest_rows.append(
            {
                "case_id": case_id,
                "task_id": parsed["task_id"],
                "annotation_id": parsed["annotation_id"],
                "review_status": review_status,
                "kept": keep,
                "skip_reason": skip_reason,
                "image_path": relative_posix(parsed["image_path"]) if parsed["image_path"] else "",
                "source_image_path": relative_posix(parsed["source_image_path"]) if parsed["source_image_path"] else "",
                "overlay_path": relative_posix(parsed["overlay_path"]) if parsed["overlay_path"] else "",
                "labelstudio_image_path": relative_posix(parsed["labelstudio_image_path"]) if parsed["labelstudio_image_path"] else "",
                "labelstudio_overlay_path": relative_posix(parsed["labelstudio_overlay_path"]) if parsed["labelstudio_overlay_path"] else "",
                "scene_tags": ";".join(parsed["scene_tags"]),
                "failure_tags": ";".join(parsed["failure_tags"]),
                "severity": parsed["severity"],
                "has_ego_corridor": bool(parsed["ego_corridor"]),
                "ego_corridor_points": len(parsed["ego_corridor"]),
                "notes": parsed["notes"],
                "created_at": utc_now_iso(),
            }
        )

    labels_payload = {
        "version": "1.0",
        "task": "ego_track_labeling",
        "dataset": "hard_cases_labelstudio",
        "labels": labels,
    }

    labels_path = labels_dir / LABELS_FILE_NAME
    manifest_path = manifests_dir / MANIFEST_FILE_NAME
    labels_path.write_text(json.dumps(labels_payload, indent=2), encoding="utf-8")
    write_manifest(manifest_rows, manifest_path)

    print(f"total tasks: {len(tasks)}")
    print(f"kept tasks: {len(labels)}")
    print(f"skipped tasks: {skipped}")
    print(f"polygon results found: {polygon_results_found}")
    print(f"labels with ego corridor: {labels_with_corridor}")
    print(f"hard cases without polygon: {hard_cases_without_polygon}")
    print(f"output path: {display_path(labels_path)}")
    print(f"manifest path: {display_path(manifest_path)}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Label Studio hard-case export JSON into LATRack ego-track labels."
    )
    parser.add_argument(
        "--export",
        type=Path,
        default=PROJECT_ROOT / "data" / "labelstudio" / "exports" / "hardcase_review_export.json",
        help="Path to the Label Studio JSON export.",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=PROJECT_ROOT / "data" / "labelstudio" / "curated_hardcases" / "hardcase_mapping.csv",
        help="Path to the curated hard-case mapping CSV.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "data" / "hard_cases",
        help="Hard-case output root.",
    )
    parser.add_argument(
        "--only-hard-cases",
        action="store_true",
        help="Keep only tasks whose review_status choice is hard_case.",
    )
    return parser.parse_args()


def load_export(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("tasks", "items", "data"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [payload]
    return []


def read_mapping(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def build_mapping_by_image_stem(rows: list[dict]) -> dict[str, dict]:
    by_stem: dict[str, dict] = {}
    for row in rows:
        for column in ("labelstudio_image_path", "original_path"):
            value = row.get(column, "")
            if not value:
                continue
            stem = Path(value).stem
            if stem:
                by_stem.setdefault(stem, row)
    return by_stem


def parse_task(
    task: dict,
    mapping_by_case_id: dict[str, dict],
    mapping_by_image_stem: dict[str, dict],
    images_dir: Path,
) -> dict:
    data = task.get("data") if isinstance(task.get("data"), dict) else {}
    case_id = str(data.get("case_id") or "").strip()
    if not case_id:
        case_id = infer_case_id_from_task_data(data)

    mapping = mapping_by_case_id.get(case_id, {})
    if not mapping:
        image_stem = infer_image_stem_from_task_data(data)
        mapping = mapping_by_image_stem.get(image_stem, {})
        case_id = case_id or mapping.get("case_id", "")

    annotation = choose_annotation(task.get("annotations", []))
    result_items = annotation.get("result", []) if annotation else []

    metadata = parse_annotation_results(result_items)
    review_status = first_nonempty(
        metadata["review_status"],
        str(data.get("review_status") or ""),
        str(mapping.get("review_status") or ""),
    )
    scene_tags = first_tags(metadata["scene_tags"], data.get("scene_tags_default"), mapping.get("scene_tags"))
    failure_tags = first_tags(metadata["failure_tags"], data.get("failure_tags_default"), mapping.get("failure_tags"))
    severity = first_severity(metadata["severity"], data.get("severity_default"), mapping.get("severity"))
    notes = first_nonempty(metadata["notes"], str(data.get("notes") or ""), str(mapping.get("notes") or ""))

    image_path = images_dir / f"{case_id}.jpg" if case_id else None
    source_image_path = find_source_image_path(mapping, data)
    if source_image_path is None and image_path and image_path.is_file():
        source_image_path = image_path

    width, height = metadata["image_size"]
    if (width is None or height is None) and source_image_path is not None:
        width, height = read_image_size(source_image_path)

    ego_corridor = polygon_percent_to_pixels(metadata["ego_corridor_percent"], width, height)
    image_size_resolved = width is not None and height is not None

    return {
        "case_id": case_id,
        "task_id": task.get("id", ""),
        "annotation_id": annotation.get("id", "") if annotation else "",
        "review_status": review_status,
        "scene_tags": scene_tags,
        "failure_tags": failure_tags,
        "severity": severity,
        "notes": notes,
        "ego_corridor": ego_corridor,
        "polygon_results_found": metadata["polygon_results_found"],
        "polygon_points_found": bool(metadata["ego_corridor_percent"]),
        "image_size_resolved": image_size_resolved,
        "image_path": image_path,
        "source_image_path": source_image_path,
        "overlay_path": resolve_optional_path(mapping.get("overlay_path")),
        "labelstudio_image_path": resolve_optional_path(mapping.get("labelstudio_image_path")),
        "labelstudio_overlay_path": resolve_optional_path(mapping.get("labelstudio_overlay_path")),
    }


def choose_annotation(annotations: object) -> dict:
    if not isinstance(annotations, list):
        return {}
    candidates = [
        annotation
        for annotation in annotations
        if isinstance(annotation, dict) and not annotation.get("was_cancelled") and annotation.get("result") is not None
    ]
    if not candidates:
        return {}
    candidates.sort(key=lambda item: str(item.get("updated_at") or item.get("created_at") or ""))
    with_polygon = [
        annotation
        for annotation in candidates
        if any(is_polygon_result(result) for result in annotation.get("result", []))
    ]
    return with_polygon[-1] if with_polygon else candidates[-1]


def parse_annotation_results(results: object) -> dict:
    metadata = {
        "review_status": "",
        "scene_tags": [],
        "failure_tags": [],
        "severity": None,
        "notes": "",
        "ego_corridor_percent": [],
        "image_size": (None, None),
        "polygon_results_found": 0,
    }
    if not isinstance(results, list):
        return metadata

    image_width = None
    image_height = None

    for result in results:
        if not isinstance(result, dict):
            continue
        value = result.get("value") if isinstance(result.get("value"), dict) else {}
        from_name = str(result.get("from_name") or "")
        result_type = str(result.get("type") or "")

        image_width = first_int(image_width, result.get("original_width"), value.get("original_width"))
        image_height = first_int(image_height, result.get("original_height"), value.get("original_height"))

        if result_type == "choices":
            choices = normalize_choices(value.get("choices"))
            if from_name == "review_status":
                metadata["review_status"] = choices[0] if choices else ""
            elif from_name == "scene_tags":
                metadata["scene_tags"] = choices
            elif from_name == "failure_tags":
                metadata["failure_tags"] = choices
            elif from_name == "severity":
                metadata["severity"] = parse_severity(choices[0] if choices else None)
        elif result_type == "textarea" or from_name == "notes":
            metadata["notes"] = normalize_textarea(value.get("text"))
        elif is_polygon_result(result):
            points = value.get("points")
            metadata["polygon_results_found"] += 1
            if isinstance(points, list) and points:
                if not metadata["ego_corridor_percent"] or len(points) > len(metadata["ego_corridor_percent"]):
                    metadata["ego_corridor_percent"] = points

    metadata["image_size"] = (image_width, image_height)
    return metadata


def is_polygon_result(result: object) -> bool:
    if not isinstance(result, dict):
        return False
    value = result.get("value") if isinstance(result.get("value"), dict) else {}
    points = value.get("points")
    return bool(
        (result.get("type") == "polygonlabels" or "polygonlabels" in value)
        and isinstance(points, list)
        and len(points) > 0
    )


def infer_case_id_from_task_data(data: dict) -> str:
    for key in ("image", "overlay"):
        stem = infer_stem_from_url_or_path(str(data.get(key) or ""))
        match = re.search(r"(HC_\d{6})", stem)
        if match:
            return match.group(1)
    return ""


def infer_image_stem_from_task_data(data: dict) -> str:
    for key in ("image", "overlay"):
        stem = infer_stem_from_url_or_path(str(data.get(key) or ""))
        if stem:
            return stem.replace("_overlay", "")
    return ""


def infer_stem_from_url_or_path(value: str) -> str:
    if not value:
        return ""
    parsed = urlparse(value)
    path_value = unquote(parsed.path if parsed.scheme else value)
    return Path(path_value).stem


def find_source_image_path(mapping: dict, data: dict) -> Path | None:
    candidates = [
        mapping.get("original_path"),
        mapping.get("labelstudio_image_path"),
        data.get("image") if isinstance(data.get("image"), str) else "",
    ]
    for value in candidates:
        path = resolve_optional_path(str(value or ""))
        if path is not None and path.is_file():
            return path
    return None


def ensure_hardcase_image(source_path: Path | None, destination_path: Path | None) -> bool:
    if destination_path is None:
        return False
    if destination_path.is_file():
        return True
    if source_path is None or not source_path.is_file():
        print(f"WARNING: source image missing for {display_path(destination_path)}")
        return False
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    if source_path.resolve() == destination_path.resolve():
        return destination_path.is_file()
    shutil.copy2(source_path, destination_path)
    return destination_path.is_file()


def polygon_percent_to_pixels(points: object, width: int | None, height: int | None) -> list[list[int]]:
    if not points or width is None or height is None or width <= 0 or height <= 0:
        return []
    converted: list[list[int]] = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        try:
            x_percent = float(point[0])
            y_percent = float(point[1])
        except (TypeError, ValueError):
            continue
        x = int(round((x_percent / 100.0) * width))
        y = int(round((y_percent / 100.0) * height))
        converted.append([clamp(x, 0, width - 1), clamp(y, 0, height - 1)])
    return converted


def read_image_size(path: Path) -> tuple[int | None, int | None]:
    try:
        import cv2

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is not None:
            height, width = image.shape[:2]
            return int(width), int(height)
    except ImportError:
        pass

    try:
        from PIL import Image

        with Image.open(path) as image:
            width, height = image.size
            return int(width), int(height)
    except Exception:
        return None, None


def write_manifest(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in MANIFEST_COLUMNS})


def first_tags(*values: object) -> list[str]:
    for value in values:
        tags = normalize_tag_list(value)
        if tags:
            return tags
    return []


def first_severity(*values: object) -> int:
    for value in values:
        severity = parse_severity(value)
        if severity is not None:
            return severity
    return 0


def parse_severity(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        severity = int(value)
        return severity if severity >= 0 else None
    match = re.search(r"\d+", str(value))
    if not match:
        return None
    return int(match.group(0))


def normalize_choices(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def normalize_tag_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value or "").replace(",", ";").split(";") if item.strip()]


def normalize_textarea(value: object) -> str:
    if isinstance(value, list):
        return "\n".join(str(item) for item in value if str(item).strip()).strip()
    return str(value or "").strip()


def first_nonempty(*values: object) -> str:
    for value in values:
        text = str(value or "").strip()
        if text:
            return text
    return ""


def first_int(*values: object) -> int | None:
    for value in values:
        if value is None or value == "":
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def resolve_optional_path(value: str | None) -> Path | None:
    if not value:
        return None
    value = value.strip()
    parsed = urlparse(value)
    if parsed.scheme in {"http", "https"}:
        return None
    path = Path(unquote(parsed.path if parsed.scheme == "file" else value))
    return resolve_path(path)


def relative_posix(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def display_path(path: Path) -> str:
    return relative_posix(path)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
