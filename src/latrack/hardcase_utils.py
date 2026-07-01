"""Utilities for hard-case mining and ego-track labeling."""

from __future__ import annotations

import csv
import shutil
from datetime import datetime, timezone
from pathlib import Path


SCENE_TAGS = [
    "single_track",
    "parallel_tracks",
    "station_platform",
    "switch_turnout",
    "crossing",
    "tight_curve",
    "s_curve",
    "bridge",
    "tunnel_or_shadow",
    "low_light",
    "fog_or_rain",
    "occlusion",
    "urban_background",
    "vegetation_background",
    "unknown_scene",
]

FAILURE_TAGS = [
    "mask_missing",
    "mask_fragmented",
    "mask_oversegmented",
    "wrong_track_selected",
    "another_line",
    "between_tracks_centerline",
    "component_ambiguous",
    "geometry_implausible",
    "centerline_zigzag",
    "high_lateral_jump",
    "centerline_off_center",
    "track_switch",
    "candidate_missing",
    "platform_confusion",
    "branch_confusion",
    "low_light_failure",
    "prediction_noise",
    "visualization_only",
    "unknown_failure",
]

SEVERITY_LEVELS = {
    0: "ok",
    1: "minor",
    2: "moderate",
    3: "severe",
}

MANIFEST_COLUMNS = [
    "case_id",
    "file_name",
    "original_path",
    "overlay_path",
    "mask_path",
    "dataset",
    "split",
    "scene_tags",
    "failure_tags",
    "severity",
    "notes",
    "reviewed",
    "created_at",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def ensure_hardcase_dirs(root: Path) -> dict[str, Path]:
    """Create and return the standard hard-case directory structure."""
    root = Path(root)
    dirs = {
        "root": root,
        "images": root / "images",
        "overlays": root / "overlays",
        "masks": root / "masks",
        "manifests": root / "manifests",
        "labels": root / "labels",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def infer_default_tags(file_name: str) -> dict[str, list[str] | int]:
    """Infer conservative default scene/failure tags from a filename."""
    lower = file_name.lower()
    scene_tags = []
    failure_tags = []

    if any(token in lower for token in ("station", "platform")):
        scene_tags.append("station_platform")
        failure_tags.append("platform_confusion")
    if any(token in lower for token in ("switch", "turnout", "branch")):
        scene_tags.append("switch_turnout")
        failure_tags.append("branch_confusion")
    if "bridge" in lower:
        scene_tags.append("bridge")
    if any(token in lower for token in ("tunnel", "shadow")):
        scene_tags.append("tunnel_or_shadow")
    if any(token in lower for token in ("lowlight", "night", "dark")):
        scene_tags.append("low_light")
    if any(token in lower for token in ("fog", "rain")):
        scene_tags.append("fog_or_rain")
    if "curve" in lower:
        scene_tags.append("tight_curve")
    if any(token in lower for token in ("zigzag", "zig_zag")):
        failure_tags.append("centerline_zigzag")
    if "missing" in lower:
        failure_tags.append("candidate_missing")

    return {
        "scene_tags": sorted(set(scene_tags)) or ["unknown_scene"],
        "failure_tags": sorted(set(failure_tags)) or ["unknown_failure"],
        "severity": 2,
    }


def write_manifest_csv(rows: list[dict], path: Path) -> None:
    """Write hard-case manifest rows with standard columns."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in MANIFEST_COLUMNS})


def read_manifest_csv(path: Path) -> list[dict]:
    """Read a hard-case manifest, returning an empty list if it does not exist."""
    path = Path(path)
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def copy_with_unique_name(src: Path, dst_dir: Path, prefix: str = "") -> Path:
    """Copy src into dst_dir while avoiding filename collisions."""
    src = Path(src)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    safe_prefix = f"{_safe_name(prefix)}_" if prefix else ""
    candidate = dst_dir / f"{safe_prefix}{src.name}"
    if not candidate.exists():
        shutil.copy2(src, candidate)
        return candidate

    stem = candidate.stem
    suffix = candidate.suffix
    for index in range(1, 100000):
        candidate = dst_dir / f"{stem}_{index:03d}{suffix}"
        if not candidate.exists():
            shutil.copy2(src, candidate)
            return candidate
    raise RuntimeError(f"Could not find unique destination for {src}")


def find_matching_original_image(output_image_path: Path, source_roots: list[Path]) -> Path | None:
    """Find a likely source image matching an output visualization filename."""
    output_key = _normalized_match_key(Path(output_image_path).stem)
    best: tuple[int, Path] | None = None

    for root in source_roots:
        root = Path(root)
        if not root.exists():
            continue
        candidates = [root] if root.is_file() else root.rglob("*")
        for path in candidates:
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            key = _normalized_match_key(path.stem)
            score = _match_score(output_key, key)
            if score <= 0:
                continue
            if best is None or score > best[0]:
                best = (score, path)

    return best[1] if best is not None else None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def tags_to_string(tags: list[str]) -> str:
    return ";".join(sorted(set(tag for tag in tags if tag)))


def string_to_tags(value: str) -> list[str]:
    return [item.strip() for item in str(value or "").replace(",", ";").split(";") if item.strip()]


def next_case_id(rows: list[dict]) -> str:
    max_id = 0
    for row in rows:
        value = str(row.get("case_id", ""))
        if value.startswith("HC_"):
            try:
                max_id = max(max_id, int(value.split("_", 1)[1]))
            except ValueError:
                continue
    return f"HC_{max_id + 1:06d}"


def _match_score(output_key: str, source_key: str) -> int:
    if output_key == source_key:
        return 1000 + len(source_key)
    if source_key and source_key in output_key:
        return 500 + len(source_key)
    source_parts = set(source_key.split("_"))
    output_parts = set(output_key.split("_"))
    overlap = source_parts & output_parts
    return len(overlap) if len(overlap) >= 2 else 0


def _normalized_match_key(stem: str) -> str:
    value = stem.lower()
    for suffix in (
        "_predicted_latrack",
        "_tracking",
        "_overlay",
        "_mask",
        "_lowlight",
    ):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
    parts = [part for part in value.replace(".", "_").split("_") if part]
    if parts and parts[0].isdigit():
        parts = parts[1:]
    if parts and len(parts[0]) == 5 and parts[0].isdigit():
        parts = parts[1:]
    return "_".join(parts)


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in str(value)).strip("_")
