"""Build curated hard-case pairs and Label Studio import tasks."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from latrack.curated_hardcase_utils import (  # noqa: E402
    DEFAULT_MIN_MATCH_SCORE,
    IMAGE_EXTENSIONS,
    find_best_original_match,
    normalize_hardcase_stem,
)


DEFAULT_SOURCE_ROOTS = [
    Path("data/raw/track_and_human_coco/train"),
    Path("data/raw/track_and_human_coco/valid"),
    Path("data/raw/track_and_human_coco/val"),
    Path("data/raw/track_and_human_coco/test"),
    Path("data/raw/railway_seg_v2_masks/train"),
    Path("data/raw/railway_seg_v2_masks/valid"),
    Path("data/raw/railway_seg_v2_masks/val"),
    Path("data/raw/railway_seg_v2_masks/test"),
    Path("data/processed/yolo_railseg_v1/images/train"),
    Path("data/processed/yolo_railseg_v1/images/val"),
    Path("data/processed/yolo_railseg_v1/images/test"),
]

CATEGORY_DEFAULTS = {
    "another_line": {
        "scene_tags": ["parallel_tracks"],
        "failure_tags": [
            "wrong_track_selected",
            "between_tracks_centerline",
            "component_ambiguous",
        ],
        "severity": 3,
        "recommended_label_type": "ego_corridor",
    },
    "low_light": {
        "scene_tags": ["low_light", "tunnel_or_shadow"],
        "failure_tags": ["low_light_failure", "prediction_noise"],
        "severity": 2,
        "recommended_label_type": "ego_centerline",
    },
    "geometry_implausible": {
        "scene_tags": ["unknown_scene"],
        "failure_tags": [
            "geometry_implausible",
            "centerline_zigzag",
            "high_lateral_jump",
        ],
        "severity": 2,
        "recommended_label_type": "ego_centerline",
    },
    "daytime_mask_line_failure": {
        "scene_tags": ["unknown_scene"],
        "failure_tags": [
            "mask_fragmented",
            "centerline_off_center",
            "prediction_noise",
        ],
        "severity": 2,
        "recommended_label_type": "ego_centerline",
    },
}

MANIFEST_COLUMNS = [
    "case_id",
    "category",
    "file_name",
    "original_path",
    "overlay_path",
    "labelstudio_image_path",
    "labelstudio_overlay_path",
    "match_score",
    "match_method",
    "scene_tags",
    "failure_tags",
    "severity",
    "recommended_label_type",
    "review_status",
    "has_ego_corridor",
    "has_ego_centerline",
    "notes",
    "created_at",
]

UNMATCHED_COLUMNS = [
    "overlay_path",
    "category",
    "normalized_stem",
    "best_score",
    "best_method",
    "reason",
]


def main() -> None:
    args = parse_args()
    curated_root = resolve_path(args.curated_root)
    out_root = resolve_path(args.out)
    hardcase_root = resolve_path(args.hardcase_out)
    source_roots = [resolve_path(path) for path in args.source_roots]

    overlays = list_images(curated_root)
    if args.limit > 0:
        overlays = overlays[: args.limit]
    if not overlays:
        raise SystemExit(f"No curated overlay images found under: {curated_root}")

    source_images = list_source_images(source_roots)
    if not source_images:
        raise SystemExit("No source images found under the configured source roots.")

    print(f"Curated overlays: {len(overlays)}")
    print(f"Source images indexed: {len(source_images)}")
    matched, unmatched = match_overlays(
        overlays,
        curated_root,
        source_images,
        args.min_match_score,
    )
    print(f"Matched overlays: {len(matched)}")
    print(f"Unmatched overlays: {len(unmatched)}")
    if not matched:
        raise SystemExit("No safe original-image matches found; existing hard cases were not changed.")

    backup_path = prepare_output_roots(
        hardcase_root=hardcase_root,
        out_root=out_root,
        backup_existing=args.backup_existing_hardcases,
        overwrite=args.overwrite,
    )
    if backup_path is not None:
        print(f"Backed up existing hard cases: {display_path(backup_path)}")

    dirs = create_output_dirs(hardcase_root, out_root)
    copy_labelstudio_media = args.copy_media or args.use_local_files_url
    created_at = utc_now_iso()
    rows: list[dict[str, object]] = []
    tasks: list[dict[str, object]] = []
    labels: dict[str, dict[str, object]] = {}

    for index, item in enumerate(matched, start=1):
        case_id = f"HC_{index:06d}"
        row, task, label = materialize_case(
            case_id=case_id,
            item=item,
            dirs=dirs,
            copy_labelstudio_media=copy_labelstudio_media,
            use_local_files_url=args.use_local_files_url,
            created_at=created_at,
        )
        rows.append(row)
        tasks.append(task)
        labels[case_id] = label

    manifest_path = dirs["manifests"] / "curated_hard_cases_manifest.csv"
    mapping_path = out_root / "hardcase_mapping.csv"
    unmatched_path = out_root / "unmatched_overlays.csv"
    write_csv(manifest_path, rows, MANIFEST_COLUMNS)
    write_csv(mapping_path, rows, MANIFEST_COLUMNS)
    write_csv(unmatched_path, unmatched, UNMATCHED_COLUMNS)
    write_json(out_root / "hardcase_tasks.json", tasks)
    write_json(
        dirs["labels"] / "ego_track_labels_curated_template.json",
        {
            "version": "1.0",
            "task": "ego_track_labeling",
            "dataset": "curated_hard_cases",
            "labels": labels,
        },
    )

    print(f"Manifest: {display_path(manifest_path)}")
    print(f"Label Studio tasks: {display_path(out_root / 'hardcase_tasks.json')}")
    print(f"Mapping: {display_path(mapping_path)}")
    print(f"Unmatched report: {display_path(unmatched_path)}")
    print(f"Curated cases created: {len(rows)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Label Studio pairs from manually curated hard cases."
    )
    parser.add_argument("--curated-root", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/labelstudio/curated_hardcases"),
    )
    parser.add_argument(
        "--hardcase-out",
        type=Path,
        default=Path("data/hard_cases"),
    )
    parser.add_argument(
        "--source-roots",
        type=Path,
        nargs="+",
        default=DEFAULT_SOURCE_ROOTS,
    )
    parser.add_argument("--backup-existing-hardcases", action="store_true")
    parser.add_argument("--copy-media", action="store_true")
    parser.add_argument("--use-local-files-url", action="store_true")
    parser.add_argument(
        "--min-match-score",
        type=float,
        default=DEFAULT_MIN_MATCH_SCORE,
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def list_images(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.relative_to(root).as_posix().lower(),
    )


def list_source_images(source_roots: list[Path]) -> list[Path]:
    images: list[Path] = []
    seen: set[Path] = set()
    for root in source_roots:
        if not root.exists():
            print(f"[skip] Missing source root: {display_path(root)}")
            continue
        root_images = list_images(root) if root.is_dir() else [root]
        count = 0
        for path in root_images:
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            images.append(path)
            count += 1
        print(f"[source] {display_path(root)}: {count} image(s)")
    return images


def match_overlays(
    overlays: list[Path],
    curated_root: Path,
    source_images: list[Path],
    min_score: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    matched: list[dict[str, object]] = []
    unmatched: list[dict[str, object]] = []
    for overlay_path in overlays:
        category, defaults = infer_category(overlay_path, curated_root)
        original_path, score, method = find_best_original_match(
            overlay_path,
            source_images,
            min_score=min_score,
        )
        if original_path is None:
            unmatched.append(
                {
                    "overlay_path": str(overlay_path),
                    "category": category,
                    "normalized_stem": normalize_hardcase_stem(overlay_path.name),
                    "best_score": f"{score:.6f}",
                    "best_method": method,
                    "reason": f"below_min_match_score_{min_score:g}",
                }
            )
            continue
        matched.append(
            {
                "overlay_path": overlay_path,
                "original_path": original_path,
                "category": category,
                "defaults": defaults,
                "match_score": score,
                "match_method": method,
            }
        )
    return matched, unmatched


def infer_category(
    overlay_path: Path,
    curated_root: Path,
) -> tuple[str, dict[str, object]]:
    relative = overlay_path.relative_to(curated_root)
    category = relative.parts[0].lower() if len(relative.parts) > 1 else "uncategorized"
    defaults = CATEGORY_DEFAULTS.get(
        category,
        {
            "scene_tags": ["unknown_scene"],
            "failure_tags": ["unknown_failure"],
            "severity": 2,
            "recommended_label_type": "ego_centerline",
        },
    )
    return category, defaults


def prepare_output_roots(
    hardcase_root: Path,
    out_root: Path,
    backup_existing: bool,
    overwrite: bool,
) -> Path | None:
    if out_root.exists() and not overwrite:
        raise SystemExit(
            f"Label Studio output already exists: {out_root}. Use --overwrite."
        )

    backup_path = None
    if hardcase_root.exists():
        if backup_existing:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = hardcase_root.with_name(f"{hardcase_root.name}_backup_{timestamp}")
            counter = 1
            while backup_path.exists():
                backup_path = hardcase_root.with_name(
                    f"{hardcase_root.name}_backup_{timestamp}_{counter:02d}"
                )
                counter += 1
            hardcase_root.rename(backup_path)
        elif overwrite:
            shutil.rmtree(hardcase_root)
        else:
            raise SystemExit(
                f"Hard-case output already exists: {hardcase_root}. "
                "Use --backup-existing-hardcases or --overwrite."
            )

    if out_root.exists():
        shutil.rmtree(out_root)
    return backup_path


def create_output_dirs(hardcase_root: Path, out_root: Path) -> dict[str, Path]:
    dirs = {
        "hardcase_images": hardcase_root / "images",
        "hardcase_overlays": hardcase_root / "overlays",
        "manifests": hardcase_root / "manifests",
        "labels": hardcase_root / "labels",
        "media_images": out_root / "media" / "images",
        "media_overlays": out_root / "media" / "overlays",
        "pairs": out_root / "pairs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def materialize_case(
    case_id: str,
    item: dict[str, object],
    dirs: dict[str, Path],
    copy_labelstudio_media: bool,
    use_local_files_url: bool,
    created_at: str,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    original_source = Path(item["original_path"])
    overlay_source = Path(item["overlay_path"])
    defaults = dict(item["defaults"])

    hardcase_image = dirs["hardcase_images"] / f"{case_id}.jpg"
    hardcase_overlay = dirs["hardcase_overlays"] / f"{case_id}_overlay.jpg"
    copy_as_jpeg(original_source, hardcase_image)
    copy_as_jpeg(overlay_source, hardcase_overlay)

    media_image = dirs["media_images"] / f"{case_id}.jpg"
    media_overlay = dirs["media_overlays"] / f"{case_id}_overlay.jpg"
    if copy_labelstudio_media:
        shutil.copy2(hardcase_image, media_image)
        shutil.copy2(hardcase_overlay, media_overlay)

    pair_dir = dirs["pairs"] / case_id
    pair_dir.mkdir(parents=True, exist_ok=True)
    pair_original = pair_dir / "original.jpg"
    pair_overlay = pair_dir / "overlay.jpg"
    shutil.copy2(hardcase_image, pair_original)
    shutil.copy2(hardcase_overlay, pair_overlay)

    if use_local_files_url:
        task_image = f"/data/local-files/?d=images/{case_id}.jpg"
        task_overlay = f"/data/local-files/?d=overlays/{case_id}_overlay.jpg"
    elif copy_labelstudio_media:
        task_image = path_for_json(media_image)
        task_overlay = path_for_json(media_overlay)
    else:
        task_image = str(original_source.resolve())
        task_overlay = str(overlay_source.resolve())

    scene_tags = list(defaults["scene_tags"])
    failure_tags = list(defaults["failure_tags"])
    row = {
        "case_id": case_id,
        "category": item["category"],
        "file_name": overlay_source.name,
        "original_path": project_relative(hardcase_image),
        "overlay_path": project_relative(hardcase_overlay),
        "labelstudio_image_path": (
            project_relative(media_image) if copy_labelstudio_media else task_image
        ),
        "labelstudio_overlay_path": (
            project_relative(media_overlay) if copy_labelstudio_media else task_overlay
        ),
        "match_score": f"{float(item['match_score']):.6f}",
        "match_method": item["match_method"],
        "scene_tags": ";".join(scene_tags),
        "failure_tags": ";".join(failure_tags),
        "severity": defaults["severity"],
        "recommended_label_type": defaults["recommended_label_type"],
        "review_status": "",
        "has_ego_corridor": "false",
        "has_ego_centerline": "false",
        "notes": "",
        "created_at": created_at,
    }
    task = {
        "data": {
            "case_id": case_id,
            "image": task_image,
            "overlay": task_overlay,
            "category": item["category"],
            "scene_tags_default": ";".join(scene_tags),
            "failure_tags_default": ";".join(failure_tags),
            "severity_default": str(defaults["severity"]),
            "recommended_label_type": defaults["recommended_label_type"],
        }
    }
    label = {
        "image_path": project_relative(hardcase_image),
        "ego_centerline": [],
        "ego_corridor": [],
        "scene_tags": scene_tags,
        "failure_tags": failure_tags,
        "severity": defaults["severity"],
        "recommended_label_type": defaults["recommended_label_type"],
        "notes": "",
    }
    write_json(
        pair_dir / "metadata.json",
        {
            **row,
            "source_original_path": str(original_source.resolve()),
            "source_overlay_path": str(overlay_source.resolve()),
            "pair_original_path": project_relative(pair_original),
            "pair_overlay_path": project_relative(pair_overlay),
        },
    )
    return row, task, label


def copy_as_jpeg(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() in {".jpg", ".jpeg"}:
        shutil.copy2(source, destination)
        return
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None or not cv2.imwrite(str(destination), image):
        raise RuntimeError(f"Could not convert image to JPEG: {source}")


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=True)
        file.write("\n")


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def project_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def path_for_json(path: Path) -> str:
    return project_relative(path)


def display_path(path: Path) -> str:
    return project_relative(path)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


if __name__ == "__main__":
    main()
