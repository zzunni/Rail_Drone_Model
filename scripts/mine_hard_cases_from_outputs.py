"""Mine hard-case candidates from existing LATRack visualization outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from latrack.hardcase_utils import (  # noqa: E402
    FAILURE_TAGS,
    IMAGE_EXTENSIONS,
    SCENE_TAGS,
    copy_with_unique_name,
    ensure_hardcase_dirs,
    find_matching_original_image,
    infer_default_tags,
    next_case_id,
    read_manifest_csv,
    tags_to_string,
    utc_now_iso,
    write_manifest_csv,
)


def main() -> None:
    args = parse_args()
    output_root = resolve_path(args.outputs)
    out_root = resolve_path(args.out)
    source_roots = [resolve_path(path) for path in args.source]
    dirs = ensure_hardcase_dirs(out_root)
    manifest_path = dirs["manifests"] / "hard_cases_manifest.csv"

    existing_rows = [] if args.overwrite else read_manifest_csv(manifest_path)
    existing_keys = {
        str(row.get("overlay_path") or row.get("file_name"))
        for row in existing_rows
    }
    rows = list(existing_rows)

    output_images = list_output_images(output_root)
    if args.limit:
        output_images = output_images[: args.limit]

    mined = 0
    for output_path in output_images:
        if str(output_path) in existing_keys or output_path.name in existing_keys:
            continue

        case_id = next_case_id(rows)
        default_tags = infer_default_tags(output_path.name)
        scene_tags = list(default_tags["scene_tags"])
        failure_tags = list(default_tags["failure_tags"])
        append_tags(scene_tags, failure_tags, args.tag)

        overlay_path = ""
        if args.copy_overlays:
            overlay_path = str(copy_with_unique_name(output_path, dirs["overlays"], prefix=case_id).relative_to(PROJECT_ROOT))
        else:
            overlay_path = str(output_path.relative_to(PROJECT_ROOT) if output_path.is_relative_to(PROJECT_ROOT) else output_path)

        original_path = ""
        if args.copy_originals:
            match = find_matching_original_image(output_path, source_roots)
            if match is not None:
                original_path = str(copy_with_unique_name(match, dirs["images"], prefix=case_id).relative_to(PROJECT_ROOT))

        rows.append(
            {
                "case_id": case_id,
                "file_name": output_path.name,
                "original_path": original_path,
                "overlay_path": overlay_path,
                "mask_path": "",
                "dataset": args.dataset,
                "split": args.split,
                "scene_tags": tags_to_string(scene_tags),
                "failure_tags": tags_to_string(failure_tags),
                "severity": int(args.severity),
                "notes": "",
                "reviewed": "false",
                "created_at": utc_now_iso(),
            }
        )
        mined += 1

    write_manifest_csv(rows, manifest_path)
    print(f"Scanned: {len(output_images)} output image(s)")
    print(f"Mined new cases: {mined}")
    print(f"Manifest: {manifest_path.relative_to(PROJECT_ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mine hard cases from output visualization folders.")
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--source", type=Path, nargs="+", default=[])
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "hard_cases")
    parser.add_argument("--copy-originals", action="store_true")
    parser.add_argument("--copy-overlays", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tag", nargs="*", default=[])
    parser.add_argument("--severity", type=int, choices=[0, 1, 2, 3], default=2)
    parser.add_argument("--dataset", default="")
    parser.add_argument("--split", default="")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def list_output_images(output_root: Path) -> list[Path]:
    if not output_root.exists():
        print(f"[warning] outputs path does not exist: {output_root}")
        return []
    if output_root.is_file() and output_root.suffix.lower() in IMAGE_EXTENSIONS:
        return [output_root]
    return sorted(path for path in output_root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def append_tags(scene_tags: list[str], failure_tags: list[str], tags: list[str]) -> None:
    for tag in tags:
        if tag in SCENE_TAGS:
            scene_tags.append(tag)
        elif tag in FAILURE_TAGS:
            failure_tags.append(tag)


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


if __name__ == "__main__":
    main()
