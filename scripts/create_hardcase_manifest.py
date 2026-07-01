"""Create a hard-case manifest from manually collected images and overlays."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from latrack.hardcase_utils import (  # noqa: E402
    IMAGE_EXTENSIONS,
    ensure_hardcase_dirs,
    infer_default_tags,
    next_case_id,
    tags_to_string,
    utc_now_iso,
    write_manifest_csv,
)


def main() -> None:
    args = parse_args()
    images_dir = resolve_path(args.images)
    overlays_dir = resolve_path(args.overlays)
    out_path = resolve_path(args.out)
    ensure_hardcase_dirs(out_path.parents[1] if out_path.name else PROJECT_ROOT / "data" / "hard_cases")

    image_paths = list_images(images_dir)
    overlay_paths = list_images(overlays_dir)
    rows = []

    for image_path in image_paths or overlay_paths:
        case_id = next_case_id(rows)
        overlay = find_by_stem(image_path, overlay_paths)
        image = find_by_stem(image_path, image_paths)
        defaults = infer_default_tags(image_path.name)
        rows.append(
            {
                "case_id": case_id,
                "file_name": image_path.name,
                "original_path": rel(image) if image else "",
                "overlay_path": rel(overlay) if overlay else "",
                "mask_path": "",
                "dataset": args.dataset,
                "split": args.split,
                "scene_tags": tags_to_string(defaults["scene_tags"]),
                "failure_tags": tags_to_string(defaults["failure_tags"]),
                "severity": defaults["severity"],
                "notes": "",
                "reviewed": "false",
                "created_at": utc_now_iso(),
            }
        )

    write_manifest_csv(rows, out_path)
    print(f"Wrote {len(rows)} row(s): {out_path.relative_to(PROJECT_ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create hard-case manifest from images/overlays.")
    parser.add_argument("--images", type=Path, default=PROJECT_ROOT / "data" / "hard_cases" / "images")
    parser.add_argument("--overlays", type=Path, default=PROJECT_ROOT / "data" / "hard_cases" / "overlays")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "hard_cases" / "manifests" / "hard_cases_manifest.csv")
    parser.add_argument("--dataset", default="")
    parser.add_argument("--split", default="")
    return parser.parse_args()


def list_images(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def find_by_stem(reference: Path, candidates: list[Path]) -> Path | None:
    ref = reference.stem.lower()
    for candidate in candidates:
        if candidate.stem.lower() == ref or ref in candidate.stem.lower() or candidate.stem.lower() in ref:
            return candidate
    return None


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def rel(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path)


if __name__ == "__main__":
    main()
