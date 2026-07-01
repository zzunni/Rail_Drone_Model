"""Create an empty ego-track label JSON template from a hard-case manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from latrack.hardcase_utils import ensure_hardcase_dirs, read_manifest_csv, string_to_tags  # noqa: E402


def main() -> None:
    args = parse_args()
    manifest_path = resolve_path(args.manifest)
    out_path = resolve_path(args.out)
    ensure_hardcase_dirs(out_path.parents[1])

    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite existing label file: {out_path}. Use --overwrite.")

    rows = read_manifest_csv(manifest_path)
    payload = {
        "version": "1.0",
        "task": "ego_track_labeling",
        "dataset": "hard_cases",
        "labels": {},
    }

    for row in rows:
        case_id = row.get("case_id", "")
        image_path = row.get("original_path") or row.get("overlay_path") or ""
        payload["labels"][case_id] = {
            "image_path": image_path,
            "ego_centerline": [],
            "ego_corridor": [],
            "scene_tags": string_to_tags(row.get("scene_tags", "")),
            "failure_tags": string_to_tags(row.get("failure_tags", "")),
            "severity": int(row.get("severity") or 2),
            "notes": row.get("notes", ""),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")

    print(f"Wrote {len(payload['labels'])} label template entries: {out_path.relative_to(PROJECT_ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create ego-track label JSON template.")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "hard_cases" / "manifests" / "hard_cases_manifest.csv")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "hard_cases" / "labels" / "ego_track_labels_template.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


if __name__ == "__main__":
    main()
