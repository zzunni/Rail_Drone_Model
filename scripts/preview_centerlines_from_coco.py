"""Preview centerline candidates from COCO segmentation datasets."""

from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    import cv2
except ImportError as exc:  # pragma: no cover - environment setup guard.
    venv_python = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_python.is_file() and Path(sys.executable).resolve() != venv_python.resolve():
        os.execv(str(venv_python), [str(venv_python), *sys.argv])
    raise SystemExit(
        "OpenCV is required for centerline previews. Activate the project "
        "virtual environment or install requirements.txt, then rerun this script."
    ) from exc

from latrack.centerline import draw_centerline_candidates, extract_centerline_candidates  # noqa: E402
from latrack.coco_utils import (  # noqa: E402
    build_annotations_by_image,
    build_category_map,
    find_image_path,
    load_coco_json,
    make_combined_mask_for_image,
    overlay_mask,
)


DATASETS = {
    "erdc_rail_line_coco": PROJECT_ROOT / "data" / "raw" / "erdc_rail_line_coco",
    "track_and_human_coco": PROJECT_ROOT / "data" / "raw" / "track_and_human_coco",
}
SPLIT_PRIORITY = ("valid", "val", "train", "test")
RAIL_CATEGORY_KEYWORDS = ("rail", "track", "line")
EXCLUDED_CATEGORY_KEYWORDS = ("person", "human")
MAX_IMAGES = 30
DATASET_MODES = {
    "erdc_rail_line_coco": {"mode": "erdc", "max_candidates": 5, "max_draw": 5, "max_labels": 3},
    "track_and_human_coco": {"mode": "track_human", "max_candidates": 3, "max_draw": 3, "max_labels": 2},
}


def main() -> None:
    for dataset_name, dataset_root in DATASETS.items():
        preview_dataset(dataset_name, dataset_root)


def preview_dataset(dataset_name: str, dataset_root: Path) -> None:
    print(f"\nCOCO centerline preview: {dataset_name}")
    if not dataset_root.exists():
        print(f"  [missing] {dataset_root}")
        return

    split_dir = choose_split(dataset_root)
    if split_dir is None:
        print("  [warning] No split found among valid, val, train, test.")
        return

    annotation_path = split_dir / "_annotations.coco.json"
    if not annotation_path.is_file():
        print(f"  [warning] Missing annotation file: {annotation_path}")
        return

    try:
        coco = load_coco_json(annotation_path)
    except Exception as exc:
        print(f"  [error] Could not read {annotation_path}: {exc}")
        return

    category_map = build_category_map(coco)
    rail_category_ids = find_rail_category_ids(category_map)
    if rail_category_ids:
        names = ", ".join(category_map[category_id] for category_id in sorted(rail_category_ids))
        print(f"  using rail-like categories: {names}")
    else:
        print("  [warning] No rail-like category found; using all masks.")

    annotations_by_image = build_annotations_by_image(coco)
    mode_config = DATASET_MODES.get(
        dataset_name,
        {"mode": "auto", "max_candidates": 5, "max_draw": 5, "max_labels": 3},
    )
    mode = str(mode_config["mode"])
    max_candidates = int(mode_config["max_candidates"])
    if dataset_name == "erdc_rail_line_coco":
        print("  ERDC mode: using row-anchor adjacent rail-pair extraction first.")
    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "images"
        / "centerline_preview"
        / "coco"
        / dataset_name
        / split_dir.name
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for image_info in coco.get("images", []):
        if saved >= MAX_IMAGES:
            break

        try:
            image_path = find_image_path(split_dir, str(image_info.get("file_name", "")))
            if image_path is None:
                print(f"  [warning] Image not found: {image_info.get('file_name')}")
                continue

            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                print(f"  [warning] Could not read image: {image_path}")
                continue

            annotations = annotations_by_image.get(int(image_info.get("id")), [])
            if rail_category_ids:
                annotations = [
                    annotation
                    for annotation in annotations
                    if int(annotation.get("category_id", -1)) in rail_category_ids
                ]

            mask = make_combined_mask_for_image(image_info, annotations, *image.shape[:2])
            candidates = extract_centerline_candidates(
                mask,
                mode=mode,
                image_shape=image.shape,
                max_candidates=max_candidates,
                target_x_ratio=0.5,
            )
            preview = overlay_mask(image, mask, color=(0, 255, 0), alpha=0.25)
            preview = draw_centerline_candidates(
                preview,
                candidates,
                max_draw=int(mode_config["max_draw"]),
                max_labels=int(mode_config["max_labels"]),
            )
            draw_status_text(
                preview,
                f"dataset={dataset_name}, split={split_dir.name}, mode={mode}, candidates={len(candidates)}",
            )

            output_path = output_dir / readable_output_name(saved, image_path)
            if cv2.imwrite(str(output_path), preview):
                saved += 1
                print(
                    f"  saved: {output_path.relative_to(PROJECT_ROOT)} "
                    f"({len(candidates)} candidate(s))"
                )
            else:
                print(f"  [warning] Could not save preview: {output_path}")
        except Exception as exc:
            print(f"  [warning] Failed on image {image_info.get('file_name')}: {exc}")

    print(f"  done: saved {saved} preview image(s)")


def choose_split(dataset_root: Path) -> Path | None:
    for split in SPLIT_PRIORITY:
        candidate = dataset_root / split
        if candidate.is_dir():
            return candidate
    return None


def find_rail_category_ids(category_map: dict[int, str]) -> set[int]:
    rail_ids = set()
    for category_id, name in category_map.items():
        lower_name = name.lower()
        if any(keyword in lower_name for keyword in EXCLUDED_CATEGORY_KEYWORDS):
            continue
        if any(keyword in lower_name for keyword in RAIL_CATEGORY_KEYWORDS):
            rail_ids.add(category_id)
    return rail_ids


def draw_status_text(image, text: str) -> None:
    parts = text.split(", ")
    lines = [", ".join(parts[:3]), parts[3] if len(parts) > 3 else ""]
    for index, line in enumerate(line for line in lines if line):
        origin = (10, 20 + index * 18)
        cv2.putText(
            image,
            line,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            line,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 120, 255),
            1,
            cv2.LINE_AA,
        )


def readable_output_name(index: int, image_path: Path) -> str:
    safe_stem = "".join(
        char if char.isalnum() or char in ("-", "_") else "_"
        for char in image_path.stem
    )
    return f"{index:03d}_{safe_stem}_centerlines.jpg"


if __name__ == "__main__":
    main()
