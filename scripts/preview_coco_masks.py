"""Create COCO segmentation mask overlay previews for LATRack Step 1."""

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
        "OpenCV is required for mask previews. Activate the project virtual "
        "environment or install requirements.txt, then rerun this script."
    ) from exc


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
MAX_IMAGES = 20


def main() -> None:
    for dataset_name, dataset_root in DATASETS.items():
        preview_dataset(dataset_name, dataset_root)


def preview_dataset(dataset_name: str, dataset_root: Path) -> None:
    print(f"\nCOCO preview: {dataset_name}")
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

    categories = build_category_map(coco)
    annotations_by_image = build_annotations_by_image(coco)
    images = coco.get("images", [])
    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "images"
        / "coco_preview"
        / dataset_name
        / split_dir.name
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for image_info in images:
        if saved >= MAX_IMAGES:
            break

        image_path = find_image_path(split_dir, str(image_info.get("file_name", "")))
        if image_path is None:
            print(f"  [warning] Image not found: {image_info.get('file_name')}")
            continue

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"  [warning] Could not read image: {image_path}")
            continue

        height, width = image.shape[:2]
        image_annotations = annotations_by_image.get(int(image_info.get("id")), [])
        mask = make_combined_mask_for_image(image_info, image_annotations, height, width)
        preview = overlay_mask(image, mask, color=(0, 255, 0), alpha=0.45)
        draw_annotation_labels(preview, image_annotations, categories)

        output_path = output_dir / readable_output_name(saved, image_path)
        ok = cv2.imwrite(str(output_path), preview)
        if ok:
            saved += 1
            print(f"  saved: {output_path.relative_to(PROJECT_ROOT)}")
        else:
            print(f"  [warning] Could not save preview: {output_path}")

    print(f"  done: saved {saved} preview image(s)")


def choose_split(dataset_root: Path) -> Path | None:
    for split in SPLIT_PRIORITY:
        candidate = dataset_root / split
        if candidate.is_dir():
            return candidate
    return None


def draw_annotation_labels(
    image,
    annotations: list[dict],
    categories: dict[int, str],
) -> None:
    for annotation in annotations:
        bbox = annotation.get("bbox")
        if not bbox or len(bbox) < 4:
            continue

        x, y, width, height = [int(round(value)) for value in bbox[:4]]
        category_name = categories.get(int(annotation.get("category_id", -1)), "unknown")
        x = max(0, min(x, image.shape[1] - 1))
        y = max(12, min(y, image.shape[0] - 1))
        x2 = max(0, min(x + width, image.shape[1] - 1))
        y2 = max(0, min(y + height, image.shape[0] - 1))

        cv2.rectangle(image, (x, y), (x2, y2), (0, 180, 0), 1)
        cv2.putText(
            image,
            category_name,
            (x, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            category_name,
            (x, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 120, 0),
            1,
            cv2.LINE_AA,
        )


def readable_output_name(index: int, image_path: Path) -> str:
    safe_stem = "".join(
        char if char.isalnum() or char in ("-", "_") else "_"
        for char in image_path.stem
    )
    return f"{index:03d}_{safe_stem}_overlay.jpg"


if __name__ == "__main__":
    main()
