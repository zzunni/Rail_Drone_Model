"""Create semantic segmentation mask overlay previews for LATRack Step 1."""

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


from latrack.semantic_mask_utils import (  # noqa: E402
    binarize_semantic_mask,
    find_image_dir,
    find_mask_dir,
    list_images,
    list_masks,
    match_image_to_mask,
    overlay_mask,
    read_semantic_mask,
)


DATASET_NAME = "railway_seg_v2_masks"
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / DATASET_NAME
SPLIT_PRIORITY = ("valid", "val", "train", "test")
MAX_IMAGES = 20


def main() -> None:
    print(f"\nSemantic preview: {DATASET_NAME}")
    if not DATASET_ROOT.exists():
        print(f"  [missing] {DATASET_ROOT}")
        return

    split_dir = choose_split(DATASET_ROOT)
    if split_dir is None:
        print("  [warning] No split found among valid, val, train, test.")
        return

    image_dir = find_image_dir(split_dir)
    mask_dir = find_mask_dir(split_dir)
    if image_dir is None or mask_dir is None:
        print(f"  [warning] Could not find image/mask directories under {split_dir}")
        return

    images = list_images(image_dir)
    masks = list_masks(mask_dir)
    if not images:
        print(f"  [warning] No images found in {image_dir}")
        return
    if not masks:
        print(f"  [warning] No masks found in {mask_dir}")
        return

    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "images"
        / "semantic_preview"
        / DATASET_NAME
        / split_dir.name
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for image_path in images:
        if saved >= MAX_IMAGES:
            break

        mask_path = match_image_to_mask(image_path, masks)
        if mask_path is None:
            print(f"  [warning] No mask match for image: {image_path.name}")
            continue

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"  [warning] Could not read image: {image_path}")
            continue

        try:
            raw_mask = read_semantic_mask(mask_path)
            mask = binarize_semantic_mask(raw_mask)
        except Exception as exc:
            print(f"  [warning] Could not read mask {mask_path.name}: {exc}")
            continue

        preview = overlay_mask(image, mask, color=(0, 255, 0), alpha=0.45)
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


def readable_output_name(index: int, image_path: Path) -> str:
    safe_stem = "".join(
        char if char.isalnum() or char in ("-", "_") else "_"
        for char in image_path.stem
    )
    return f"{index:03d}_{safe_stem}_overlay.jpg"


if __name__ == "__main__":
    main()
