"""Create a low-light augmented YOLO ego-track segmentation dataset."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import cv2  # noqa: E402

from latrack.lowlight import apply_lowlight_transform  # noqa: E402


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main() -> int:
    args = parse_args()
    base = resolve_path(args.base)
    output = resolve_path(args.output)
    if not (base / "data.yaml").is_file():
        print(f"ERROR: base YOLO dataset missing data.yaml: {display_path(base)}")
        return 1
    if args.overwrite and output.exists():
        if not is_safe_output(output):
            print(f"ERROR: refusing to overwrite unsafe path: {display_path(output)}")
            return 1
        shutil.rmtree(output)
    ensure_dirs(output)

    stats = {
        "original_train_images": 0,
        "augmented_train_images": 0,
        "total_train_images": 0,
        "val_images": 0,
        "test_images": 0,
        "labels_copied": 0,
    }

    for split in ("train", "val", "test"):
        images = list_images(base / "images" / split)
        for image_path in images:
            label_path = base / "labels" / split / f"{image_path.stem}.txt"
            copy_original = args.include_original or split in {"val", "test"}
            if copy_original:
                out_image = output / "images" / split / image_path.name
                shutil.copy2(image_path, out_image)
                copy_label(label_path, output / "labels" / split / f"{image_path.stem}.txt")
                stats["labels_copied"] += int(label_path.is_file())
                if split == "train":
                    stats["original_train_images"] += 1
                elif split == "val":
                    stats["val_images"] += 1
                elif split == "test":
                    stats["test_images"] += 1

            if split == "train" or args.augment_val_test:
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    print(f"[warning] could not read: {display_path(image_path)}")
                    continue
                for severity in args.severities:
                    aug = apply_lowlight_transform(image, severity=int(severity), seed=args.seed + int(severity), mode=args.mode)
                    aug_name = f"{image_path.stem}_lowlight_s{int(severity)}{image_path.suffix.lower()}"
                    aug_path = output / "images" / split / aug_name
                    cv2.imwrite(str(aug_path), aug)
                    copy_label(label_path, output / "labels" / split / f"{Path(aug_name).stem}.txt")
                    stats["labels_copied"] += int(label_path.is_file())
                    if split == "train":
                        stats["augmented_train_images"] += 1
                    elif split == "val":
                        stats["val_images"] += 1
                    elif split == "test":
                        stats["test_images"] += 1

    stats["total_train_images"] = len(list_images(output / "images" / "train"))
    write_data_yaml(output)
    print(f"original train images: {stats['original_train_images']}")
    print(f"augmented train images: {stats['augmented_train_images']}")
    print(f"total train images: {stats['total_train_images']}")
    print(f"val images: {stats['val_images']}")
    print(f"test images: {stats['test_images']}")
    print(f"labels copied: {stats['labels_copied']}")
    print(f"data.yaml: {display_path(output / 'data.yaml')}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare low-light augmented YOLO ego-track dataset.")
    parser.add_argument("--base", type=Path, default=PROJECT_ROOT / "data" / "processed" / "yolo_ego_track_v1")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "processed" / "yolo_ego_track_lowlight_v1")
    parser.add_argument("--severities", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--include-original", action="store_true")
    parser.add_argument("--augment-val-test", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--mode", default="mixed", choices=["exposure", "gamma", "noise", "vignette", "glare", "blur", "mixed"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def ensure_dirs(root: Path) -> None:
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)


def list_images(path: Path) -> list[Path]:
    if not path.is_dir():
        return []
    return sorted(item for item in path.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS)


def copy_label(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        shutil.copy2(src, dst)
    else:
        dst.write_text("", encoding="utf-8")


def write_data_yaml(root: Path) -> None:
    content = "\n".join(
        [
            f"path: {root.resolve()}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "names:",
            "  0: ego_track",
            "",
        ]
    )
    (root / "data.yaml").write_text(content, encoding="utf-8")


def is_safe_output(path: Path) -> bool:
    resolved = path.resolve()
    root = PROJECT_ROOT.resolve()
    protected = {root, (root / "data").resolve(), (root / "data" / "raw").resolve(), (root / "src").resolve()}
    if resolved in protected:
        return False
    try:
        resolved.relative_to(root)
    except ValueError:
        return False
    return True


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


if __name__ == "__main__":
    raise SystemExit(main())
