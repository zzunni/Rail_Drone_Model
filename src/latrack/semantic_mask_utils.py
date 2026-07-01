"""Utilities for semantic segmentation mask discovery and preview."""

from __future__ import annotations

from pathlib import Path


SPLIT_NAMES = ("train", "valid", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IMAGE_DIR_NAMES = ("images", "image", "img")
MASK_DIR_NAMES = ("masks", "mask", "labels", "label")
MASK_SUFFIXES = ("_mask", "-mask", ".mask", "_label", "-label", ".label")


def find_split_dirs(dataset_root: str | Path) -> list[Path]:
    """Find available split directories in a dataset root."""
    root = Path(dataset_root)
    if not root.exists():
        return []

    known = [root / name for name in SPLIT_NAMES if (root / name).is_dir()]
    if known:
        return known

    return sorted(path for path in root.iterdir() if path.is_dir())


def find_image_dir(split_dir: str | Path) -> Path | None:
    """Find the image directory for a semantic split."""
    split_path = Path(split_dir)
    for name in IMAGE_DIR_NAMES:
        candidate = split_path / name
        if candidate.is_dir() and list_images(candidate):
            return candidate

    return split_path if list_images(split_path) else None


def find_mask_dir(split_dir: str | Path) -> Path | None:
    """Find the mask directory for a semantic split."""
    split_path = Path(split_dir)
    for name in MASK_DIR_NAMES:
        candidate = split_path / name
        if candidate.is_dir() and list_masks(candidate):
            return candidate

    return split_path if list_masks(split_path) else None


def list_images(image_dir: str | Path) -> list[Path]:
    """List image files, excluding likely mask files in direct-split layouts."""
    root = Path(image_dir)
    if not root.is_dir():
        return []

    return sorted(
        path
        for path in root.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and not _is_mask_like(path)
    )


def list_masks(mask_dir: str | Path) -> list[Path]:
    """List semantic mask files."""
    root = Path(mask_dir)
    if not root.is_dir():
        return []

    files = sorted(
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    mask_like = [path for path in files if _is_mask_like(path)]
    return mask_like if mask_like else files


def match_image_to_mask(image_path: str | Path, mask_paths: list[Path]) -> Path | None:
    """Match an image to a mask by normalized file stem."""
    image = Path(image_path)
    image_stem = _normalized_stem(image)

    by_stem = {_normalized_stem(path): path for path in mask_paths}
    if image_stem in by_stem:
        return by_stem[image_stem]

    for mask_path in mask_paths:
        mask_stem = _normalized_stem(mask_path)
        if mask_stem.startswith(image_stem) or image_stem.startswith(mask_stem):
            return mask_path

    return None


def read_semantic_mask(mask_path: str | Path) -> np.ndarray:
    """Read a semantic mask as-is, preserving palette/grayscale values where possible."""
    import cv2

    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"Could not read semantic mask: {mask_path}")
    return mask


def binarize_semantic_mask(mask: np.ndarray) -> np.ndarray:
    """Convert grayscale, palette, RGB, or RGBA masks to binary uint8 0/1."""
    import numpy as np

    if mask.ndim == 2:
        foreground = mask > 0
    elif mask.ndim == 3:
        foreground = np.any(mask[:, :, :3] > 0, axis=2)
    else:
        raise ValueError(f"Unsupported semantic mask shape: {mask.shape}")

    return foreground.astype(np.uint8)


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (0, 255, 0),
    alpha: float = 0.45,
) -> np.ndarray:
    """Overlay a binary mask on a BGR image."""
    import cv2
    import numpy as np

    if image.ndim == 2:
        base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        base = image.copy()

    mask_bool = mask.astype(bool)
    if mask_bool.shape[:2] != base.shape[:2]:
        mask_bool = cv2.resize(
            mask.astype(np.uint8),
            (base.shape[1], base.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    color_layer = np.zeros_like(base, dtype=np.uint8)
    color_layer[:, :] = color
    blended = cv2.addWeighted(base, 1.0 - alpha, color_layer, alpha, 0)
    output = base.copy()
    output[mask_bool] = blended[mask_bool]
    return output


def _is_mask_like(path: Path) -> bool:
    stem = path.stem.lower()
    return any(stem.endswith(suffix) for suffix in MASK_SUFFIXES)


def _normalized_stem(path: Path) -> str:
    stem = path.stem.lower()
    for suffix in MASK_SUFFIXES:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem
