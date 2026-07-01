"""Synthetic low-light simulation and preprocessing utilities."""

from __future__ import annotations

import cv2
import numpy as np


EXPOSURE_FACTORS = {0: 1.0, 1: 0.75, 2: 0.55, 3: 0.35, 4: 0.22}
GAMMA_VALUES = {0: 1.0, 1: 1.2, 2: 1.6, 3: 2.0, 4: 2.5}
CONTRAST_BLEND = {0: 0.0, 1: 0.08, 2: 0.16, 3: 0.25, 4: 0.34}
NOISE_SIGMA = {0: 0.0, 1: 0.012, 2: 0.026, 3: 0.045, 4: 0.070}
VIGNETTE_STRENGTH = {0: 0.0, 1: 0.18, 2: 0.32, 3: 0.50, 4: 0.66}
GLARE_STRENGTH = {0: 0.0, 1: 0.06, 2: 0.12, 3: 0.20, 4: 0.28}
BLUR_KERNEL = {0: 0, 1: 0, 2: 3, 3: 3, 4: 5}


def apply_lowlight_transform(
    image: np.ndarray,
    severity: int = 2,
    seed: int | None = None,
    mode: str = "mixed",
) -> np.ndarray:
    """Apply a deterministic synthetic low-light transform to a BGR image."""
    bgr = _ensure_bgr_uint8(image)
    severity = int(np.clip(int(severity), 0, 4))
    mode = str(mode or "mixed").lower()
    if severity == 0:
        return bgr.copy()

    rng = np.random.default_rng(seed)
    output = bgr.copy()
    if mode in {"exposure", "mixed"}:
        output = apply_exposure(output, EXPOSURE_FACTORS[severity])
    if mode in {"gamma", "mixed"}:
        output = apply_gamma(output, GAMMA_VALUES[severity])
    if mode in {"mixed"}:
        output = reduce_contrast(output, CONTRAST_BLEND[severity])
        output = _apply_color_temperature_shift(output, severity)
    if mode in {"vignette", "mixed"}:
        output = apply_vignette(output, VIGNETTE_STRENGTH[severity])
    if mode in {"blur", "mixed"} and BLUR_KERNEL[severity] > 0:
        kernel = BLUR_KERNEL[severity]
        output = cv2.GaussianBlur(output, (kernel, kernel), 0)
    if mode in {"noise", "mixed"}:
        output = add_heteroscedastic_noise(output, NOISE_SIGMA[severity], rng)
    if mode in {"glare", "mixed"}:
        output = apply_glare_or_flare(output, GLARE_STRENGTH[severity], seed=None if seed is None else seed + 1009)

    return _ensure_bgr_uint8(output)


def make_lowlight_grid(
    image: np.ndarray,
    severities: list[int] | None = None,
    mode: str = "mixed",
) -> np.ndarray:
    """Return a horizontal grid for original and low-light severities."""
    severities = severities or [0, 1, 2, 3, 4]
    tiles = []
    for severity in severities:
        transformed = apply_lowlight_transform(image, severity=int(severity), seed=1337 + int(severity), mode=mode)
        tile = resize_keep_aspect(transformed, target_h=240)
        stats = compute_lowlight_stats(transformed)
        label = f"s{int(severity)} lum={stats['mean_luminance']:.1f} dark={stats['dark_pixel_ratio']:.2f}"
        _draw_label(tile, label)
        tiles.append(tile)
    return _hstack_padded(tiles)


def compute_lowlight_stats(image: np.ndarray) -> dict:
    """Compute basic luminance statistics for low-light evaluation."""
    bgr = _ensure_bgr_uint8(image)
    y_channel = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)
    mean_lum = float(np.mean(y_channel))
    std_lum = float(np.std(y_channel))
    return {
        "mean_luminance": mean_lum,
        "std_luminance": std_lum,
        "min_luminance": float(np.min(y_channel)),
        "max_luminance": float(np.max(y_channel)),
        "dark_pixel_ratio": float(np.mean(y_channel < 40.0)),
        "contrast_score": float(std_lum / max(1.0, mean_lum)),
    }


def compute_luminance_score(image: np.ndarray) -> float:
    """Return mean Y-channel luminance; lower means darker."""
    if image is None or image.size == 0:
        return float("nan")
    bgr = _ensure_bgr_uint8(image)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    return float(np.mean(ycrcb[:, :, 0]))


def apply_exposure(image: np.ndarray, exposure_factor: float) -> np.ndarray:
    """Scale image exposure in linear intensity space."""
    return _to_uint8(_to_float01(image) * float(exposure_factor))


def apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    """Apply gamma darkening for gamma values above 1."""
    gamma = max(float(gamma), 1e-6)
    return _to_uint8(np.power(_to_float01(image), gamma))


def apply_gamma_exposure(
    image: np.ndarray,
    gamma: float = 1.8,
    exposure: float = 0.6,
) -> np.ndarray:
    """Apply exposure scaling followed by gamma darkening."""
    img = _to_float01(image) * float(exposure)
    gamma = max(float(gamma), 1e-6)
    img = np.power(np.clip(img, 0.0, 1.0), gamma)
    return _to_uint8(img)


def reduce_contrast(image: np.ndarray, blend: float) -> np.ndarray:
    """Blend each pixel toward mean luminance to reduce contrast."""
    img = _to_float01(image)
    blend = float(np.clip(blend, 0.0, 1.0))
    gray = cv2.cvtColor(_ensure_bgr_uint8(image), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    mean_lum = float(np.mean(gray))
    target = np.full_like(img, mean_lum, dtype=np.float32)
    return _to_uint8(img * (1.0 - blend) + target * blend)


def apply_vignette(
    image: np.ndarray,
    strength: float = 0.4,
) -> np.ndarray:
    """Darken image corners with a smooth radial vignette."""
    img = _to_float01(image)
    h, w = img.shape[:2]
    y, x = np.ogrid[:h, :w]
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    radius = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    radius = radius / max(1e-6, float(radius.max()))
    mask = 1.0 - float(strength) * np.clip(radius**1.8, 0.0, 1.0)
    return _to_uint8(img * mask[:, :, None])


def add_lowlight_noise(
    image: np.ndarray,
    sigma: float = 0.03,
    seed: int | None = None,
) -> np.ndarray:
    """Add Gaussian and shot/read-like noise to a dark image."""
    rng = np.random.default_rng(seed)
    img = _to_float01(image)
    read_noise = rng.normal(0.0, float(sigma), size=img.shape)
    shot_scale = float(sigma) * 0.75
    shot_noise = rng.normal(0.0, shot_scale, size=img.shape) * np.sqrt(np.clip(img, 0.0, 1.0) + 1e-3)
    return _to_uint8(img + read_noise + shot_noise)


def add_heteroscedastic_noise(
    image: np.ndarray,
    sigma: float = 0.03,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add darker-pixel-amplified Gaussian noise."""
    rng = rng or np.random.default_rng()
    img = _to_float01(image)
    luminance = cv2.cvtColor(_ensure_bgr_uint8(image), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    dark_gain = 0.45 + 1.35 * (1.0 - luminance)
    read_noise = rng.normal(0.0, float(sigma), size=img.shape).astype(np.float32)
    shot_noise = rng.normal(0.0, float(sigma) * 0.55, size=img.shape).astype(np.float32) * np.sqrt(
        np.clip(img, 0.0, 1.0) + 1e-3
    )
    noisy = img + (read_noise + shot_noise) * dark_gain[:, :, None]
    return _to_uint8(noisy)


def apply_haze_or_fog(
    image: np.ndarray,
    strength: float = 0.25,
) -> np.ndarray:
    """Reduce contrast with a light gray atmospheric veil."""
    img = _to_float01(image)
    strength = float(np.clip(strength, 0.0, 1.0))
    veil = np.full_like(img, 0.72, dtype=np.float32)
    fogged = img * (1.0 - strength) + veil * strength
    contrast = 1.0 - 0.35 * strength
    fogged = (fogged - 0.5) * contrast + 0.5
    return _to_uint8(fogged)


def apply_glare_or_flare(
    image: np.ndarray,
    strength: float = 0.25,
    seed: int | None = None,
) -> np.ndarray:
    """Add a soft flare/glare spot without changing geometry."""
    rng = np.random.default_rng(seed)
    img = _to_float01(image)
    h, w = img.shape[:2]
    cx = rng.uniform(0.15 * w, 0.85 * w)
    cy = rng.uniform(0.05 * h, 0.55 * h)
    radius = rng.uniform(0.12, 0.28) * max(h, w)
    y, x = np.ogrid[:h, :w]
    dist2 = (x - cx) ** 2 + (y - cy) ** 2
    glow = np.exp(-dist2 / (2.0 * radius**2)).astype(np.float32)
    color = np.asarray([0.85, 0.92, 1.0], dtype=np.float32)
    flare = glow[:, :, None] * color[None, None, :] * float(strength)
    return _to_uint8(img + flare)


def apply_clahe_bgr(image: np.ndarray) -> np.ndarray:
    """Apply CLAHE on LAB luminance and return BGR uint8."""
    bgr = _ensure_bgr_uint8(image)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)


def simulate_lowlight(
    image: np.ndarray,
    severity: int = 2,
    seed: int | None = None,
    add_flare: bool = True,
    add_fog: bool = True,
) -> np.ndarray:
    """Compatibility wrapper for older Step 5 low-light scripts."""
    severity = int(np.clip(severity, 1, 4))
    rng = np.random.default_rng(seed)
    transformed = apply_exposure(image, EXPOSURE_FACTORS[severity])
    transformed = apply_gamma(transformed, GAMMA_VALUES[severity])
    transformed = reduce_contrast(transformed, CONTRAST_BLEND[severity])
    transformed = _apply_color_temperature_shift(transformed, severity)
    transformed = apply_vignette(transformed, VIGNETTE_STRENGTH[severity])
    if BLUR_KERNEL[severity] > 0:
        kernel = BLUR_KERNEL[severity]
        transformed = cv2.GaussianBlur(transformed, (kernel, kernel), 0)
    transformed = add_heteroscedastic_noise(transformed, NOISE_SIGMA[severity], rng)
    if add_fog and int(severity) >= 2:
        transformed = apply_haze_or_fog(transformed, strength=0.08 * int(np.clip(severity, 1, 4)))
    if add_flare:
        transformed = apply_glare_or_flare(transformed, GLARE_STRENGTH[severity], seed=None if seed is None else seed + 1009)
    return transformed


def make_lowlight_variants(
    image: np.ndarray,
    severities: list[int] | None = None,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Create standard original/low-light/CLAHE variants for preview or evaluation."""
    severities = severities or [1, 2, 3]
    variants = {"original": _ensure_bgr_uint8(image).copy()}
    for severity in severities:
        variants[f"lowlight_s{int(severity)}"] = simulate_lowlight(image, severity=int(severity), seed=seed + int(severity))
    if 2 in [int(severity) for severity in severities]:
        variants["lowlight_s2_clahe"] = apply_clahe_bgr(variants["lowlight_s2"])
    return variants


def resize_keep_aspect(image: np.ndarray, target_h: int) -> np.ndarray:
    """Resize image to a target height while preserving aspect ratio."""
    bgr = _ensure_bgr_uint8(image)
    scale = float(target_h) / max(1, bgr.shape[0])
    target_w = max(1, int(round(bgr.shape[1] * scale)))
    return cv2.resize(bgr, (target_w, int(target_h)), interpolation=cv2.INTER_AREA)


def _hstack_padded(tiles: list[np.ndarray]) -> np.ndarray:
    if not tiles:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    max_h = max(tile.shape[0] for tile in tiles)
    padded = []
    for tile in tiles:
        if tile.shape[0] < max_h:
            pad = np.zeros((max_h - tile.shape[0], tile.shape[1], 3), dtype=np.uint8)
            tile = np.vstack([tile, pad])
        padded.append(tile)
    return np.hstack(padded)


def _draw_label(image: np.ndarray, text: str) -> None:
    cv2.rectangle(image, (0, 0), (image.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(image, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)


def _apply_color_temperature_shift(image: np.ndarray, severity: int) -> np.ndarray:
    img = _to_float01(image)
    if severity == 1:
        gains = np.asarray([1.05, 1.00, 0.96], dtype=np.float32)
    elif severity == 2:
        gains = np.asarray([1.12, 1.00, 0.90], dtype=np.float32)
    else:
        gains = np.asarray([1.18, 0.98, 0.82], dtype=np.float32)
    return _to_uint8(img * gains[None, None, :])


def _ensure_bgr_uint8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.dtype == np.uint8:
        return image.copy()
    return _to_uint8(_to_float01(image))


def _to_float01(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.max(initial=0.0) > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(image, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
