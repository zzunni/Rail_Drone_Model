"""Illumination statistics and routing utilities for LATRack."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class IlluminationStats:
    mean_y: float
    std_y: float
    dark_ratio: float
    bright_ratio: float
    contrast_score: float
    lowlight_score: float
    raw_label: str


@dataclass
class RouterState:
    mode: str
    selected_model: str
    lowlight_count: int
    normal_count: int


class IlluminationRouter:
    """Classify illumination and route between normal and low-light modes."""

    def __init__(
        self,
        lowlight_on_frames: int = 3,
        normal_on_frames: int = 5,
        use_hysteresis: bool = True,
    ):
        self.lowlight_on_frames = max(1, int(lowlight_on_frames))
        self.normal_on_frames = max(1, int(normal_on_frames))
        self.use_hysteresis = bool(use_hysteresis)
        self.mode = "normal"
        self.lowlight_count = 0
        self.normal_count = 0

    def compute_stats(self, image_bgr: np.ndarray) -> IlluminationStats:
        """Compute Y-channel illumination statistics from a BGR image."""
        bgr = _ensure_bgr_uint8(image_bgr)
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        y_channel = ycrcb[:, :, 0].astype(np.float32)

        mean_y = float(np.mean(y_channel))
        std_y = float(np.std(y_channel))
        dark_ratio = float(np.mean(y_channel < 50.0))
        bright_ratio = float(np.mean(y_channel > 200.0))
        contrast_score = float(np.clip(std_y / 64.0, 0.0, 1.0))
        lowlight_score = float(
            0.4 * (1.0 - mean_y / 255.0)
            + 0.4 * dark_ratio
            + 0.2 * (1.0 - contrast_score)
        )
        raw_label = classify_raw_label(mean_y, dark_ratio)

        return IlluminationStats(
            mean_y=mean_y,
            std_y=std_y,
            dark_ratio=dark_ratio,
            bright_ratio=bright_ratio,
            contrast_score=contrast_score,
            lowlight_score=lowlight_score,
            raw_label=raw_label,
        )

    def classify_frame(self, image_bgr: np.ndarray) -> IlluminationStats:
        """Return per-frame illumination stats and raw label."""
        return self.compute_stats(image_bgr)

    def update(self, image_bgr: np.ndarray) -> tuple[RouterState, IlluminationStats]:
        """Update router state and return the selected mode plus stats."""
        stats = self.classify_frame(image_bgr)

        if not self.use_hysteresis:
            self.mode = "low_light" if stats.raw_label in {"low_light", "extreme_low_light"} else "normal"
            self.lowlight_count = int(self.mode == "low_light")
            self.normal_count = int(self.mode == "normal")
            return self.state(), stats

        if stats.raw_label in {"low_light", "extreme_low_light"}:
            self.lowlight_count += 1
            self.normal_count = 0
        elif stats.raw_label in {"normal", "dim"}:
            self.normal_count += 1
            self.lowlight_count = 0

        if self.mode == "normal" and self.lowlight_count >= self.lowlight_on_frames:
            self.mode = "low_light"
        elif self.mode == "low_light" and self.normal_count >= self.normal_on_frames:
            self.mode = "normal"

        return self.state(), stats

    def reset(self) -> None:
        self.mode = "normal"
        self.lowlight_count = 0
        self.normal_count = 0

    def state(self) -> RouterState:
        return RouterState(
            mode=self.mode,
            selected_model="lowlight" if self.mode == "low_light" else "normal",
            lowlight_count=self.lowlight_count,
            normal_count=self.normal_count,
        )


def classify_raw_label(mean_y: float, dark_ratio: float) -> str:
    if mean_y < 35.0 or dark_ratio >= 0.75:
        return "extreme_low_light"
    if mean_y < 55.0 or dark_ratio >= 0.60:
        return "low_light"
    if mean_y < 85.0 or dark_ratio >= 0.45:
        return "dim"
    return "normal"


def apply_clahe_bgr(image_bgr: np.ndarray) -> np.ndarray:
    """Apply CLAHE to LAB luminance and return BGR uint8."""
    bgr = _ensure_bgr_uint8(image_bgr)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_channel)
    return cv2.cvtColor(cv2.merge([l_eq, a_channel, b_channel]), cv2.COLOR_LAB2BGR)


def gamma_brighten_bgr(image_bgr: np.ndarray, gamma: float = 0.65) -> np.ndarray:
    """Brighten a BGR image with gamma < 1 in normalized 0-1 space."""
    bgr = _ensure_bgr_uint8(image_bgr)
    gamma = max(0.05, float(gamma))
    image_float = bgr.astype(np.float32) / 255.0
    brightened = np.power(np.clip(image_float, 0.0, 1.0), gamma)
    return np.clip(np.rint(brightened * 255.0), 0, 255).astype(np.uint8)


def _ensure_bgr_uint8(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("image_bgr must be a non-empty image")
    array = np.asarray(image)
    if array.ndim == 2:
        array = cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected BGR image with shape HxWx3, got {array.shape}")
    if array.dtype == np.uint8:
        return array.copy()
    array = array.astype(np.float32)
    if float(np.max(array)) <= 1.5:
        array = array * 255.0
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)
