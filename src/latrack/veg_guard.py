"""Vegetation corridor-risk scoring for LATRack."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class VegetationRisk:
    risk_score: float
    corridor_overlap_ratio: float
    rail_overlap_ratio: float
    level: str
    veg_pixels_in_corridor: int
    corridor_pixels: int


def corridor_mask_from_centerline(
    points: np.ndarray,
    image_h: int,
    image_w: int,
    width_px: int = 80,
) -> np.ndarray:
    """Rasterize a corridor band around a selected centerline."""
    mask = np.zeros((int(image_h), int(image_w)), dtype=np.uint8)
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return mask
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] < 2:
        return mask
    int_points = np.rint(pts).astype(np.int32)
    thickness = max(1, int(width_px))
    for p1, p2 in zip(int_points[:-1], int_points[1:]):
        cv2.line(mask, tuple(p1), tuple(p2), 1, thickness, cv2.LINE_AA)
    return (mask > 0).astype(np.uint8)


def score_vegetation_risk(
    veg_mask: np.ndarray | None,
    corridor_mask: np.ndarray | None,
    rail_mask: np.ndarray | None = None,
) -> VegetationRisk:
    """Compute R_veg from vegetation overlap inside the selected corridor."""
    if veg_mask is None or corridor_mask is None:
        return VegetationRisk(0.0, 0.0, 0.0, "none", 0, 0)

    veg = np.asarray(veg_mask) > 0
    corridor = np.asarray(corridor_mask) > 0
    if veg.shape != corridor.shape:
        veg = cv2.resize(veg.astype(np.uint8), (corridor.shape[1], corridor.shape[0]), interpolation=cv2.INTER_NEAREST) > 0

    corridor_pixels = int(corridor.sum())
    veg_in_corridor = int(np.logical_and(veg, corridor).sum())
    corridor_overlap = veg_in_corridor / max(1, corridor_pixels)

    rail_overlap = 0.0
    if rail_mask is not None:
        rail = np.asarray(rail_mask) > 0
        if rail.shape != corridor.shape:
            rail = cv2.resize(rail.astype(np.uint8), (corridor.shape[1], corridor.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        rail_overlap = float(np.logical_and(veg, rail).sum() / max(1, int(rail.sum())))

    risk = 0.5 * float(corridor_overlap) + 0.5 * float(rail_overlap)
    return VegetationRisk(
        risk_score=risk,
        corridor_overlap_ratio=float(corridor_overlap),
        rail_overlap_ratio=float(rail_overlap),
        level=risk_level(risk),
        veg_pixels_in_corridor=veg_in_corridor,
        corridor_pixels=corridor_pixels,
    )


def risk_level(score: float) -> str:
    if score >= 0.15:
        return "maintenance_warning"
    if score >= 0.05:
        return "caution"
    if score > 0:
        return "trace"
    return "normal"
