"""YOLO rail segmentation inference wrapper for predicted-mask LATRack."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


class RailSegmentationModel:
    """Thin wrapper around Ultralytics YOLO segmentation for rail masks."""

    def __init__(
        self,
        weights: str,
        device: str = "0",
        conf: float = 0.25,
        imgsz: int = 640,
        iou: float = 0.7,
    ):
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - dependency guard.
            raise ImportError("ultralytics is required for RailSegmentationModel.") from exc

        weights_path = Path(weights)
        if not weights_path.exists():
            raise FileNotFoundError(f"YOLO weights not found: {weights}")

        self.model = YOLO(str(weights_path))
        self.device = _resolve_inference_device(str(device))
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.iou = float(iou)

    def predict_mask(self, image: np.ndarray) -> np.ndarray | None:
        """Predict and combine all rail instance masks as a binary uint8 mask."""
        instances = self.predict_instances(image)
        if not instances:
            return None

        height, width = image.shape[:2]
        combined = np.zeros((height, width), dtype=np.uint8)
        for instance in instances:
            mask = instance.get("mask")
            if mask is None:
                continue
            combined = np.maximum(combined, mask.astype(np.uint8))
        return (combined > 0).astype(np.uint8) if np.any(combined) else None

    def predict_instances(self, image: np.ndarray) -> list[dict[str, Any]]:
        """Return predicted masks, boxes, confidence, and class ids."""
        if image is None or image.size == 0:
            return []

        results = self.model.predict(
            source=image,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        if result.masks is None or result.masks.data is None:
            return []

        height, width = image.shape[:2]
        masks = result.masks.data.detach().cpu().numpy()
        boxes = result.boxes
        confidences = boxes.conf.detach().cpu().numpy() if boxes is not None and boxes.conf is not None else []
        classes = boxes.cls.detach().cpu().numpy() if boxes is not None and boxes.cls is not None else []
        xyxy = boxes.xyxy.detach().cpu().numpy() if boxes is not None and boxes.xyxy is not None else []

        instances = []
        for index, raw_mask in enumerate(masks):
            mask = (raw_mask > 0.5).astype(np.uint8)
            if mask.shape[:2] != (height, width):
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            instances.append(
                {
                    "mask": (mask > 0).astype(np.uint8),
                    "box": xyxy[index].tolist() if index < len(xyxy) else None,
                    "confidence": float(confidences[index]) if index < len(confidences) else None,
                    "class_id": int(classes[index]) if index < len(classes) else None,
                }
            )
        return instances


def _resolve_inference_device(device: str) -> str:
    requested = str(device)
    if requested.lower() == "cpu":
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return requested
    except Exception:
        pass
    if requested not in {"", "cpu"}:
        print(f"[warning] CUDA device '{requested}' requested but unavailable; using CPU for inference.")
    return "cpu"
