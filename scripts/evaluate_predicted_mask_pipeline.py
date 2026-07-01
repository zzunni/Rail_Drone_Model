"""Evaluate predicted-mask LATRack pipeline against GT-mask centerlines."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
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
    raise SystemExit("OpenCV is required. Activate the project virtual environment first.") from exc

import numpy as np  # noqa: E402

from latrack.centerline import CenterlineCandidate, extract_centerline_candidates  # noqa: E402
from latrack.coco_utils import (  # noqa: E402
    build_annotations_by_image,
    build_category_map,
    find_image_path,
    load_coco_json,
    make_combined_mask_for_image,
)
from latrack.geometry_constraints import cleanup_binary_mask, score_physical_plausibility  # noqa: E402
from latrack.metrics import bottom_x, centerline_jitter  # noqa: E402
from latrack.segmentation_model import RailSegmentationModel  # noqa: E402


DATASETS = {
    "track_and_human_coco": PROJECT_ROOT / "data" / "raw" / "track_and_human_coco",
    "erdc_rail_line_coco": PROJECT_ROOT / "data" / "raw" / "erdc_rail_line_coco",
}
SPLITS = ("valid", "val", "train", "test")
RAIL_CATEGORY_KEYWORDS = ("rail", "track", "line")
EXCLUDED_CATEGORY_KEYWORDS = ("person", "human")
FRAME_FIELDS = [
    "pipeline_variant",
    "frame_index",
    "file_name",
    "predicted_mask_available",
    "candidate_available_gt",
    "candidate_available_pred",
    "selected_available_gt",
    "selected_available_pred",
    "paired_centerline_delta_pred_vs_gt",
    "paired_bottom_delta_pred_vs_gt",
    "mask_iou",
    "physical_score",
    "reject_reason",
    "mask_support",
    "zigzag_ratio",
    "max_lateral_jump",
    "mean_curvature",
    "runtime_ms",
]
SUMMARY_FIELDS = [
    "dataset",
    "split",
    "pipeline_variant",
    "num_frames",
    "mask_availability_rate",
    "mean_mask_iou",
    "mean_paired_centerline_delta",
    "mean_paired_bottom_delta",
    "selected_rate_predicted",
    "mean_physical_score",
    "reject_rate",
    "mean_mask_support",
    "mean_zigzag_ratio",
    "mean_max_lateral_jump",
    "mean_curvature",
    "fps",
]


def main() -> None:
    args = parse_args()
    dataset_root = DATASETS[args.dataset]
    split_dir = resolve_split(dataset_root, args.split)
    if split_dir is None:
        raise SystemExit(f"Split not found: {args.split}")

    annotation_path = split_dir / "_annotations.coco.json"
    if not annotation_path.is_file():
        raise SystemExit(f"Annotation file not found: {annotation_path}")

    model = RailSegmentationModel(args.weights, device=args.device, conf=args.conf, imgsz=args.imgsz)
    coco = load_coco_json(annotation_path)
    category_map = build_category_map(coco)
    rail_category_ids = find_rail_category_ids(category_map)
    annotations_by_image = build_annotations_by_image(coco)
    images = sorted(coco.get("images", []), key=lambda item: str(item.get("file_name", "")))
    if args.max_frames:
        images = images[: args.max_frames]

    rows = []
    for frame_index, image_info in enumerate(images):
        image_path = find_image_path(split_dir, str(image_info.get("file_name", "")))
        if image_path is None:
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue

        annotations = [
            annotation
            for annotation in annotations_by_image.get(int(image_info.get("id")), [])
            if int(annotation.get("category_id", -1)) in rail_category_ids
        ]
        gt_mask = make_combined_mask_for_image(image_info, annotations, *image.shape[:2])

        start = time.perf_counter()
        pred_mask = model.predict_mask(image)
        if pred_mask is None:
            pred_mask = np.zeros_like(gt_mask, dtype=np.uint8)
            has_pred_mask = False
        else:
            has_pred_mask = True

        variants = pipeline_variants(args)
        for variant_name, geometry_refine, component_aware in variants:
            variant_start = time.perf_counter()
            work_pred_mask = cleanup_binary_mask(pred_mask) if (geometry_refine or component_aware) else pred_mask
            gt_candidates = extract_centerline_candidates(
                gt_mask,
                mode=args.mode,
                image_shape=image.shape,
                max_candidates=args.max_candidates,
                target_x_ratio=args.target_x_ratio,
                apply_geometry_refinement=geometry_refine,
                component_aware=component_aware,
            )
            pred_candidates = extract_centerline_candidates(
                work_pred_mask,
                mode=args.mode,
                image_shape=image.shape,
                max_candidates=args.max_candidates,
                target_x_ratio=args.target_x_ratio,
                apply_geometry_refinement=geometry_refine,
                component_aware=component_aware,
            )
            selected_gt = gt_candidates[0] if gt_candidates else None
            selected_pred = pred_candidates[0] if pred_candidates else None
            runtime_ms = (time.perf_counter() - variant_start) * 1000.0
            geom = selected_geometry_metrics(selected_pred, work_pred_mask, image.shape[1], image.shape[0], args.target_x_ratio)

            rows.append(
                {
                "pipeline_variant": variant_name,
                "frame_index": frame_index,
                "file_name": image_path.name,
                "predicted_mask_available": has_pred_mask,
                "candidate_available_gt": bool(gt_candidates),
                "candidate_available_pred": bool(pred_candidates),
                "selected_available_gt": selected_gt is not None,
                "selected_available_pred": selected_pred is not None,
                "paired_centerline_delta_pred_vs_gt": _fmt(paired_centerline_delta(selected_pred, selected_gt, image.shape[1])),
                "paired_bottom_delta_pred_vs_gt": _fmt(paired_bottom_delta(selected_pred, selected_gt, image.shape[1])),
                "mask_iou": _fmt(binary_mask_iou(gt_mask, pred_mask)),
                "physical_score": _fmt(geom["physical_score"]),
                "reject_reason": geom["reject_reason"],
                "mask_support": _fmt(geom["mask_support"]),
                "zigzag_ratio": _fmt(geom["zigzag_ratio"]),
                "max_lateral_jump": _fmt(geom["max_lateral_jump"]),
                "mean_curvature": _fmt(geom["mean_curvature"]),
                "runtime_ms": _fmt(runtime_ms),
                }
            )

    output_dir = PROJECT_ROOT / "outputs" / "logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_csv = output_dir / f"eval_predicted_mask_{args.dataset}_{split_dir.name}.csv"
    summary_csv = output_dir / f"eval_predicted_mask_{args.dataset}_{split_dir.name}_summary.csv"
    write_csv(frame_csv, FRAME_FIELDS, rows)
    summary_rows = [
        summarize(args.dataset, split_dir.name, variant, [row for row in rows if row["pipeline_variant"] == variant])
        for variant in sorted({str(row["pipeline_variant"]) for row in rows})
    ]
    write_csv(summary_csv, SUMMARY_FIELDS, summary_rows)
    print(f"wrote: {frame_csv.relative_to(PROJECT_ROOT)}")
    print(f"summary: {summary_csv.relative_to(PROJECT_ROOT)}")


def binary_mask_iou(mask_a, mask_b) -> float:
    a = np.asarray(mask_a) > 0
    b = np.asarray(mask_b) > 0
    if a.shape != b.shape:
        b = cv2.resize(b.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return float("nan")
    return float(np.logical_and(a, b).sum() / union)


def paired_centerline_delta(
    pred: CenterlineCandidate | None,
    gt: CenterlineCandidate | None,
    image_w: int,
) -> float:
    if pred is None or gt is None or image_w <= 0:
        return float("nan")
    delta = centerline_jitter(pred.points, gt.points)
    return float(delta / image_w) if np.isfinite(delta) else float("nan")


def paired_bottom_delta(
    pred: CenterlineCandidate | None,
    gt: CenterlineCandidate | None,
    image_w: int,
) -> float:
    if pred is None or gt is None or image_w <= 0:
        return float("nan")
    return float(abs(bottom_x(pred.points) - bottom_x(gt.points)) / image_w)


def summarize(dataset: str, split: str, variant: str, rows: list[dict[str, object]]) -> dict[str, object]:
    runtimes = [_as_float(row["runtime_ms"]) for row in rows]
    mean_runtime = _nanmean(runtimes)
    return {
        "dataset": dataset,
        "split": split,
        "pipeline_variant": variant,
        "num_frames": len(rows),
        "mask_availability_rate": _fmt(np.mean([_as_bool(row["predicted_mask_available"]) for row in rows]) if rows else float("nan")),
        "mean_mask_iou": _fmt(_nanmean([_as_float(row["mask_iou"]) for row in rows])),
        "mean_paired_centerline_delta": _fmt(_nanmean([_as_float(row["paired_centerline_delta_pred_vs_gt"]) for row in rows])),
        "mean_paired_bottom_delta": _fmt(_nanmean([_as_float(row["paired_bottom_delta_pred_vs_gt"]) for row in rows])),
        "selected_rate_predicted": _fmt(np.mean([_as_bool(row["selected_available_pred"]) for row in rows]) if rows else float("nan")),
        "mean_physical_score": _fmt(_nanmean([_as_float(row["physical_score"]) for row in rows])),
        "reject_rate": _fmt(np.mean([bool(str(row.get("reject_reason", ""))) for row in rows]) if rows else float("nan")),
        "mean_mask_support": _fmt(_nanmean([_as_float(row["mask_support"]) for row in rows])),
        "mean_zigzag_ratio": _fmt(_nanmean([_as_float(row["zigzag_ratio"]) for row in rows])),
        "mean_max_lateral_jump": _fmt(_nanmean([_as_float(row["max_lateral_jump"]) for row in rows])),
        "mean_curvature": _fmt(_nanmean([_as_float(row["mean_curvature"]) for row in rows])),
        "fps": _fmt(1000.0 / mean_runtime if mean_runtime and np.isfinite(mean_runtime) else float("nan")),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate predicted-mask pipeline against GT masks.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="track_and_human_coco")
    parser.add_argument("--split", default="valid")
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--mode", default="track_human")
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-candidates", type=int, default=5)
    parser.add_argument("--target-x-ratio", type=float, default=0.5)
    parser.add_argument("--geometry-refine", action="store_true")
    parser.add_argument("--component-aware", action="store_true")
    parser.add_argument("--compare-geometry-refine", action="store_true")
    return parser.parse_args()


def pipeline_variants(args: argparse.Namespace) -> list[tuple[str, bool, bool]]:
    if args.compare_geometry_refine:
        return [
            ("raw_predicted_mask_pipeline", False, False),
            ("geometry_refined_pipeline", True, True),
        ]
    return [("predicted_mask_pipeline", bool(args.geometry_refine), bool(args.component_aware))]


def selected_geometry_metrics(
    candidate: CenterlineCandidate | None,
    mask: np.ndarray,
    image_w: int,
    image_h: int,
    target_x_ratio: float,
) -> dict[str, object]:
    if candidate is None:
        return {
            "physical_score": float("nan"),
            "reject_reason": "",
            "mask_support": float("nan"),
            "zigzag_ratio": float("nan"),
            "max_lateral_jump": float("nan"),
            "mean_curvature": float("nan"),
        }
    metadata = getattr(candidate, "metadata", {}) or {}
    if "physical_score" in metadata:
        return {
            "physical_score": metadata.get("physical_score", float("nan")),
            "reject_reason": metadata.get("reject_reason", ""),
            "mask_support": metadata.get("mask_support", float("nan")),
            "zigzag_ratio": metadata.get("zigzag_ratio", float("nan")),
            "max_lateral_jump": metadata.get("max_lateral_jump", float("nan")),
            "mean_curvature": metadata.get("mean_abs_curvature", float("nan")),
        }
    scores = score_physical_plausibility(candidate.points, mask, image_w, image_h, target_x_ratio)
    return {
        "physical_score": scores.physical_score,
        "reject_reason": scores.reject_reason,
        "mask_support": scores.mask_support,
        "zigzag_ratio": scores.zigzag_ratio,
        "max_lateral_jump": scores.max_lateral_jump,
        "mean_curvature": scores.mean_abs_curvature,
    }


def resolve_split(dataset_root: Path, requested_split: str) -> Path | None:
    candidate = dataset_root / requested_split
    if candidate.is_dir():
        return candidate
    for split in SPLITS:
        fallback = dataset_root / split
        if fallback.is_dir():
            return fallback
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


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return "" if not np.isfinite(number) else f"{number:.6f}"


def _as_float(value) -> float:
    if value in ("", None):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() in {"true", "1", "yes"}


def _nanmean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.mean(arr))


if __name__ == "__main__":
    main()
