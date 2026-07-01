"""Adaptive LATRack runtime using illumination routing and quality scoring."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    venv_python = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_python.is_file() and Path(sys.executable).resolve() != venv_python.resolve():
        os.execv(str(venv_python), [str(venv_python), *sys.argv])
    raise SystemExit("OpenCV is required. Activate the project virtual environment first.") from exc

import numpy as np  # noqa: E402

from latrack.illumination_router import IlluminationRouter, apply_clahe_bgr, gamma_brighten_bgr  # noqa: E402
from latrack.dynamic_corridor_gate import DynamicCorridorGateConfig, DynamicCorridorGateScore, MotionAwareDynamicCorridorGate  # noqa: E402
from latrack.rail_geometry_predictor import RailGeometryPredictor, RailGeometryPredictorConfig, RailPredictionResult  # noqa: E402
from latrack.runtime_quality import analyze_centerline_quality, compute_prediction_quality  # noqa: E402
from latrack.temporal_path_filter import PathFilterConfig, PathFilterResult, TemporalPathFilter  # noqa: E402
from latrack.track_identity_memory import TrackIdentityMemory, TrackIdentityMemoryConfig  # noqa: E402
from latrack.track_candidate_selector import CandidateSelectorConfig, build_track_candidates, select_best_candidate  # noqa: E402


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".lrf"}
CSV_FIELDS = [
    "frame_id",
    "source_path",
    "router_raw_label",
    "router_mode",
    "selected_model",
    "selected_variant",
    "mean_y",
    "std_y",
    "dark_ratio",
    "contrast_score",
    "lowlight_score",
    "rail_prior_mode",
    "rail_prior_available",
    "rail_prediction_confidence",
    "rail_prediction_distance_norm",
    "rail_bottom_prediction_distance_norm",
    "rail_angle_diff",
    "rail_curvature_diff_norm",
    "rail_prediction_energy",
    "rail_prior_reject_reasons",
    "rail_prior_used",
    "rail_prior_debug_drawn",
    "dynamic_corridor_mode",
    "dynamic_corridor_available",
    "dynamic_trusted_anchor_available",
    "dynamic_trusted_anchor_age",
    "dynamic_anchor_frozen",
    "dynamic_trusted_update_allowed",
    "dynamic_corridor_overlap",
    "dynamic_bottom_corridor_overlap",
    "dynamic_mean_violation_norm",
    "dynamic_bottom_violation_norm",
    "dynamic_bottom_jump_norm",
    "dynamic_bottom_offset_norm",
    "dynamic_mean_offset_norm",
    "dynamic_cumulative_bottom_drift_norm",
    "dynamic_cumulative_mean_drift_norm",
    "dynamic_drift_direction_consistency",
    "dynamic_drift_suspected",
    "dynamic_drift_confirmed",
    "dynamic_drift_lockout_active",
    "dynamic_drift_lockout_direction",
    "dynamic_safe_reacquire_candidate",
    "dynamic_safe_reacquire_count",
    "dynamic_lockout_reject",
    "dynamic_lockout_reject_reasons",
    "dynamic_consecutive_safe_update_count",
    "dynamic_safety_gate_reject",
    "dynamic_safety_gate_reject_reasons",
    "dynamic_recently_unstable",
    "dynamic_active_blocked",
    "dynamic_active_block_until_frame",
    "dynamic_last_unstable_frame_id",
    "dynamic_switch_suspected",
    "dynamic_switch_confirmed",
    "dynamic_pending_switch_count",
    "dynamic_corridor_penalty",
    "dynamic_corridor_reject_reasons",
    "identity_memory_mode",
    "identity_memory_available",
    "identity_state",
    "memory_overlap",
    "bottom_memory_overlap",
    "bottom_identity_jump_norm",
    "identity_penalty",
    "switch_penalty",
    "identity_reject_reasons",
    "identity_switch_candidate_count",
    "identity_lost_count",
    "identity_memory_used",
    "identity_debug_drawn",
    "target_lock_enabled",
    "allow_auto_switch",
    "target_memory_available",
    "target_memory_overlap",
    "target_bottom_memory_overlap",
    "target_bottom_jump_norm",
    "target_penalty",
    "target_reject_reasons",
    "target_locked_frame_id",
    "target_relocalization_allowed",
    "auto_switch_allowed",
    "auto_switch_used",
    "raw_detection_available",
    "raw_mask_available",
    "raw_num_masks",
    "raw_num_components",
    "raw_best_conf",
    "selected_candidate_available",
    "selected_mask_available",
    "selected_centerline_available",
    "has_mask",
    "conf",
    "area_ratio",
    "vertical_extent_ratio",
    "bottom_support_ratio",
    "num_components",
    "num_valid_candidates",
    "candidate_component_id",
    "candidate_total_score",
    "candidate_geometry_score",
    "candidate_reject_reasons",
    "candidate_near_valid_count",
    "best_rejected_candidate_score",
    "best_rejected_candidate_reasons",
    "best_rejected_area_ratio",
    "best_rejected_bottom_support_ratio",
    "best_rejected_vertical_extent_ratio",
    "best_rejected_zigzag_score",
    "best_rejected_fit_residual",
    "has_centerline",
    "num_centerline_points",
    "zigzag_score",
    "quality_score",
    "is_reliable",
    "status",
    "fallback_used",
    "runtime_ms",
    "fps",
    "temporal_filter",
    "path_filter_status",
    "path_accepted",
    "innovation_norm",
    "bottom_jump_norm",
    "temporal_zigzag_score",
    "temporal_curvature_score",
    "temporal_energy",
    "update_gain",
    "reject_reasons",
    "final_path_drawn",
    "active_path_valid",
    "num_active_paths_drawn",
    "display_status",
    "no_track_reason",
    "path_source",
    "predictive_hold_enabled",
    "predictive_hold_active",
    "predictive_hold_count",
    "predictive_hold_confidence",
    "propagated_path_drawn",
    "propagated_from_frame_id",
    "propagated_using",
    "measurement_available",
    "measurement_rejected_but_hold_used",
    "predictive_hold_stop_reason",
]


@dataclass
class DetectionMeta:
    num_masks: int = 0
    best_conf: float | None = None


@dataclass
class CandidateResult:
    model_name: str
    variant: str
    mask: np.ndarray | None
    confidence: float | None
    quality: dict
    track_candidates: list
    track_candidate: object | None
    detection: DetectionMeta


def main() -> int:
    args = parse_args()
    source = resolve_path(args.source)
    out = resolve_path(args.out)
    log_csv = resolve_path(args.log_csv)
    normal_weights = resolve_path(args.normal_weights)
    lowlight_weights = resolve_path(args.lowlight_weights)

    if not source.exists():
        print(f"ERROR: source not found: {display_path(source)}")
        return 1
    if not normal_weights.is_file():
        print(f"ERROR: normal weights not found: {display_path(normal_weights)}")
        return 1
    if not lowlight_weights.is_file():
        print(f"ERROR: low-light weights not found: {display_path(lowlight_weights)}")
        return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics is required for runtime inference.")
        return 1

    normal_model = YOLO(str(normal_weights))
    lowlight_model = YOLO(str(lowlight_weights))
    is_video_source = is_video(source)
    use_hysteresis = parse_bool(args.use_hysteresis) and not args.instant_routing
    router = IlluminationRouter(use_hysteresis=use_hysteresis)
    rail_predictor = build_rail_predictor(args)
    identity_memory = build_identity_memory(args)
    dynamic_corridor = build_dynamic_corridor(args)
    path_filter = TemporalPathFilter(
        PathFilterConfig(
            max_mean_innovation_norm=args.max_mean_innovation,
            max_bottom_jump_norm=args.max_bottom_jump,
            max_zigzag_score=args.max_zigzag_score,
            max_curvature_score=args.max_curvature_score,
            hold_to_lost_frames=args.hold_to_lost_frames,
        )
    )

    context = {
        "normal": normal_model,
        "lowlight": lowlight_model,
        "previous_smoothed_centerline": None,
        "path_filter": path_filter,
        "previous_mode": None,
        "mode_switch_count": 0,
        "relocalize_key": None,
        "relocalize_count": 0,
        "rail_predictor": rail_predictor,
        "identity_memory": identity_memory,
        "dynamic_corridor": dynamic_corridor,
        "last_measured_centerline": None,
        "last_filtered_centerline": None,
        "last_path_quality": 0.0,
        "last_accepted_frame_id": None,
        "last_path_velocity": None,
        "last_target_locked": False,
        "predictive_hold_count": 0,
    }

    if is_video_source:
        return run_video(source, out, log_csv, router, context, args)
    return run_images(source, out, log_csv, router, context, args)


def run_images(
    source: Path,
    out_dir: Path,
    log_csv: Path,
    router: IlluminationRouter,
    context: dict,
    args: argparse.Namespace,
) -> int:
    image_paths = list_source_images(source)
    stride = max(1, int(args.stride))
    image_paths = image_paths[::stride]
    if args.max_frames:
        image_paths = image_paths[: args.max_frames]
    if not image_paths:
        if source.is_file():
            print(f"ERROR: source file is not readable as video or image: {display_path(source)}")
        else:
            print(f"ERROR: no images found in folder: {display_path(source)}")
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for frame_id, image_path in enumerate(image_paths):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[warning] unreadable image: {display_path(image_path)}")
            continue
        if args.reset_each_image:
            context["previous_smoothed_centerline"] = None
            context["path_filter"].reset()
            if context.get("identity_memory") is not None:
                context["identity_memory"].reset()
            if context.get("dynamic_corridor") is not None:
                context["dynamic_corridor"].reset()
            reset_predictive_hold_state(context)
        preview, row = process_frame(frame_id, relative_path(image_path), image, router, context, args)
        out_path = out_dir / f"{frame_id:06d}_{safe_stem(image_path)}_latrack.jpg"
        cv2.imwrite(str(out_path), preview)
        rows.append(row)
        print(f"saved: {display_path(out_path)} status={row['status']} mode={row['router_mode']}")

    write_outputs(rows, log_csv)
    print(f"log: {display_path(log_csv)}")
    return 0


def run_video(
    source: Path,
    out_path: Path,
    log_csv: Path,
    router: IlluminationRouter,
    context: dict,
    args: argparse.Namespace,
) -> int:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        print(f"ERROR: could not open video: {display_path(source)}")
        return 1

    fps_in = capture.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height))
    rows = []
    frame_index = 0
    kept = 0
    stride = max(1, int(args.stride))

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % stride != 0:
            frame_index += 1
            continue
        if args.max_frames and kept >= args.max_frames:
            break
        if args.reset_each_image:
            context["previous_smoothed_centerline"] = None
            context["path_filter"].reset()
            if context.get("identity_memory") is not None:
                context["identity_memory"].reset()
            if context.get("dynamic_corridor") is not None:
                context["dynamic_corridor"].reset()
            reset_predictive_hold_state(context)
        preview, row = process_frame(frame_index, f"{source.name}:{frame_index}", frame, router, context, args)
        writer.write(preview)
        rows.append(row)
        frame_index += 1
        kept += 1

    capture.release()
    writer.release()
    write_outputs(rows, log_csv)
    print(f"video: {display_path(out_path)}")
    print(f"log: {display_path(log_csv)}")
    return 0


def process_frame(
    frame_id: int,
    source_path: str,
    image: np.ndarray,
    router: IlluminationRouter,
    context: dict,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, object]]:
    start = time.perf_counter()
    router_state, stats = router.update(image)
    router_mode = forced_or_router_mode(args.mode, router_state.mode)
    selected_model_name = "lowlight" if router_mode == "low_light" else "normal"
    primary_model = context[selected_model_name]
    other_model_name = "normal" if selected_model_name == "lowlight" else "lowlight"
    previous_centerline = context.get("previous_smoothed_centerline")
    path_filter: TemporalPathFilter = context["path_filter"]
    lost_count = int(getattr(path_filter, "rejected_frames", 0))
    prior_path_status = current_path_filter_status(path_filter)
    rail_predictor = context.get("rail_predictor")
    rail_prediction = predict_rail_prior(rail_predictor, image.shape)
    identity_memory = context.get("identity_memory")
    dynamic_corridor = context.get("dynamic_corridor")

    candidates = []
    raw_candidate = evaluate_candidate(primary_model, selected_model_name, "raw", image, image, args, previous_centerline, lost_count, prior_path_status, rail_predictor, rail_prediction, identity_memory)
    candidates.append(raw_candidate)

    fallback_used = False
    fallback_plan = build_fallback_plan(args, stats.raw_label, raw_candidate, other_model_name)
    if parse_bool(args.fallback) and fallback_plan and not raw_candidate.quality["is_reliable"]:
        clahe = apply_clahe_bgr(image)
        gamma = gamma_brighten_bgr(image, gamma=0.65)
        variant_images = {"clahe": clahe, "gamma": gamma, "emergency": image}
        for variant, model_name in fallback_plan:
            model = primary_model if model_name == selected_model_name else context[model_name]
            candidates.append(
                evaluate_candidate(
                    model,
                    model_name,
                    variant,
                    variant_images[variant],
                    image,
                    args,
                    previous_centerline,
                    lost_count,
                    prior_path_status,
                    rail_predictor,
                    rail_prediction,
                    identity_memory,
                )
            )
            if any(candidate.quality["is_reliable"] for candidate in candidates):
                break
        fallback_used = True

    selected = select_runtime_candidate(candidates)
    raw_centerline = selected.quality["centerline"]
    dynamic_score = score_dynamic_corridor(dynamic_corridor, selected, frame_id, image.shape)
    dynamic_rejected = dynamic_corridor_rejects(dynamic_score, args)
    if dynamic_rejected:
        filtered_centerline = np.empty((0, 2), dtype=np.float32)
        predicted_centerline = _as_centerline(dynamic_score.predicted_centerline)
        temporal_result = empty_path_filter_result("searching", raw_centerline, filtered_centerline, accepted=False)
        temporal_result.reject_reasons.extend(dynamic_score.reject_reasons)
        status = "searching"
    else:
        filtered_centerline, predicted_centerline, temporal_result, status = apply_temporal_filter(
            raw_centerline,
            selected,
            image.shape,
            previous_centerline,
            context,
            args,
        )
        filtered_centerline, temporal_result, status = maybe_confirm_relocalization(
            selected,
            raw_centerline,
            filtered_centerline,
            temporal_result,
            status,
            prior_path_status,
            context,
        )
    if selected.track_candidate is None and not dynamic_rejected:
        has_previous = previous_centerline is not None and np.asarray(previous_centerline).shape[0] >= 2
        if temporal_result.status == "lost":
            status = "lost"
        elif has_previous:
            status = "hold_previous"
        else:
            status = "no_track"

    measured_active, _ = compute_active_path_policy(
        selected,
        temporal_result,
        valid_candidate_count=sum(1 for candidate in selected.track_candidates if not candidate.reject_reasons),
    )
    if dynamic_rejected:
        measured_active = False
    hold_info = default_predictive_hold_info(args)
    if measured_active:
        update_last_accepted_path_state(context, raw_centerline, filtered_centerline, frame_id, selected, identity_memory)
        hold_info["path_source"] = "measured"
    elif dynamic_rejected:
        hold_info["path_source"] = "none"
    else:
        hold_info = maybe_apply_predictive_hold(
            context,
            args,
            frame_id,
            image.shape,
            rail_prediction,
            selected,
        )
        if hold_info["predictive_hold_active"]:
            filtered_centerline = hold_info["centerline"]
            status = "propagated"

    if context.get("previous_mode") is not None and context["previous_mode"] != router_mode:
        context["mode_switch_count"] += 1
    context["previous_mode"] = router_mode

    runtime_ms = (time.perf_counter() - start) * 1000.0
    fps = 1000.0 / runtime_ms if runtime_ms > 0 else 0.0
    row = make_row(
        frame_id,
        source_path,
        stats,
        router_mode,
        selected,
        status,
        fallback_used,
        runtime_ms,
        fps,
        temporal_result,
        args.temporal_filter,
        raw_candidate,
        rail_prediction,
        args,
        identity_memory,
        hold_info,
        dynamic_score,
        dynamic_rejected,
    )
    update_dynamic_corridor_after_frame(dynamic_corridor, filtered_centerline, image.shape, frame_id, row, dynamic_score)
    update_rail_prior_after_frame(rail_predictor, filtered_centerline, image.shape, frame_id, row)
    update_identity_memory_after_frame(identity_memory, filtered_centerline, image.shape, frame_id, row)
    preview = draw_preview(
        image,
        selected.mask,
        raw_centerline,
        filtered_centerline,
        predicted_centerline,
        rail_prediction.predicted_centerline if rail_prediction.available else None,
        identity_memory.memory_centerline if identity_memory is not None else None,
        identity_memory.long_term_target_centerline if identity_memory is not None else None,
        dynamic_score,
        selected.track_candidates,
        row,
        args,
    )
    return preview, row


def evaluate_candidate(
    model,
    model_name: str,
    variant: str,
    inference_image: np.ndarray,
    original_image: np.ndarray,
    args: argparse.Namespace,
    previous_centerline: np.ndarray | None,
    lost_count: int,
    path_filter_status: str,
    rail_predictor,
    rail_prediction: RailPredictionResult,
    identity_memory,
) -> CandidateResult:
    mask, confidence, detection = predict_best_mask(model, inference_image, original_image.shape, args)
    track_candidates = build_track_candidates(
        mask,
        original_image.shape,
        confidence,
        previous_centerline=previous_centerline,
        lost_count=lost_count,
        path_filter_status=path_filter_status,
        rail_predictor=rail_predictor,
        rail_prediction_result=rail_prediction,
        rail_prior_weight=args.rail_prior_weight,
        identity_memory=identity_memory,
        identity_memory_weight=args.identity_memory_weight,
        identity_switch_penalty_weight=args.identity_switch_penalty,
    )
    track_candidate = select_best_candidate(track_candidates)
    selected_mask = track_candidate.mask if track_candidate is not None else None
    quality = compute_prediction_quality(
        selected_mask,
        original_image.shape,
        confidence=confidence,
        previous_centerline=previous_centerline,
    )
    if track_candidate is not None:
        centerline_quality = analyze_centerline_quality(track_candidate.centerline, original_image.shape, previous_centerline=previous_centerline)
        quality["centerline"] = track_candidate.centerline
        quality["centerline_quality"] = centerline_quality
        quality["total_quality_score"] = float(
            np.clip(
                0.55 * float(quality["mask_quality"].score)
                + 0.25 * float(centerline_quality.score)
                + 0.20 * track_candidate.total_score,
                0.0,
                1.0,
            )
        )
        quality["is_reliable"] = bool(
            quality["mask_quality"].has_mask
            and centerline_quality.has_centerline
            and quality["mask_quality"].score >= 0.30
            and centerline_quality.score >= 0.30
            and not track_candidate.reject_reasons
            and 0.001 <= track_candidate.area_ratio <= 0.30
        )
    return CandidateResult(model_name, variant, selected_mask, confidence, quality, track_candidates, track_candidate, detection)


def select_runtime_candidate(candidates: list[CandidateResult]) -> CandidateResult:
    valid = [candidate for candidate in candidates if candidate.track_candidate is not None]
    if valid:
        return max(valid, key=lambda item: float(item.quality["total_quality_score"]))
    return max(candidates, key=lambda item: float(item.quality["total_quality_score"]))


def build_rail_predictor(args: argparse.Namespace) -> RailGeometryPredictor | None:
    if args.rail_prior == "none":
        return None
    config = RailGeometryPredictorConfig(
        enabled=True,
        history_size=args.rail_prior_history,
        poly_degree=args.rail_prior_degree,
        prediction_confidence_decay=args.prediction_confidence_decay,
        max_prediction_distance_norm=args.max_prediction_distance,
        max_bottom_prediction_distance_norm=args.max_bottom_prediction_distance,
    )
    return RailGeometryPredictor(config)


def build_identity_memory(args: argparse.Namespace) -> TrackIdentityMemory | None:
    if args.track_identity_memory == "none":
        return None
    config = TrackIdentityMemoryConfig(
        enabled=True,
        memory_decay=args.identity_memory_decay,
        min_memory_overlap=args.min_memory_overlap,
        min_bottom_memory_overlap=args.min_bottom_memory_overlap,
        switch_confirm_frames=args.switch_confirm_frames,
        lost_before_switch_frames=args.lost_before_switch_frames,
        identity_penalty_weight=args.identity_memory_weight,
        switch_penalty_weight=args.identity_switch_penalty,
        target_init_mode=args.track_init_mode,
        manual_init_x=args.track_init_x,
        target_lock_enabled=parse_bool(args.target_lock),
        allow_auto_switch=bool(args.allow_auto_switch),
        target_memory_decay=args.target_memory_decay,
        min_target_overlap=args.min_target_overlap,
        min_bottom_target_overlap=args.min_bottom_target_overlap,
        max_target_bottom_jump_norm=args.max_target_bottom_jump,
    )
    return TrackIdentityMemory(config)


def build_dynamic_corridor(args: argparse.Namespace) -> MotionAwareDynamicCorridorGate | None:
    if args.dynamic_corridor == "none":
        return None
    config = DynamicCorridorGateConfig(
        enabled=True,
        recent_window_frames=args.corridor_recent_window,
        reset_after_lost_frames=args.corridor_reset_after_lost,
        velocity_ema_alpha=args.corridor_velocity_ema_alpha,
        max_velocity_norm=args.corridor_max_velocity,
        bottom_width_norm=args.corridor_bottom_width,
        middle_width_norm=args.corridor_middle_width,
        top_width_norm=args.corridor_top_width,
        max_width_scale=args.corridor_max_width_scale,
        lost_width_growth=args.corridor_lost_width_growth,
        min_corridor_overlap=args.corridor_min_overlap,
        min_bottom_corridor_overlap=args.corridor_min_bottom_overlap,
        max_mean_violation_norm=args.corridor_max_mean_violation,
        max_bottom_violation_norm=args.corridor_max_bottom_violation,
        max_bottom_jump_norm=args.corridor_max_bottom_jump,
        switch_confirm_frames=args.corridor_switch_confirm_frames,
        pending_consistency_norm=args.corridor_pending_consistency,
        switch_penalty=args.corridor_switch_penalty,
        hard_reject_before_confirm=parse_bool(args.corridor_hard_reject),
        trusted_update_enabled=parse_bool(args.corridor_trusted_update),
        trusted_update_min_overlap=args.corridor_trusted_min_overlap,
        trusted_update_min_bottom_overlap=args.corridor_trusted_min_bottom_overlap,
        trusted_update_max_mean_violation_norm=args.corridor_trusted_max_mean_violation,
        trusted_update_max_bottom_violation_norm=args.corridor_trusted_max_bottom_violation,
        trusted_update_max_bottom_jump_norm=args.corridor_trusted_max_bottom_jump,
        drift_guard_enabled=parse_bool(args.corridor_drift_guard),
        drift_window=args.corridor_drift_window,
        max_cumulative_bottom_drift_norm=args.corridor_max_cumulative_bottom_drift,
        max_cumulative_mean_drift_norm=args.corridor_max_cumulative_mean_drift,
        min_drift_direction_consistency=args.corridor_min_drift_direction_consistency,
        drift_confirm_frames=args.corridor_drift_confirm_frames,
        freeze_anchor_on_suspected_drift=parse_bool(args.corridor_freeze_anchor_on_drift),
        reject_on_confirmed_drift=parse_bool(args.corridor_reject_confirmed_drift),
        max_trusted_anchor_age=args.corridor_max_trusted_anchor_age,
        stale_anchor_soft_mode=parse_bool(args.corridor_stale_anchor_soft_mode),
        drift_lockout_enabled=parse_bool(args.corridor_drift_lockout),
        drift_lockout_frames=args.corridor_drift_lockout_frames,
        safe_reacquire_confirm_frames=args.corridor_safe_reacquire_confirm_frames,
        safe_reacquire_max_bottom_offset_norm=args.corridor_safe_reacquire_max_bottom_offset,
        safe_reacquire_max_mean_offset_norm=args.corridor_safe_reacquire_max_mean_offset,
        safe_reacquire_min_corridor_overlap=args.corridor_safe_reacquire_min_overlap,
        safe_reacquire_min_bottom_overlap=args.corridor_safe_reacquire_min_bottom_overlap,
        reject_same_drift_direction_in_lockout=parse_bool(args.corridor_reject_same_drift_direction_in_lockout),
        lockout_direction_margin_norm=args.corridor_lockout_direction_margin,
        block_trusted_update_in_uncertain=parse_bool(args.corridor_block_trusted_update_in_uncertain),
        require_consecutive_safe_updates=parse_bool(args.corridor_require_consecutive_safe_updates),
        safe_update_confirm_frames=args.corridor_safe_update_confirm_frames,
        safety_gate_enabled=parse_bool(args.corridor_safety_gate),
        reject_if_trusted_update_disallowed=parse_bool(args.corridor_reject_if_trusted_update_disallowed),
        trusted_disallowed_reject_bottom_offset_norm=args.corridor_trusted_disallowed_reject_bottom_offset,
        trusted_disallowed_reject_mean_offset_norm=args.corridor_trusted_disallowed_reject_mean_offset,
        reject_confirmed_switch=parse_bool(args.corridor_reject_confirmed_switch),
        confirmed_switch_enters_lockout=parse_bool(args.corridor_confirmed_switch_enters_lockout),
        reject_large_absolute_offset=parse_bool(args.corridor_reject_large_absolute_offset),
        max_safe_bottom_offset_norm=args.corridor_max_safe_bottom_offset,
        max_safe_mean_offset_norm=args.corridor_max_safe_mean_offset,
        require_corridor_when_recently_unstable=parse_bool(args.corridor_require_corridor_when_recently_unstable),
        recent_unstable_window_frames=args.corridor_recent_unstable_window_frames,
        unstable_active_block_frames=args.corridor_unstable_active_block_frames,
    )
    return MotionAwareDynamicCorridorGate(config)


def score_dynamic_corridor(dynamic_corridor, selected: CandidateResult, frame_id: int, image_shape) -> DynamicCorridorGateScore:
    if dynamic_corridor is None or selected.track_candidate is None:
        return DynamicCorridorGateScore(available=False)
    return dynamic_corridor.score_candidate(selected.track_candidate.centerline, frame_id, image_shape)


def dynamic_corridor_rejects(score: DynamicCorridorGateScore, args: argparse.Namespace) -> bool:
    if args.dynamic_corridor == "none" or not score.available:
        return bool(score.safety_gate_reject)
    if score.safety_gate_reject:
        return True
    if score.lockout_reject:
        return True
    if score.drift_confirmed and parse_bool(args.corridor_reject_confirmed_drift):
        return True
    if score.switch_confirmed:
        return False
    return bool(score.reject_reasons and parse_bool(args.corridor_hard_reject))


def update_dynamic_corridor_after_frame(
    dynamic_corridor,
    filtered_centerline: np.ndarray,
    image_shape,
    frame_id: int,
    row: dict[str, object],
    score: DynamicCorridorGateScore,
) -> None:
    if dynamic_corridor is None:
        return
    measured_active = (
        str(row.get("final_path_drawn", "")).lower() == "true"
        and str(row.get("path_accepted", "")).lower() == "true"
        and str(row.get("path_source", "")) == "measured"
    )
    if measured_active:
        dynamic_corridor.update_accepted(filtered_centerline, frame_id, image_shape, score=score)
    else:
        dynamic_corridor.update_rejected(frame_id)


def predict_rail_prior(rail_predictor, image_shape) -> RailPredictionResult:
    if rail_predictor is None:
        return RailPredictionResult(False, reason="disabled")
    return rail_predictor.predict(image_shape)


def update_rail_prior_after_frame(rail_predictor, filtered_centerline: np.ndarray, image_shape, frame_id: int, row: dict[str, object]) -> None:
    if rail_predictor is None:
        return
    if str(row.get("final_path_drawn", "")).lower() == "true" and str(row.get("path_accepted", "")).lower() == "true":
        rail_predictor.update(
            filtered_centerline,
            image_shape,
            frame_id=frame_id,
            quality_score=to_float(row.get("quality_score", 1.0)),
        )
    else:
        rail_predictor.notify_rejected()


def update_identity_memory_after_frame(identity_memory, filtered_centerline: np.ndarray, image_shape, frame_id: int, row: dict[str, object]) -> None:
    if identity_memory is None:
        return
    if str(row.get("final_path_drawn", "")).lower() == "true" and str(row.get("path_accepted", "")).lower() == "true":
        identity_memory.update_accepted(filtered_centerline, image_shape, frame_id=frame_id)
    else:
        identity_memory.update_rejected()


def reset_predictive_hold_state(context: dict) -> None:
    context["last_measured_centerline"] = None
    context["last_filtered_centerline"] = None
    context["last_path_quality"] = 0.0
    context["last_accepted_frame_id"] = None
    context["last_path_velocity"] = None
    context["last_target_locked"] = False
    context["predictive_hold_count"] = 0


def update_last_accepted_path_state(
    context: dict,
    measured_centerline: np.ndarray,
    filtered_centerline: np.ndarray,
    frame_id: int,
    selected: CandidateResult,
    identity_memory,
) -> None:
    current = _as_centerline(filtered_centerline)
    previous = _as_centerline(context.get("last_filtered_centerline"))
    if current.shape[0] >= 2 and previous.shape == current.shape:
        context["last_path_velocity"] = (current - previous).astype(np.float32)
    elif current.shape[0] >= 2:
        context["last_path_velocity"] = np.zeros_like(current, dtype=np.float32)
    context["last_measured_centerline"] = _as_centerline(measured_centerline)
    context["last_filtered_centerline"] = current
    context["last_path_quality"] = float(selected.quality.get("total_quality_score", 0.0))
    context["last_accepted_frame_id"] = int(frame_id)
    identity_state = identity_memory.get_state() if identity_memory is not None else None
    context["last_target_locked"] = bool(identity_state is not None and (identity_state.locked or identity_state.state in {"locked", "uncertain"}))
    context["predictive_hold_count"] = 0


def default_predictive_hold_info(args: argparse.Namespace) -> dict[str, object]:
    return {
        "centerline": np.empty((0, 2), dtype=np.float32),
        "path_source": "none",
        "predictive_hold_enabled": args.predictive_hold == "short",
        "predictive_hold_active": False,
        "predictive_hold_count": 0,
        "predictive_hold_confidence": 0.0,
        "propagated_path_drawn": False,
        "propagated_from_frame_id": "",
        "propagated_using": "",
        "measurement_available": False,
        "measurement_rejected_but_hold_used": False,
        "predictive_hold_stop_reason": "",
    }


def maybe_apply_predictive_hold(
    context: dict,
    args: argparse.Namespace,
    frame_id: int,
    image_shape,
    rail_prediction: RailPredictionResult,
    selected: CandidateResult,
) -> dict[str, object]:
    info = default_predictive_hold_info(args)
    info["measurement_available"] = bool(selected.detection.num_masks > 0 or selected.track_candidates)
    if args.predictive_hold == "none":
        info["predictive_hold_stop_reason"] = "disabled"
        context["predictive_hold_count"] = 0
        return info

    last_centerline = _as_centerline(context.get("last_filtered_centerline"))
    last_frame = context.get("last_accepted_frame_id")
    if last_centerline.shape[0] < 2 or last_frame is None:
        info["predictive_hold_stop_reason"] = "no_last_accepted_path"
        return info
    age = int(frame_id) - int(last_frame)
    if age <= 0 or age > int(args.max_predictive_hold_frames):
        info["predictive_hold_stop_reason"] = "last_path_too_old"
        context["predictive_hold_count"] = min(int(context.get("predictive_hold_count", 0)) + 1, int(args.max_predictive_hold_frames))
        return info
    identity_memory = context.get("identity_memory")
    identity_state = identity_memory.get_state() if identity_memory is not None else None
    target_recently_locked = bool(
        context.get("last_target_locked", False)
        or (identity_state is not None and (identity_state.locked or identity_state.state in {"locked", "uncertain", "lost"}))
    )
    if not target_recently_locked:
        info["predictive_hold_stop_reason"] = "target_not_locked"
        return info
    hold_count = int(context.get("predictive_hold_count", 0))
    if hold_count >= int(args.max_predictive_hold_frames):
        info["predictive_hold_stop_reason"] = "predictive_hold_timeout"
        return info

    next_count = hold_count + 1
    confidence = float(context.get("last_path_quality", 0.0)) * float(args.predictive_hold_decay) ** next_count
    if confidence < float(args.min_predictive_hold_confidence):
        info["predictive_hold_confidence"] = confidence
        info["predictive_hold_stop_reason"] = "hold_confidence_too_low"
        return info

    propagated, method = build_propagated_centerline(context, args, rail_prediction, image_shape, next_count)
    if propagated.shape[0] < 2:
        info["predictive_hold_confidence"] = confidence
        info["predictive_hold_stop_reason"] = "no_propagation_source"
        return info
    if not centerline_inside_image(propagated, image_shape):
        info["predictive_hold_confidence"] = confidence
        info["predictive_hold_stop_reason"] = "propagated_path_out_of_bounds"
        return info

    context["predictive_hold_count"] = next_count
    info.update(
        {
            "centerline": propagated,
            "path_source": "propagated",
            "predictive_hold_active": True,
            "predictive_hold_count": next_count,
            "predictive_hold_confidence": confidence,
            "propagated_path_drawn": True,
            "propagated_from_frame_id": int(last_frame),
            "propagated_using": method,
            "measurement_rejected_but_hold_used": bool(info["measurement_available"]),
        }
    )
    return info


def build_propagated_centerline(context: dict, args: argparse.Namespace, rail_prediction: RailPredictionResult, image_shape, hold_count: int) -> tuple[np.ndarray, str]:
    if args.predictive_hold_use_rail_prior and rail_prediction.available:
        prior = _as_centerline(rail_prediction.predicted_centerline)
        if prior.shape[0] >= 2:
            return prior, "rail_prior"
    last_centerline = _as_centerline(context.get("last_filtered_centerline"))
    velocity = _as_centerline(context.get("last_path_velocity"))
    if last_centerline.shape[0] >= 2 and velocity.shape == last_centerline.shape:
        decay = float(args.predictive_hold_decay) ** max(1, int(hold_count))
        return (last_centerline + decay * velocity).astype(np.float32), "velocity"
    if last_centerline.shape[0] >= 2:
        return last_centerline.copy(), "last_centerline"
    return np.empty((0, 2), dtype=np.float32), ""


def centerline_inside_image(centerline: np.ndarray, image_shape, margin_ratio: float = 0.10) -> bool:
    points = _as_centerline(centerline)
    if points.shape[0] < 2:
        return False
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    margin_x = image_w * float(margin_ratio)
    margin_y = image_h * float(margin_ratio)
    outside_x = np.mean((points[:, 0] < -margin_x) | (points[:, 0] > image_w - 1 + margin_x))
    outside_y = np.mean((points[:, 1] < -margin_y) | (points[:, 1] > image_h - 1 + margin_y))
    return bool(outside_x <= 0.15 and outside_y <= 0.15)


def build_fallback_plan(args: argparse.Namespace, raw_label: str, raw_candidate: CandidateResult, other_model_name: str) -> list[tuple[str, str]]:
    if not parse_bool(args.fallback) or args.fallback_policy == "none":
        return []
    max_attempts = max(0, int(args.max_fallback_attempts))
    if max_attempts == 0:
        return []
    valid_count = sum(1 for candidate in raw_candidate.track_candidates if not candidate.reject_reasons)
    near_count = candidate_near_valid_count(raw_candidate.track_candidates)
    has_detection = raw_candidate.detection.num_masks > 0
    is_low_light = str(raw_label) in {"low_light", "extreme_low_light"}

    if args.fallback_policy == "conservative":
        if not is_low_light and (valid_count > 0 or near_count > 0):
            return []
        if is_low_light:
            plan = [("clahe", raw_candidate.model_name), ("gamma", raw_candidate.model_name), ("emergency", other_model_name)]
        elif not has_detection:
            plan = [("clahe", raw_candidate.model_name)]
        else:
            plan = [("clahe", raw_candidate.model_name), ("emergency", other_model_name)]
        return plan[:max_attempts]

    plan = [("clahe", raw_candidate.model_name), ("gamma", raw_candidate.model_name), ("emergency", other_model_name)]
    return plan[:max_attempts]


def apply_temporal_filter(
    raw_centerline: np.ndarray,
    selected: CandidateResult,
    image_shape,
    previous_centerline: np.ndarray | None,
    context: dict,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray | None, PathFilterResult, str]:
    raw = np.asarray(raw_centerline, dtype=np.float32)
    if args.temporal_filter == "none":
        filtered = raw if raw.ndim == 2 and raw.shape[0] >= 2 else np.empty((0, 2), dtype=np.float32)
        result = empty_path_filter_result("none", filtered, filtered, accepted=filtered.shape[0] >= 2)
        if filtered.shape[0] >= 2:
            context["previous_smoothed_centerline"] = filtered
        return filtered, None, result, determine_status(selected, raw, previous_centerline)

    if args.temporal_filter == "ema":
        filtered = smooth_centerline(raw, previous_centerline, reset=args.reset_each_image)
        if filtered.shape[0] >= 2:
            context["previous_smoothed_centerline"] = filtered
        status = determine_status(selected, raw, previous_centerline)
        if status == "hold_previous" and previous_centerline is not None:
            filtered = previous_centerline
        result = empty_path_filter_result("ema", raw, filtered, accepted=filtered.shape[0] >= 2)
        return filtered, None, result, status

    path_filter: TemporalPathFilter = context["path_filter"]
    result = path_filter.update(raw, float(selected.quality["total_quality_score"]), image_shape)
    filtered = _as_centerline(result.filtered_centerline)
    predicted = _as_centerline(result.predicted_centerline)
    if filtered.shape[0] >= 2:
        context["previous_smoothed_centerline"] = filtered
    elif previous_centerline is not None and result.status == "hold_previous":
        filtered = previous_centerline
    return filtered, predicted, result, result.status


def maybe_confirm_relocalization(
    selected: CandidateResult,
    raw_centerline: np.ndarray,
    filtered_centerline: np.ndarray,
    temporal_result: PathFilterResult,
    status: str,
    prior_path_status: str,
    context: dict,
) -> tuple[np.ndarray, PathFilterResult, str]:
    if prior_path_status not in {"lost", "no_track"} or selected.track_candidate is None or temporal_result.accepted:
        if temporal_result.accepted:
            context["relocalize_key"] = None
            context["relocalize_count"] = 0
        return filtered_centerline, temporal_result, status

    key = (selected.model_name, int(selected.track_candidate.component_id))
    if context.get("relocalize_key") == key:
        context["relocalize_count"] = int(context.get("relocalize_count", 0)) + 1
    else:
        context["relocalize_key"] = key
        context["relocalize_count"] = 1

    if int(context["relocalize_count"]) < CandidateSelectorConfig().relocalize_confirm_frames:
        return filtered_centerline, temporal_result, "relocalizing"

    path_filter: TemporalPathFilter = context["path_filter"]
    path_filter.force_reinitialize(raw_centerline)
    filtered = _as_centerline(path_filter.previous_filtered)
    if filtered.shape[0] >= 2:
        context["previous_smoothed_centerline"] = filtered
    context["relocalize_key"] = None
    context["relocalize_count"] = 0
    result = empty_path_filter_result("initialized", raw_centerline, filtered, accepted=True)
    return filtered, result, "tracked" if selected.quality["is_reliable"] else "weak"


def empty_path_filter_result(status: str, raw, filtered, accepted: bool) -> PathFilterResult:
    return PathFilterResult(
        status=status,
        accepted=bool(accepted),
        predicted_centerline=None,
        raw_centerline=raw,
        filtered_centerline=filtered,
        innovation_norm=0.0,
        bottom_jump_norm=0.0,
        zigzag_score=0.0,
        curvature_score=0.0,
        temporal_energy=0.0,
        update_gain=1.0 if accepted else 0.0,
        reject_reasons=[],
    )


def predict_best_mask(model, image: np.ndarray, image_shape, args: argparse.Namespace) -> tuple[np.ndarray | None, float | None, DetectionMeta]:
    try:
        results = model.predict(
            source=image,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )
    except Exception as exc:
        print(f"[warning] prediction failed: {exc}")
        return None, None, DetectionMeta()
    if not results:
        return None, None, DetectionMeta()
    result = results[0]
    if result.masks is None or result.masks.data is None or result.boxes is None:
        return None, None, DetectionMeta()

    masks = result.masks.data.detach().cpu().numpy()
    confidences = result.boxes.conf.detach().cpu().numpy() if result.boxes.conf is not None else np.empty((0,))
    num_masks = int(masks.shape[0]) if masks.ndim >= 3 else 0
    if masks.size == 0:
        return None, None, DetectionMeta(num_masks=0)
    best_index = int(np.argmax(confidences)) if confidences.size else 0
    mask = (masks[best_index] > 0.5).astype(np.uint8)
    image_h, image_w = int(image_shape[0]), int(image_shape[1])
    if mask.shape[:2] != (image_h, image_w):
        mask = cv2.resize(mask, (image_w, image_h), interpolation=cv2.INTER_NEAREST)
    confidence = float(confidences[best_index]) if best_index < confidences.size else None
    return (mask > 0).astype(np.uint8), confidence, DetectionMeta(num_masks=num_masks, best_conf=confidence)


def smooth_centerline(
    centerline: np.ndarray,
    previous_centerline: np.ndarray | None,
    reset: bool,
    alpha: float = 0.65,
) -> np.ndarray:
    current = np.asarray(centerline, dtype=np.float32)
    if current.ndim != 2 or current.shape[0] < 2:
        return np.empty((0, 2), dtype=np.float32)
    if reset or previous_centerline is None:
        return current
    previous = np.asarray(previous_centerline, dtype=np.float32)
    if previous.ndim != 2 or previous.shape[0] < 2:
        return current
    aligned_previous = align_centerline_to_y(previous, current[:, 1])
    if aligned_previous.shape != current.shape:
        return current
    return (alpha * aligned_previous + (1.0 - alpha) * current).astype(np.float32)


def align_centerline_to_y(points: np.ndarray, target_y: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    points = points[np.argsort(points[:, 1])]
    unique_y = np.unique(points[:, 1])
    if unique_y.size < 2:
        return np.empty((0, 2), dtype=np.float32)
    xs = np.asarray([np.median(points[points[:, 1] == y, 0]) for y in unique_y], dtype=np.float32)
    aligned_x = np.interp(target_y, unique_y, xs).astype(np.float32)
    return np.column_stack([aligned_x, target_y]).astype(np.float32)


def determine_status(
    selected: CandidateResult,
    raw_centerline: np.ndarray,
    previous_centerline: np.ndarray | None,
) -> str:
    if selected.track_candidate is None:
        if previous_centerline is not None and np.asarray(previous_centerline).shape[0] >= 2:
            return "hold_previous"
        return "no_track"
    if selected.quality["is_reliable"]:
        return "tracked"
    if raw_centerline.shape[0] >= 2:
        return "weak"
    if previous_centerline is not None and np.asarray(previous_centerline).shape[0] >= 2:
        return "hold_previous"
    return "lost"


def make_row(
    frame_id: int,
    source_path: str,
    stats,
    router_mode: str,
    selected: CandidateResult,
    status: str,
    fallback_used: bool,
    runtime_ms: float,
    fps: float,
    temporal_result: PathFilterResult,
    temporal_filter: str,
    raw_candidate: CandidateResult,
    rail_prediction: RailPredictionResult,
    args: argparse.Namespace,
    identity_memory,
    hold_info: dict[str, object],
    dynamic_score: DynamicCorridorGateScore,
    dynamic_rejected: bool,
) -> dict[str, object]:
    mask_quality = selected.quality["mask_quality"]
    centerline_quality = selected.quality["centerline_quality"]
    track_candidate = selected.track_candidate
    valid_candidates = [candidate for candidate in selected.track_candidates if not candidate.reject_reasons]
    near_valid_count = candidate_near_valid_count(selected.track_candidates)
    best_rejected = best_rejected_candidate(selected.track_candidates)
    active_path_valid, no_track_reason = compute_active_path_policy(
        selected,
        temporal_result,
        valid_candidate_count=len(valid_candidates),
    )
    if dynamic_rejected:
        active_path_valid = False
        dynamic_reasons = list(dynamic_score.safety_gate_reject_reasons) + list(dynamic_score.reject_reasons)
        no_track_reason = ";".join(dict.fromkeys(dynamic_reasons)) or "dynamic_corridor_rejected"
    final_path_drawn = bool(active_path_valid or hold_info.get("predictive_hold_active", False))
    display_status = (
        "PROPAGATED TRACK / MEASUREMENT LOST"
        if hold_info.get("predictive_hold_active", False)
        else "DYNAMIC CORRIDOR / ACTIVE BLOCK"
        if dynamic_rejected and dynamic_score.active_blocked
        else "DYNAMIC CORRIDOR / GUARD UNAVAILABLE"
        if dynamic_rejected and dynamic_score.safety_gate_reject and not dynamic_score.available and dynamic_score.recently_unstable
        else "DYNAMIC CORRIDOR / SAFETY GATE"
        if dynamic_rejected and dynamic_score.safety_gate_reject
        else "DYNAMIC CORRIDOR / DRIFT LOCKOUT"
        if dynamic_rejected and dynamic_score.lockout_reject and not dynamic_score.safe_reacquire_candidate
        else "DYNAMIC CORRIDOR / SAFE REACQUIRE WAIT"
        if dynamic_rejected and dynamic_score.lockout_reject and dynamic_score.safe_reacquire_candidate
        else "DYNAMIC CORRIDOR / DRIFT UNCERTAIN"
        if dynamic_rejected and dynamic_score.drift_confirmed
        else "DYNAMIC CORRIDOR / SWITCH UNCERTAIN"
        if dynamic_rejected
        else display_status_for(status, temporal_result.status, active_path_valid)
    )
    rail_candidate = track_candidate if track_candidate is not None else best_rejected
    identity_candidate = track_candidate if track_candidate is not None else best_rejected
    identity_state = identity_memory.get_state() if identity_memory is not None else None
    target_candidate = identity_candidate
    target_lock_enabled = bool(identity_memory is not None and identity_memory.config.target_lock_enabled)
    auto_switch_allowed = bool(identity_memory is not None and identity_memory.config.allow_auto_switch)
    target_reject_reasons = target_candidate.target_reject_reasons if target_candidate is not None else []
    auto_switch_used = bool(auto_switch_allowed and track_candidate is not None and target_reject_reasons)
    return {
        "frame_id": frame_id,
        "source_path": source_path,
        "router_raw_label": stats.raw_label,
        "router_mode": router_mode,
        "selected_model": selected.model_name,
        "selected_variant": selected.variant,
        "mean_y": f"{stats.mean_y:.6f}",
        "std_y": f"{stats.std_y:.6f}",
        "dark_ratio": f"{stats.dark_ratio:.6f}",
        "contrast_score": f"{stats.contrast_score:.6f}",
        "lowlight_score": f"{stats.lowlight_score:.6f}",
        "rail_prior_mode": args.rail_prior,
        "rail_prior_available": bool(rail_prediction.available),
        "rail_prediction_confidence": f"{rail_prediction.prediction_confidence:.6f}",
        "rail_prediction_distance_norm": f"{rail_candidate.prediction_distance_norm:.6f}" if rail_candidate is not None else "",
        "rail_bottom_prediction_distance_norm": f"{rail_candidate.bottom_prediction_distance_norm:.6f}" if rail_candidate is not None else "",
        "rail_angle_diff": f"{rail_candidate.angle_diff:.6f}" if rail_candidate is not None else "",
        "rail_curvature_diff_norm": f"{rail_candidate.curvature_diff_norm:.6f}" if rail_candidate is not None else "",
        "rail_prediction_energy": f"{rail_candidate.prediction_energy:.6f}" if rail_candidate is not None else "",
        "rail_prior_reject_reasons": ";".join(rail_candidate.rail_prior_reject_reasons) if rail_candidate is not None else "",
        "rail_prior_used": bool(rail_prediction.available),
        "rail_prior_debug_drawn": bool(args.debug_draw_rail_prior and rail_prediction.available),
        "dynamic_corridor_mode": args.dynamic_corridor,
        "dynamic_corridor_available": bool(dynamic_score.available),
        "dynamic_trusted_anchor_available": bool(dynamic_score.trusted_anchor_available),
        "dynamic_trusted_anchor_age": int(dynamic_score.trusted_anchor_age),
        "dynamic_anchor_frozen": bool(dynamic_score.anchor_frozen),
        "dynamic_trusted_update_allowed": bool(dynamic_score.trusted_update_allowed),
        "dynamic_corridor_overlap": f"{dynamic_score.corridor_overlap:.6f}" if dynamic_score.available else "",
        "dynamic_bottom_corridor_overlap": f"{dynamic_score.bottom_corridor_overlap:.6f}" if dynamic_score.available else "",
        "dynamic_mean_violation_norm": f"{dynamic_score.mean_violation_norm:.6f}" if dynamic_score.available else "",
        "dynamic_bottom_violation_norm": f"{dynamic_score.bottom_violation_norm:.6f}" if dynamic_score.available else "",
        "dynamic_bottom_jump_norm": f"{dynamic_score.bottom_jump_norm:.6f}" if dynamic_score.available else "",
        "dynamic_bottom_offset_norm": f"{dynamic_score.bottom_offset_norm:.6f}" if dynamic_score.available else "",
        "dynamic_mean_offset_norm": f"{dynamic_score.mean_offset_norm:.6f}" if dynamic_score.available else "",
        "dynamic_cumulative_bottom_drift_norm": f"{dynamic_score.cumulative_bottom_drift_norm:.6f}" if dynamic_score.available else "",
        "dynamic_cumulative_mean_drift_norm": f"{dynamic_score.cumulative_mean_drift_norm:.6f}" if dynamic_score.available else "",
        "dynamic_drift_direction_consistency": f"{dynamic_score.drift_direction_consistency:.6f}" if dynamic_score.available else "",
        "dynamic_drift_suspected": bool(dynamic_score.drift_suspected),
        "dynamic_drift_confirmed": bool(dynamic_score.drift_confirmed),
        "dynamic_drift_lockout_active": bool(dynamic_score.drift_lockout_active),
        "dynamic_drift_lockout_direction": int(dynamic_score.drift_lockout_direction),
        "dynamic_safe_reacquire_candidate": bool(dynamic_score.safe_reacquire_candidate),
        "dynamic_safe_reacquire_count": int(dynamic_score.safe_reacquire_count),
        "dynamic_lockout_reject": bool(dynamic_score.lockout_reject),
        "dynamic_lockout_reject_reasons": ";".join(dynamic_score.lockout_reject_reasons),
        "dynamic_consecutive_safe_update_count": int(dynamic_score.consecutive_safe_update_count),
        "dynamic_safety_gate_reject": bool(dynamic_score.safety_gate_reject),
        "dynamic_safety_gate_reject_reasons": ";".join(dynamic_score.safety_gate_reject_reasons),
        "dynamic_recently_unstable": bool(dynamic_score.recently_unstable),
        "dynamic_active_blocked": bool(dynamic_score.active_blocked),
        "dynamic_active_block_until_frame": "" if dynamic_score.active_block_until_frame is None else int(dynamic_score.active_block_until_frame),
        "dynamic_last_unstable_frame_id": "" if dynamic_score.last_unstable_frame_id is None else int(dynamic_score.last_unstable_frame_id),
        "dynamic_switch_suspected": bool(dynamic_score.switch_suspected),
        "dynamic_switch_confirmed": bool(dynamic_score.switch_confirmed),
        "dynamic_pending_switch_count": int(dynamic_score.pending_switch_count),
        "dynamic_corridor_penalty": f"{dynamic_score.penalty:.6f}",
        "dynamic_corridor_reject_reasons": ";".join(dynamic_score.reject_reasons),
        "identity_memory_mode": args.track_identity_memory,
        "identity_memory_available": bool(identity_state is not None and identity_state.locked),
        "identity_state": identity_state.state if identity_state is not None else "disabled",
        "memory_overlap": f"{identity_candidate.memory_overlap:.6f}" if identity_candidate is not None else "",
        "bottom_memory_overlap": f"{identity_candidate.bottom_memory_overlap:.6f}" if identity_candidate is not None else "",
        "bottom_identity_jump_norm": f"{identity_candidate.bottom_identity_jump_norm:.6f}" if identity_candidate is not None else "",
        "identity_penalty": f"{identity_candidate.identity_penalty:.6f}" if identity_candidate is not None else "",
        "switch_penalty": f"{identity_candidate.switch_penalty:.6f}" if identity_candidate is not None else "",
        "identity_reject_reasons": ";".join(identity_candidate.identity_reject_reasons) if identity_candidate is not None else "",
        "identity_switch_candidate_count": identity_state.switch_candidate_count if identity_state is not None else 0,
        "identity_lost_count": identity_state.lost_count if identity_state is not None else 0,
        "identity_memory_used": bool(identity_state is not None and identity_state.locked),
        "identity_debug_drawn": bool(args.debug_draw_identity_memory and identity_state is not None and identity_state.locked),
        "target_lock_enabled": target_lock_enabled,
        "allow_auto_switch": auto_switch_allowed,
        "target_memory_available": bool(identity_state is not None and identity_state.long_term_target_centerline is not None),
        "target_memory_overlap": f"{target_candidate.target_memory_overlap:.6f}" if target_candidate is not None else "",
        "target_bottom_memory_overlap": f"{target_candidate.target_bottom_memory_overlap:.6f}" if target_candidate is not None else "",
        "target_bottom_jump_norm": f"{target_candidate.target_bottom_jump_norm:.6f}" if target_candidate is not None else "",
        "target_penalty": f"{target_candidate.target_penalty:.6f}" if target_candidate is not None else "",
        "target_reject_reasons": ";".join(target_reject_reasons),
        "target_locked_frame_id": identity_state.target_locked_frame_id if identity_state is not None else "",
        "target_relocalization_allowed": bool(target_candidate.target_relocalization_allowed) if target_candidate is not None else True,
        "auto_switch_allowed": auto_switch_allowed,
        "auto_switch_used": auto_switch_used,
        "raw_detection_available": raw_candidate.detection.num_masks > 0,
        "raw_mask_available": raw_candidate.detection.num_masks > 0,
        "raw_num_masks": raw_candidate.detection.num_masks,
        "raw_num_components": len(raw_candidate.track_candidates),
        "raw_best_conf": fmt(raw_candidate.detection.best_conf),
        "selected_candidate_available": track_candidate is not None,
        "selected_mask_available": selected.mask is not None and bool(np.any(selected.mask)),
        "selected_centerline_available": bool(track_candidate is not None and np.asarray(track_candidate.centerline).shape[0] >= 2),
        "has_mask": mask_quality.has_mask,
        "conf": fmt(selected.confidence),
        "area_ratio": f"{mask_quality.area_ratio:.6f}",
        "vertical_extent_ratio": f"{mask_quality.vertical_extent_ratio:.6f}",
        "bottom_support_ratio": f"{mask_quality.bottom_support_ratio:.6f}",
        "num_components": len(selected.track_candidates),
        "num_valid_candidates": len(valid_candidates),
        "candidate_component_id": track_candidate.component_id if track_candidate is not None else "",
        "candidate_total_score": f"{track_candidate.total_score:.6f}" if track_candidate is not None else "",
        "candidate_geometry_score": f"{track_candidate.geometry_score:.6f}" if track_candidate is not None else "",
        "candidate_reject_reasons": candidate_reject_summary(selected),
        "candidate_near_valid_count": near_valid_count,
        "best_rejected_candidate_score": f"{best_rejected.total_score:.6f}" if best_rejected is not None else "",
        "best_rejected_candidate_reasons": ";".join(best_rejected.reject_reasons) if best_rejected is not None else "",
        "best_rejected_area_ratio": f"{best_rejected.area_ratio:.6f}" if best_rejected is not None else "",
        "best_rejected_bottom_support_ratio": f"{best_rejected.bottom_support_ratio:.6f}" if best_rejected is not None else "",
        "best_rejected_vertical_extent_ratio": f"{best_rejected.vertical_extent_ratio:.6f}" if best_rejected is not None else "",
        "best_rejected_zigzag_score": f"{best_rejected.zigzag_score:.6f}" if best_rejected is not None else "",
        "best_rejected_fit_residual": f"{best_rejected.fit_residual_score:.6f}" if best_rejected is not None else "",
        "has_centerline": centerline_quality.has_centerline,
        "num_centerline_points": centerline_quality.num_points,
        "zigzag_score": f"{centerline_quality.zigzag_score:.6f}",
        "quality_score": f"{selected.quality['total_quality_score']:.6f}",
        "is_reliable": selected.quality["is_reliable"],
        "status": status,
        "fallback_used": fallback_used,
        "runtime_ms": f"{runtime_ms:.6f}",
        "fps": f"{fps:.6f}",
        "temporal_filter": temporal_filter,
        "path_filter_status": temporal_result.status,
        "path_accepted": temporal_result.accepted,
        "innovation_norm": f"{temporal_result.innovation_norm:.6f}",
        "bottom_jump_norm": f"{temporal_result.bottom_jump_norm:.6f}",
        "temporal_zigzag_score": f"{temporal_result.zigzag_score:.6f}",
        "temporal_curvature_score": f"{temporal_result.curvature_score:.6f}",
        "temporal_energy": f"{temporal_result.temporal_energy:.6f}",
        "update_gain": f"{temporal_result.update_gain:.6f}",
        "reject_reasons": ";".join(temporal_result.reject_reasons),
        "final_path_drawn": final_path_drawn,
        "active_path_valid": active_path_valid,
        "num_active_paths_drawn": 1 if active_path_valid else 0,
        "display_status": display_status,
        "no_track_reason": no_track_reason,
        "path_source": hold_info.get("path_source", "none"),
        "predictive_hold_enabled": hold_info.get("predictive_hold_enabled", False),
        "predictive_hold_active": hold_info.get("predictive_hold_active", False),
        "predictive_hold_count": hold_info.get("predictive_hold_count", 0),
        "predictive_hold_confidence": f"{float(hold_info.get('predictive_hold_confidence', 0.0)):.6f}",
        "propagated_path_drawn": hold_info.get("propagated_path_drawn", False),
        "propagated_from_frame_id": hold_info.get("propagated_from_frame_id", ""),
        "propagated_using": hold_info.get("propagated_using", ""),
        "measurement_available": hold_info.get("measurement_available", False),
        "measurement_rejected_but_hold_used": hold_info.get("measurement_rejected_but_hold_used", False),
        "predictive_hold_stop_reason": hold_info.get("predictive_hold_stop_reason", ""),
    }


def compute_active_path_policy(
    selected: CandidateResult,
    temporal_result: PathFilterResult,
    valid_candidate_count: int,
) -> tuple[bool, str]:
    reasons: list[str] = []
    if temporal_result.status not in {"tracking", "initialized"}:
        reasons.append(f"path_filter_status={temporal_result.status}")
    if not bool(temporal_result.accepted):
        reasons.append("path_not_accepted")
    if not bool(selected.quality["is_reliable"]):
        reasons.append("prediction_not_reliable")
    if valid_candidate_count < 1:
        reasons.append("no_valid_candidate")
    if selected.track_candidate is None:
        reasons.append("no_selected_candidate")
    elif selected.track_candidate.reject_reasons:
        reasons.append("selected_candidate_rejected")
    return len(reasons) == 0, ";".join(dict.fromkeys(reasons))


def display_status_for(status: str, path_filter_status: str, active_path_valid: bool) -> str:
    if active_path_valid:
        return "ACTIVE TRACK"
    state = str(path_filter_status or status)
    if state == "hold_previous" or status == "hold_previous":
        return "HOLD PREVIOUS / UNCERTAIN"
    if state == "lost" or status in {"lost", "no_track"}:
        return "TRACK LOST" if status == "lost" else "NO VALID TRACK"
    if state in {"suspect", "searching", "relocalizing"} or status in {"suspect", "searching", "relocalizing"}:
        return "SEARCHING TRACK"
    return "NO VALID TRACK"


def candidate_reject_summary(selected: CandidateResult) -> str:
    if selected.track_candidate is not None:
        return ";".join(selected.track_candidate.reject_reasons)
    parts = []
    for candidate in selected.track_candidates:
        if candidate.reject_reasons:
            reasons = ",".join(candidate.reject_reasons)
            parts.append(f"{candidate.component_id}:{reasons}")
    return ";".join(parts)


def candidate_near_valid_count(candidates: list) -> int:
    return sum(1 for candidate in candidates if candidate.reject_reasons and is_near_valid_candidate(candidate))


def is_near_valid_candidate(candidate) -> bool:
    if candidate.total_score < 0.35:
        return False
    hard_reasons = set(candidate.reject_reasons)
    severe = {"tiny_mask", "huge_mask", "missing_centerline", "high_fit_residual"}
    return len(hard_reasons & severe) == 0


def best_rejected_candidate(candidates: list):
    rejected = [candidate for candidate in candidates if candidate.reject_reasons]
    if not rejected:
        return None
    return max(rejected, key=lambda candidate: candidate.total_score)


def current_path_filter_status(path_filter: TemporalPathFilter) -> str:
    if getattr(path_filter, "previous_filtered", None) is None:
        return "no_track"
    rejected = int(getattr(path_filter, "rejected_frames", 0))
    config = getattr(path_filter, "config", None)
    hold_to_lost = int(getattr(config, "hold_to_lost_frames", 10))
    suspect_to_hold = int(getattr(config, "suspect_to_hold_frames", 3))
    if rejected >= hold_to_lost:
        return "lost"
    if rejected >= suspect_to_hold:
        return "hold_previous"
    if rejected > 0:
        return "suspect"
    return "tracking"


def draw_preview(
    image: np.ndarray,
    mask: np.ndarray | None,
    raw_centerline: np.ndarray,
    filtered_centerline: np.ndarray,
    predicted_centerline: np.ndarray | None,
    rail_prior_centerline: np.ndarray | None,
    identity_memory_centerline: np.ndarray | None,
    target_memory_centerline: np.ndarray | None,
    dynamic_score: DynamicCorridorGateScore,
    track_candidates: list,
    row: dict[str, object],
    args: argparse.Namespace,
) -> np.ndarray:
    preview = image.copy()
    final_path_drawn = str(row.get("final_path_drawn", "")).lower() == "true"
    path_source = str(row.get("path_source", "none"))
    propagated_path_drawn = str(row.get("propagated_path_drawn", "")).lower() == "true"
    if mask is not None and np.any(mask) and ((final_path_drawn and path_source == "measured") or args.debug_draw_masks):
        overlay_color = (0, 255, 0) if final_path_drawn else (255, 80, 80)
        overlay_alpha = 0.35 if final_path_drawn else 0.25
        color = np.zeros_like(preview)
        color[:, :] = overlay_color
        binary = (np.asarray(mask) > 0)[:, :, None]
        preview = np.where(binary, cv2.addWeighted(preview, 1.0 - overlay_alpha, color, overlay_alpha, 0), preview)
        if args.debug_draw_masks and not final_path_drawn:
            draw_text(preview, "DEBUG MASK", (10, 154), color=(255, 80, 80))

    if args.debug_draw_candidates:
        draw_debug_candidates(preview, track_candidates)
    if args.debug_draw_raw:
        draw_dashed_polyline(preview, raw_centerline, (80, 180, 255), 1)
        draw_text(preview, "DEBUG RAW", (10, 176), color=(80, 180, 255))
    if args.debug_draw_predicted:
        draw_dashed_polyline(preview, predicted_centerline, (220, 80, 220), 1)
        draw_text(preview, "DEBUG PREDICTED", (10, 198), color=(220, 80, 220))
    if args.debug_draw_rail_prior:
        draw_dashed_polyline(preview, rail_prior_centerline, (255, 120, 0), 2)
        draw_text(preview, "rail prior", (10, 220), color=(255, 120, 0))
    if args.debug_draw_identity_memory:
        draw_dashed_polyline(preview, identity_memory_centerline, (180, 255, 80), 2)
        draw_text(preview, "identity memory", (10, 242), color=(180, 255, 80))
    if args.debug_draw_target_memory:
        draw_dashed_polyline(preview, target_memory_centerline, (255, 180, 80), 2)
        draw_text(preview, "target memory", (10, 264), color=(255, 180, 80))
    if args.debug_draw_dynamic_corridor and dynamic_score.available:
        draw_dynamic_corridor(preview, dynamic_score, raw_centerline)
        draw_text(preview, "dynamic corridor", (10, 286), color=(255, 120, 255))
        draw_text(preview, "trusted anchor", (10, 308), color=(255, 170, 120))
        draw_text(preview, "current candidate", (10, 330), color=(120, 220, 255))
        if dynamic_score.drift_lockout_active:
            draw_text(
                preview,
                f"lockout dir={dynamic_score.drift_lockout_direction} safe={dynamic_score.safe_reacquire_count}",
                (10, 352),
                color=(120, 120, 255),
            )

    if propagated_path_drawn:
        draw_dashed_polyline(preview, filtered_centerline, (0, 220, 255), 3)
        draw_banner(preview, "PROPAGATED TRACK / MEASUREMENT LOST")
        draw_text(
            preview,
            f"hold_count={row['predictive_hold_count']}/{args.max_predictive_hold_frames}",
            (10, 154),
            color=(0, 220, 255),
        )
    elif final_path_drawn:
        draw_polyline(preview, filtered_centerline, (0, 255, 255), 4)
    else:
        draw_banner(preview, str(row["display_status"]))

    lines = [
        f"frame={row['frame_id']} raw={row['router_raw_label']} mode={row['router_mode']}",
        f"model={row['selected_model']} variant={row['selected_variant']} status={row['status']}",
        f"mean_y={float(row['mean_y']):.1f} dark={float(row['dark_ratio']):.2f} low={float(row['lowlight_score']):.2f}",
        f"quality={float(row['quality_score']):.3f} filter={row['path_filter_status']} fps={float(row['fps']):.1f}",
    ]
    for index, text in enumerate(lines):
        draw_text(preview, text, (10, 24 + index * 22))
    return preview


def draw_debug_candidates(image: np.ndarray, candidates: list) -> None:
    for candidate in candidates:
        color = (60, 220, 60) if not candidate.reject_reasons else (80, 80, 255)
        draw_dashed_polyline(image, candidate.centerline, color, 1)
        points = np.asarray(candidate.centerline, dtype=np.float32)
        if points.ndim == 2 and points.shape[0] >= 1:
            origin = tuple(np.rint(points[min(points.shape[0] - 1, points.shape[0] // 2)]).astype(np.int32))
            cv2.putText(
                image,
                f"DBG C{candidate.component_id}",
                origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )


def draw_dynamic_corridor(image: np.ndarray, score: DynamicCorridorGateScore, current_candidate) -> None:
    predicted = np.asarray(score.predicted_centerline, dtype=np.float32)
    widths = np.asarray(score.corridor_widths, dtype=np.float32)
    if predicted.ndim != 2 or predicted.shape[0] < 2 or widths.shape[0] != predicted.shape[0]:
        return
    left = predicted.copy()
    right = predicted.copy()
    left[:, 0] -= widths
    right[:, 0] += widths
    image_w = image.shape[1]
    left[:, 0] = np.clip(left[:, 0], 0, image_w - 1)
    right[:, 0] = np.clip(right[:, 0], 0, image_w - 1)
    draw_dashed_polyline(image, predicted, (255, 120, 255), 1)
    draw_dashed_polyline(image, left, (180, 80, 255), 1)
    draw_dashed_polyline(image, right, (180, 80, 255), 1)
    draw_dashed_polyline(image, score.trusted_anchor_centerline, (255, 170, 120), 1)
    draw_dashed_polyline(image, current_candidate, (120, 220, 255), 1)


def draw_banner(image: np.ndarray, text: str) -> None:
    cv2.rectangle(image, (8, 96), (360, 132), (0, 0, 0), -1)
    cv2.putText(image, text, (16, 121), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 190, 255), 2, cv2.LINE_AA)


def draw_polyline(image: np.ndarray, points: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return
    pts = np.rint(pts).astype(np.int32)
    for p1, p2 in zip(pts[:-1], pts[1:]):
        cv2.line(image, tuple(p1), tuple(p2), color, thickness, cv2.LINE_AA)


def draw_dashed_polyline(image: np.ndarray, points, color: tuple[int, int, int], thickness: int) -> None:
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return
    pts = np.rint(pts).astype(np.int32)
    for index, (p1, p2) in enumerate(zip(pts[:-1], pts[1:])):
        if index % 2 == 0:
            cv2.line(image, tuple(p1), tuple(p2), color, thickness, cv2.LINE_AA)


def draw_text(image: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int] = (0, 190, 255)) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def write_outputs(rows: list[dict[str, object]], log_csv: Path) -> None:
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    with log_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary_path = log_csv.with_name(f"{log_csv.stem}_summary.json")
    summary_path.write_text(json.dumps(make_summary(rows), indent=2), encoding="utf-8")
    print(f"summary: {display_path(summary_path)}")


def make_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    modes = [str(row["router_mode"]) for row in rows]
    selected_models = [str(row["selected_model"]) for row in rows]
    selected_variants = [str(row["selected_variant"]) for row in rows]
    fallbacks = [str(row["fallback_used"]).lower() == "true" for row in rows]
    statuses = [str(row["status"]) for row in rows]
    fps_values = [to_float(row["fps"]) for row in rows]
    quality_values = [to_float(row["quality_score"]) for row in rows]
    lowlight_values = [to_float(row["lowlight_score"]) for row in rows]
    accepted_values = [str(row.get("path_accepted", "")).lower() == "true" for row in rows]
    innovation_values = [to_float(row.get("innovation_norm", "")) for row in rows]
    bottom_jump_values = [to_float(row.get("bottom_jump_norm", "")) for row in rows]
    temporal_energy_values = [to_float(row.get("temporal_energy", "")) for row in rows]
    active_path_values = [str(row.get("final_path_drawn", "")).lower() == "true" for row in rows]
    multiple_active_path_values = [int(to_float(row.get("num_active_paths_drawn", 0))) > 1 for row in rows]
    rail_prior_available_values = [str(row.get("rail_prior_available", "")).lower() == "true" for row in rows]
    rail_prediction_confidence_values = [to_float(row.get("rail_prediction_confidence", "")) for row in rows]
    rail_prediction_distance_values = [to_float(row.get("rail_prediction_distance_norm", "")) for row in rows]
    rail_bottom_prediction_distance_values = [to_float(row.get("rail_bottom_prediction_distance_norm", "")) for row in rows]
    rail_prior_reject_values = [bool(str(row.get("rail_prior_reject_reasons", "")).strip()) for row in rows]
    dynamic_available_values = [str(row.get("dynamic_corridor_available", "")).lower() == "true" for row in rows]
    dynamic_trusted_available_values = [str(row.get("dynamic_trusted_anchor_available", "")).lower() == "true" for row in rows]
    dynamic_anchor_frozen_values = [str(row.get("dynamic_anchor_frozen", "")).lower() == "true" for row in rows]
    dynamic_trusted_update_values = [str(row.get("dynamic_trusted_update_allowed", "")).lower() == "true" for row in rows]
    dynamic_switch_suspected_values = [str(row.get("dynamic_switch_suspected", "")).lower() == "true" for row in rows]
    dynamic_switch_confirmed_values = [str(row.get("dynamic_switch_confirmed", "")).lower() == "true" for row in rows]
    dynamic_drift_suspected_values = [str(row.get("dynamic_drift_suspected", "")).lower() == "true" for row in rows]
    dynamic_drift_confirmed_values = [str(row.get("dynamic_drift_confirmed", "")).lower() == "true" for row in rows]
    dynamic_lockout_values = [str(row.get("dynamic_drift_lockout_active", "")).lower() == "true" for row in rows]
    dynamic_safe_reacquire_values = [str(row.get("dynamic_safe_reacquire_candidate", "")).lower() == "true" for row in rows]
    dynamic_lockout_reject_values = [str(row.get("dynamic_lockout_reject", "")).lower() == "true" for row in rows]
    dynamic_safety_gate_reject_values = [str(row.get("dynamic_safety_gate_reject", "")).lower() == "true" for row in rows]
    dynamic_recently_unstable_values = [str(row.get("dynamic_recently_unstable", "")).lower() == "true" for row in rows]
    dynamic_active_blocked_values = [str(row.get("dynamic_active_blocked", "")).lower() == "true" for row in rows]
    dynamic_reject_values = [bool(str(row.get("dynamic_corridor_reject_reasons", "")).strip()) for row in rows]
    dynamic_overlap_values = [to_float(row.get("dynamic_corridor_overlap", "")) for row in rows]
    dynamic_bottom_overlap_values = [to_float(row.get("dynamic_bottom_corridor_overlap", "")) for row in rows]
    dynamic_bottom_jump_values = [to_float(row.get("dynamic_bottom_jump_norm", "")) for row in rows]
    dynamic_cumulative_bottom_drift_values = [to_float(row.get("dynamic_cumulative_bottom_drift_norm", "")) for row in rows]
    dynamic_cumulative_mean_drift_values = [to_float(row.get("dynamic_cumulative_mean_drift_norm", "")) for row in rows]
    dynamic_drift_consistency_values = [to_float(row.get("dynamic_drift_direction_consistency", "")) for row in rows]
    identity_available_values = [str(row.get("identity_memory_available", "")).lower() == "true" for row in rows]
    memory_overlap_values = [to_float(row.get("memory_overlap", "")) for row in rows]
    bottom_memory_overlap_values = [to_float(row.get("bottom_memory_overlap", "")) for row in rows]
    identity_reject_values = [bool(str(row.get("identity_reject_reasons", "")).strip()) for row in rows]
    identity_lost_values = [to_float(row.get("identity_lost_count", "")) for row in rows]
    identity_switch_values = [to_float(row.get("identity_switch_candidate_count", "")) for row in rows]
    target_available_values = [str(row.get("target_memory_available", "")).lower() == "true" for row in rows]
    target_overlap_values = [to_float(row.get("target_memory_overlap", "")) for row in rows]
    target_bottom_overlap_values = [to_float(row.get("target_bottom_memory_overlap", "")) for row in rows]
    target_reject_values = [bool(str(row.get("target_reject_reasons", "")).strip()) for row in rows]
    auto_switch_values = [str(row.get("auto_switch_used", "")).lower() == "true" for row in rows]
    target_relocalization_values = [
        str(row.get("target_relocalization_allowed", "")).lower() == "true"
        for row in rows
        if str(row.get("target_memory_available", "")).lower() == "true"
    ]
    path_sources = [str(row.get("path_source", "none")) for row in rows]
    predictive_hold_counts = [to_float(row.get("predictive_hold_count", "")) for row in rows]
    propagated_values = [str(row.get("propagated_path_drawn", "")).lower() == "true" for row in rows]
    measured_values = [source == "measured" for source in path_sources]
    no_path_values = [source == "none" for source in path_sources]
    predictive_recoveries = [
        prev == "propagated" and cur == "measured"
        for prev, cur in zip(path_sources[:-1], path_sources[1:])
    ]
    predictive_timeout_values = [str(row.get("predictive_hold_stop_reason", "")) == "predictive_hold_timeout" for row in rows]
    mode_switch_count = sum(1 for prev, cur in zip(modes[:-1], modes[1:]) if prev != cur)
    return {
        "num_frames": len(rows),
        "router_mode_counts": dict(Counter(modes)),
        "selected_model_counts": dict(Counter(selected_models)),
        "selected_variant_counts": dict(Counter(selected_variants)),
        "fallback_rate": mean(fallbacks),
        "accepted_rate": mean(accepted_values),
        "rejected_rate": mean([not value for value in accepted_values]),
        "suspect_rate": mean([status == "suspect" for status in statuses]),
        "lost_rate": mean([status == "lost" for status in statuses]),
        "hold_previous_rate": mean([status == "hold_previous" for status in statuses]),
        "frames_with_active_path": int(sum(active_path_values)),
        "frames_without_active_path": int(len(active_path_values) - sum(active_path_values)),
        "frames_with_multiple_active_paths": int(sum(multiple_active_path_values)),
        "no_valid_track_rate": mean([not value for value in active_path_values]),
        "mean_fps": mean(fps_values),
        "mean_quality_score": mean(quality_values),
        "mean_lowlight_score": mean(lowlight_values),
        "mean_innovation_norm": mean(innovation_values),
        "mean_bottom_jump_norm": mean(bottom_jump_values),
        "mean_temporal_energy": mean(temporal_energy_values),
        "mode_switch_count": mode_switch_count,
        "rail_prior_available_rate": mean(rail_prior_available_values),
        "mean_rail_prediction_confidence": mean(rail_prediction_confidence_values),
        "mean_rail_prediction_distance_norm": mean(rail_prediction_distance_values),
        "mean_rail_bottom_prediction_distance_norm": mean(rail_bottom_prediction_distance_values),
        "rail_prior_reject_rate": mean(rail_prior_reject_values),
        "dynamic_corridor_available_rate": mean(dynamic_available_values),
        "dynamic_trusted_anchor_available_rate": mean(dynamic_trusted_available_values),
        "dynamic_anchor_frozen_rate": mean(dynamic_anchor_frozen_values),
        "dynamic_trusted_update_allowed_rate": mean(dynamic_trusted_update_values),
        "dynamic_switch_suspected_rate": mean(dynamic_switch_suspected_values),
        "dynamic_switch_confirmed_count": int(sum(dynamic_switch_confirmed_values)),
        "dynamic_drift_suspected_rate": mean(dynamic_drift_suspected_values),
        "dynamic_drift_confirmed_count": int(sum(dynamic_drift_confirmed_values)),
        "dynamic_drift_lockout_rate": mean(dynamic_lockout_values),
        "dynamic_safe_reacquire_candidate_rate": mean(dynamic_safe_reacquire_values),
        "dynamic_lockout_reject_rate": mean(dynamic_lockout_reject_values),
        "dynamic_safety_gate_reject_rate": mean(dynamic_safety_gate_reject_values),
        "dynamic_recently_unstable_rate": mean(dynamic_recently_unstable_values),
        "dynamic_active_blocked_rate": mean(dynamic_active_blocked_values),
        "dynamic_corridor_reject_rate": mean(dynamic_reject_values),
        "mean_dynamic_corridor_overlap": mean(dynamic_overlap_values),
        "mean_dynamic_bottom_corridor_overlap": mean(dynamic_bottom_overlap_values),
        "mean_dynamic_bottom_jump_norm": mean(dynamic_bottom_jump_values),
        "mean_dynamic_cumulative_bottom_drift_norm": mean(dynamic_cumulative_bottom_drift_values),
        "mean_dynamic_cumulative_mean_drift_norm": mean(dynamic_cumulative_mean_drift_values),
        "mean_dynamic_drift_direction_consistency": mean(dynamic_drift_consistency_values),
        "identity_memory_available_rate": mean(identity_available_values),
        "mean_memory_overlap": mean(memory_overlap_values),
        "mean_bottom_memory_overlap": mean(bottom_memory_overlap_values),
        "identity_reject_rate": mean(identity_reject_values),
        "identity_switch_count": int(np.nanmax(np.asarray(identity_switch_values, dtype=np.float32))) if identity_switch_values else 0,
        "mean_identity_lost_count": mean(identity_lost_values),
        "target_memory_available_rate": mean(target_available_values),
        "mean_target_memory_overlap": mean(target_overlap_values),
        "mean_target_bottom_memory_overlap": mean(target_bottom_overlap_values),
        "target_reject_rate": mean(target_reject_values),
        "auto_switch_count": int(sum(auto_switch_values)),
        "target_relocalization_rate": mean(target_relocalization_values),
        "propagated_path_rate": mean(propagated_values),
        "measured_path_rate": mean(measured_values),
        "no_path_rate": mean(no_path_values),
        "mean_predictive_hold_count": mean(predictive_hold_counts),
        "max_predictive_hold_count": int(np.nanmax(np.asarray(predictive_hold_counts, dtype=np.float32))) if predictive_hold_counts else 0,
        "predictive_hold_recovery_rate": mean(predictive_recoveries),
        "predictive_hold_timeout_count": int(sum(predictive_timeout_values)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run adaptive LATRack runtime.")
    parser.add_argument(
        "--normal-weights",
        "--baseline-weights",
        dest="normal_weights",
        type=Path,
        default=PROJECT_ROOT / "runs" / "seg" / "ego_track_yolo_v1" / "weights" / "last.pt",
    )
    parser.add_argument(
        "--lowlight-weights",
        type=Path,
        default=PROJECT_ROOT / "runs" / "seg" / "ego_track_yolo_lowlight_v1_ft" / "weights" / "last.pt",
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--log-csv", type=Path, default=PROJECT_ROOT / "outputs" / "logs" / "latrack_runtime.csv")
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--mode", choices=["adaptive", "normal_only", "lowlight_only"], default="adaptive")
    parser.add_argument("--use-hysteresis", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--instant-routing", action="store_true")
    parser.add_argument("--fallback", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--fallback-policy", choices=["none", "conservative", "full"], default="conservative")
    parser.add_argument("--max-fallback-attempts", type=int, default=1)
    parser.add_argument("--rail-prior", choices=["none", "predictive"], default="predictive")
    parser.add_argument("--rail-prior-history", type=int, default=5)
    parser.add_argument("--rail-prior-degree", type=int, default=2)
    parser.add_argument("--rail-prior-weight", type=float, default=1.5)
    parser.add_argument("--max-prediction-distance", type=float, default=0.18)
    parser.add_argument("--max-bottom-prediction-distance", type=float, default=0.22)
    parser.add_argument("--prediction-confidence-decay", type=float, default=0.85)
    parser.add_argument("--track-identity-memory", choices=["none", "memory"], default="none")
    parser.add_argument("--identity-memory-decay", type=float, default=0.90)
    parser.add_argument("--identity-memory-weight", type=float, default=2.0)
    parser.add_argument("--identity-switch-penalty", type=float, default=3.0)
    parser.add_argument("--min-memory-overlap", type=float, default=0.35)
    parser.add_argument("--min-bottom-memory-overlap", type=float, default=0.30)
    parser.add_argument("--switch-confirm-frames", type=int, default=4)
    parser.add_argument("--lost-before-switch-frames", type=int, default=6)
    parser.add_argument("--track-init-mode", choices=["bottom_center", "first_valid", "manual_x"], default="bottom_center")
    parser.add_argument("--track-init-x", type=float, default=None)
    parser.add_argument("--target-lock", default="false", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--allow-auto-switch", action="store_true")
    parser.add_argument("--target-memory-decay", type=float, default=0.98)
    parser.add_argument("--min-target-overlap", type=float, default=0.40)
    parser.add_argument("--min-bottom-target-overlap", type=float, default=0.35)
    parser.add_argument("--max-target-bottom-jump", type=float, default=0.22)
    parser.add_argument("--dynamic-corridor", choices=["none", "local"], default="local")
    parser.add_argument("--corridor-recent-window", type=int, default=15)
    parser.add_argument("--corridor-reset-after-lost", type=int, default=30)
    parser.add_argument("--corridor-velocity-ema-alpha", type=float, default=0.70)
    parser.add_argument("--corridor-max-velocity", type=float, default=0.08)
    parser.add_argument("--corridor-bottom-width", type=float, default=0.16)
    parser.add_argument("--corridor-middle-width", type=float, default=0.14)
    parser.add_argument("--corridor-top-width", type=float, default=0.22)
    parser.add_argument("--corridor-max-width-scale", type=float, default=2.0)
    parser.add_argument("--corridor-lost-width-growth", type=float, default=0.04)
    parser.add_argument("--corridor-min-overlap", type=float, default=0.45)
    parser.add_argument("--corridor-min-bottom-overlap", type=float, default=0.35)
    parser.add_argument("--corridor-max-mean-violation", type=float, default=0.08)
    parser.add_argument("--corridor-max-bottom-violation", type=float, default=0.12)
    parser.add_argument("--corridor-max-bottom-jump", type=float, default=0.22)
    parser.add_argument("--corridor-switch-confirm-frames", type=int, default=4)
    parser.add_argument("--corridor-pending-consistency", type=float, default=0.06)
    parser.add_argument("--corridor-switch-penalty", type=float, default=3.0)
    parser.add_argument("--corridor-hard-reject", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--corridor-trusted-update", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--corridor-trusted-min-overlap", type=float, default=0.65)
    parser.add_argument("--corridor-trusted-min-bottom-overlap", type=float, default=0.55)
    parser.add_argument("--corridor-trusted-max-mean-violation", type=float, default=0.04)
    parser.add_argument("--corridor-trusted-max-bottom-violation", type=float, default=0.06)
    parser.add_argument("--corridor-trusted-max-bottom-jump", type=float, default=0.10)
    parser.add_argument("--corridor-drift-guard", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--corridor-drift-window", type=int, default=8)
    parser.add_argument("--corridor-max-cumulative-bottom-drift", type=float, default=0.16)
    parser.add_argument("--corridor-max-cumulative-mean-drift", type=float, default=0.12)
    parser.add_argument("--corridor-min-drift-direction-consistency", type=float, default=0.70)
    parser.add_argument("--corridor-drift-confirm-frames", type=int, default=3)
    parser.add_argument("--corridor-freeze-anchor-on-drift", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--corridor-reject-confirmed-drift", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--corridor-max-trusted-anchor-age", type=int, default=20)
    parser.add_argument("--corridor-stale-anchor-soft-mode", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--corridor-drift-lockout", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--corridor-drift-lockout-frames", type=int, default=20)
    parser.add_argument("--corridor-safe-reacquire-confirm-frames", type=int, default=5)
    parser.add_argument("--corridor-safe-reacquire-max-bottom-offset", type=float, default=0.08)
    parser.add_argument("--corridor-safe-reacquire-max-mean-offset", type=float, default=0.06)
    parser.add_argument("--corridor-safe-reacquire-min-overlap", type=float, default=0.70)
    parser.add_argument("--corridor-safe-reacquire-min-bottom-overlap", type=float, default=0.60)
    parser.add_argument("--corridor-reject-same-drift-direction-in-lockout", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--corridor-lockout-direction-margin", type=float, default=0.03)
    parser.add_argument("--corridor-block-trusted-update-in-uncertain", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--corridor-require-consecutive-safe-updates", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--corridor-safe-update-confirm-frames", type=int, default=3)
    parser.add_argument("--corridor-safety-gate", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--corridor-reject-if-trusted-update-disallowed", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--corridor-trusted-disallowed-reject-bottom-offset", type=float, default=0.10)
    parser.add_argument("--corridor-trusted-disallowed-reject-mean-offset", type=float, default=0.08)
    parser.add_argument("--corridor-reject-confirmed-switch", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--corridor-confirmed-switch-enters-lockout", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--corridor-reject-large-absolute-offset", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--corridor-max-safe-bottom-offset", type=float, default=0.12)
    parser.add_argument("--corridor-max-safe-mean-offset", type=float, default=0.10)
    parser.add_argument("--corridor-require-corridor-when-recently-unstable", default="true", choices=["true", "false", "1", "0", "yes", "no"])
    parser.add_argument("--corridor-recent-unstable-window-frames", type=int, default=30)
    parser.add_argument("--corridor-unstable-active-block-frames", type=int, default=20)
    parser.add_argument("--predictive-hold", choices=["none", "short"], default="none")
    parser.add_argument("--max-predictive-hold-frames", type=int, default=15)
    parser.add_argument("--predictive-hold-decay", type=float, default=0.90)
    parser.add_argument("--min-predictive-hold-confidence", type=float, default=0.35)
    parser.add_argument("--predictive-hold-use-rail-prior", action="store_true", default=True)
    parser.add_argument("--reset-each-image", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--save-frames", action="store_true", help="Accepted for CLI compatibility; image-folder frames are always saved.")
    parser.add_argument("--temporal-filter", choices=["none", "ema", "physics"], default="physics")
    parser.add_argument("--max-mean-innovation", type=float, default=0.10)
    parser.add_argument("--max-bottom-jump", type=float, default=0.14)
    parser.add_argument("--max-zigzag-score", type=float, default=0.030)
    parser.add_argument("--max-curvature-score", type=float, default=0.050)
    parser.add_argument("--hold-to-lost-frames", type=int, default=10)
    parser.add_argument("--debug-draw-raw", action="store_true")
    parser.add_argument("--debug-draw-predicted", action="store_true")
    parser.add_argument("--debug-draw-candidates", action="store_true")
    parser.add_argument("--debug-draw-masks", action="store_true")
    parser.add_argument("--debug-draw-rail-prior", action="store_true")
    parser.add_argument("--debug-draw-identity-memory", action="store_true")
    parser.add_argument("--debug-draw-target-memory", action="store_true")
    parser.add_argument("--debug-draw-dynamic-corridor", action="store_true")
    parser.add_argument("--debug-draw-predictive-hold", action="store_true")
    return parser.parse_args()


def forced_or_router_mode(mode: str, router_mode: str) -> str:
    if mode == "normal_only":
        return "normal"
    if mode == "lowlight_only":
        return "low_light"
    return router_mode


def _as_centerline(points) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 2:
        return np.empty((0, 2), dtype=np.float32)
    arr = arr[np.all(np.isfinite(arr), axis=1)].astype(np.float32)
    return arr if arr.shape[0] >= 2 else np.empty((0, 2), dtype=np.float32)


def list_source_images(source: Path) -> list[Path]:
    if source.is_file() and source.suffix.lower() in IMAGE_EXTENSIONS:
        return [source]
    if source.is_dir():
        direct = [path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
        if direct:
            return sorted(direct)
        return sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    return []


def is_video(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        return False

    capture = cv2.VideoCapture(str(path))
    try:
        if capture.isOpened():
            ok, _ = capture.read()
            if ok:
                return True
    finally:
        capture.release()

    return False


def parse_bool(value: str) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def fmt(value) -> str:
    if value is None:
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return "" if not np.isfinite(number) else f"{number:.6f}"


def to_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def mean(values) -> float:
    arr = np.asarray(values, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def relative_path(path: Path) -> str:
    return display_path(path)


def safe_stem(path: Path) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in path.stem).strip("_")


if __name__ == "__main__":
    raise SystemExit(main())
