"""Navigation-aware centerline candidate extraction from binary rail masks."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.interpolate import UnivariateSpline


@dataclass
class CenterlineCandidate:
    points: np.ndarray
    widths: np.ndarray
    score: float
    source: str
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class RowPairState:
    y: float
    x_left: float
    x_right: float
    x_mid: float
    width: float
    score: float = 1.0


def preprocess_binary_mask(
    mask: np.ndarray,
    close_kernel: int = 5,
    open_kernel: int = 3,
) -> np.ndarray:
    """Convert a mask to binary 0/1 and apply light morphology."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)

    if close_kernel > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    if open_kernel > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    return (binary > 0).astype(np.uint8)


def split_segments(xs: np.ndarray, gap_thr: int = 12) -> list[np.ndarray]:
    """Split foreground x coordinates into continuous row segments."""
    xs = np.sort(np.asarray(xs, dtype=np.int32))
    if xs.size == 0:
        return []

    gaps = np.flatnonzero(np.diff(xs) > gap_thr) + 1
    return [segment for segment in np.split(xs, gaps) if segment.size > 0]


def get_row_anchors(
    image_h: int,
    y_min_ratio: float = 0.20,
    y_max_ratio: float = 0.98,
    num_rows: int = 50,
    bottom_first: bool = True,
) -> np.ndarray:
    """Return unique integer row anchors for row-wise rail-pair extraction."""
    if image_h <= 0 or num_rows <= 0:
        return np.empty((0,), dtype=np.int32)

    y_min = int(np.clip(round(image_h * y_min_ratio), 0, image_h - 1))
    y_max = int(np.clip(round(image_h * y_max_ratio), 0, image_h - 1))
    if y_max < y_min:
        y_min, y_max = y_max, y_min

    rows = np.linspace(y_min, y_max, num_rows)
    rows = np.unique(np.rint(rows).astype(np.int32))
    rows = rows[(rows >= 0) & (rows < image_h)]
    if bottom_first:
        rows = rows[::-1]
    return rows


def extract_rail_centers_at_row(
    mask: np.ndarray,
    y: int,
    search_radius: int = 2,
    gap_thr: int = 8,
    min_segment_width: int = 1,
) -> list[float]:
    """Extract rail x-centers from a small vertical band around one row."""
    binary = (mask > 0).astype(np.uint8)
    image_h = binary.shape[0]
    y0 = max(0, int(y) - search_radius)
    y1 = min(image_h, int(y) + search_radius + 1)
    if y0 >= y1:
        return []

    _, xs = np.where(binary[y0:y1] > 0)
    if xs.size == 0:
        return []

    centers: list[float] = []
    for segment in split_segments(np.unique(xs), gap_thr=gap_thr):
        width = int(segment[-1] - segment[0] + 1)
        if width < min_segment_width:
            continue
        centers.append(float((float(segment[0]) + float(segment[-1])) * 0.5))
    return sorted(centers)


def build_adjacent_pair_states(
    row_centers: dict[int, list[float]],
    image_w: int,
    min_pair_width: int = 8,
    max_pair_width_ratio: float = 0.60,
) -> dict[int, list[RowPairState]]:
    """Create adjacent rail-pair states for each row anchor."""
    max_pair_width = max_pair_width_ratio * image_w
    pair_states_by_y: dict[int, list[RowPairState]] = {}

    for y, centers in row_centers.items():
        sorted_centers = sorted(float(center) for center in centers)
        row_pairs: list[RowPairState] = []
        for x_left, x_right in zip(sorted_centers[:-1], sorted_centers[1:]):
            width = x_right - x_left
            if width < min_pair_width or width > max_pair_width:
                continue
            x_mid = (x_left + x_right) * 0.5
            row_pairs.append(
                RowPairState(
                    y=float(y),
                    x_left=float(x_left),
                    x_right=float(x_right),
                    x_mid=float(x_mid),
                    width=float(width),
                    score=1.0,
                )
            )
        if row_pairs:
            pair_states_by_y[int(y)] = row_pairs

    return pair_states_by_y


def select_bottom_primary_pair(
    pair_states_by_y: dict[int, list[RowPairState]],
    image_h: int,
    image_w: int,
    target_x_ratio: float = 0.5,
    bottom_roi_ratio: float = 0.65,
) -> RowPairState | None:
    """Select the bottom ego-track adjacent rail pair as the primary seed."""
    if image_h <= 0 or image_w <= 0:
        return None

    preferred_min_y = max(bottom_roi_ratio, 0.75) * image_h
    eligible_rows = [
        (y, row_pairs)
        for y, row_pairs in pair_states_by_y.items()
        if y >= preferred_min_y
    ]
    if not eligible_rows:
        eligible_rows = [
            (y, row_pairs)
            for y, row_pairs in pair_states_by_y.items()
            if y >= bottom_roi_ratio * image_h
        ]

    best_pair: RowPairState | None = None
    best_score = -np.inf

    for _, row_pairs in eligible_rows:
        for pair in row_pairs:
            score = row_pair_ego_score(pair, image_h, image_w, target_x_ratio)
            if score > best_score:
                best_score = score
                best_pair = RowPairState(
                    pair.y,
                    pair.x_left,
                    pair.x_right,
                    pair.x_mid,
                    pair.width,
                    float(score),
                )

    return best_pair


def row_pair_straddles_target(
    pair: RowPairState,
    image_w: int,
    target_x_ratio: float = 0.5,
    tolerance_ratio: float = 0.05,
) -> bool:
    """Return True when the target x lies between the two adjacent rail centers."""
    if image_w <= 0:
        return False
    x_target = float(target_x_ratio) * float(image_w)
    tolerance = float(tolerance_ratio) * float(image_w)
    left = min(float(pair.x_left), float(pair.x_right)) - tolerance
    right = max(float(pair.x_left), float(pair.x_right)) + tolerance
    return bool(left <= x_target <= right)


def row_pair_ego_score(
    pair: RowPairState,
    image_h: int,
    image_w: int,
    target_x_ratio: float = 0.5,
) -> float:
    """Score an adjacent rail pair as the likely ego-track corridor."""
    if image_h <= 0 or image_w <= 0:
        return 0.0

    x_target = float(target_x_ratio) * float(image_w)
    straddle_score = 1.0 if row_pair_straddles_target(pair, image_w, target_x_ratio) else 0.0
    midline_score = 1.0 - min(1.0, abs(float(pair.x_mid) - x_target) / max(1.0, 0.5 * image_w))
    bottom_score = float(np.clip(float(pair.y) / max(1.0, float(image_h)), 0.0, 1.0))
    return float(np.clip(0.55 * straddle_score + 0.30 * midline_score + 0.15 * bottom_score, 0.0, 1.0))


def track_pair_path_upwards(
    pair_states_by_y: dict[int, list[RowPairState]],
    start_pair: RowPairState,
    image_h: int,
    image_w: int,
    max_missing_rows: int = 8,
    lambda_mid: float = 1.0,
    lambda_width: float = 0.6,
    lambda_center: float = 0.3,
    target_x_ratio: float = 0.5,
) -> list[RowPairState]:
    """Greedily track an adjacent rail pair from bottom to top row anchors."""
    x_target = target_x_ratio * image_w
    rows = sorted((row for row in pair_states_by_y if row < start_pair.y), reverse=True)
    path = [start_pair]
    previous = start_pair
    missing = 0

    for y in rows:
        row_pairs = pair_states_by_y.get(y, [])
        if not row_pairs:
            missing += 1
            if missing > max_missing_rows:
                break
            continue

        valid_options = []
        for pair in row_pairs:
            mid_jump = abs(pair.x_mid - previous.x_mid)
            width_jump = abs(pair.width - previous.width)
            if mid_jump > 0.25 * image_w:
                continue
            if width_jump > 0.35 * image_w:
                continue

            cost = (
                lambda_mid * mid_jump / max(1.0, image_w)
                + lambda_width * width_jump / max(1.0, image_w)
                + lambda_center * abs(pair.x_mid - x_target) / max(1.0, image_w)
            )
            valid_options.append((cost, pair))

        if not valid_options:
            missing += 1
            if missing > max_missing_rows:
                break
            continue

        _, chosen = min(valid_options, key=lambda item: item[0])
        path.append(chosen)
        previous = chosen
        missing = 0

    return path


def pair_path_to_centerline_candidate(
    path: list[RowPairState],
    image_h: int,
    image_w: int,
    source: str = "row_anchor_pair_midline",
) -> CenterlineCandidate | None:
    """Convert a tracked row-pair path into a smoothed centerline candidate."""
    if len(path) < 4:
        return None

    sorted_path = sorted(path, key=lambda state: state.y)
    raw_points = np.asarray([[state.x_mid, state.y] for state in sorted_path], dtype=np.float32)
    raw_widths = np.asarray([state.width for state in sorted_path], dtype=np.float32)
    if raw_points.shape[0] < 4:
        return None

    smooth = smooth_centerline(raw_points, image_h, image_w, num_out=40, smoothing=85.0)
    if smooth.shape[0] < 4:
        return None

    widths = _interpolate_widths(raw_points[:, 1], raw_widths, smooth[:, 1])
    candidate = CenterlineCandidate(smooth, widths, 0.0, source)
    width_cv = float(np.std(widths) / (np.mean(widths) + 1e-6)) if widths.size else 1.0
    width_consistency = 1.0 - min(1.0, width_cv)
    smoothness = 1.0 / max(1.0, candidate_zigzag_ratio(candidate))
    score = float(
        np.clip(
            0.25 * candidate_y_coverage(candidate, image_h)
            + 0.25 * candidate_bottom_reach(candidate, image_h)
            + 0.20 * width_consistency
            + 0.15 * candidate_centrality_score(candidate, image_w)
            + 0.15 * smoothness,
            0.0,
            1.0,
        )
    )
    return CenterlineCandidate(smooth, widths.astype(np.float32), score, source)


def extract_row_anchor_pair_candidates(
    mask: np.ndarray,
    image_shape: tuple | None = None,
    target_x_ratio: float = 0.5,
    num_rows: int = 60,
    max_candidates: int = 5,
) -> list[CenterlineCandidate]:
    """Extract ERDC navigation candidates by tracking adjacent rail pairs over row anchors."""
    if mask is None:
        return []

    image_h, image_w = image_shape[:2] if image_shape is not None else mask.shape[:2]
    binary = preprocess_binary_mask(mask, close_kernel=3, open_kernel=0)
    rows = get_row_anchors(image_h, y_min_ratio=0.20, y_max_ratio=0.98, num_rows=num_rows)
    if rows.size == 0:
        return []

    row_centers = {
        int(y): extract_rail_centers_at_row(
            binary,
            int(y),
            search_radius=3,
            gap_thr=10,
            min_segment_width=1,
        )
        for y in rows
    }
    row_centers = {y: centers for y, centers in row_centers.items() if len(centers) >= 2}
    if not row_centers:
        return []

    pair_states_by_y = build_adjacent_pair_states(
        row_centers,
        image_w,
        min_pair_width=8,
        max_pair_width_ratio=0.60,
    )
    if not pair_states_by_y:
        return []

    primary_seed = select_bottom_primary_pair(pair_states_by_y, image_h, image_w, target_x_ratio)
    if primary_seed is None:
        return []

    candidates: list[CenterlineCandidate] = []
    primary_path = track_pair_path_upwards(pair_states_by_y, primary_seed, image_h, image_w, target_x_ratio=target_x_ratio)
    primary = pair_path_to_centerline_candidate(
        primary_path,
        image_h,
        image_w,
        source="row_anchor_primary_midline",
    )
    if primary is not None:
        candidates.append(primary)

    alt_seeds = _select_row_anchor_alt_seeds(
        pair_states_by_y,
        primary_seed,
        image_h,
        image_w,
        target_x_ratio,
        limit=max_candidates * 2,
    )
    for seed in alt_seeds:
        path = track_pair_path_upwards(pair_states_by_y, seed, image_h, image_w, target_x_ratio=target_x_ratio)
        candidate = pair_path_to_centerline_candidate(
            path,
            image_h,
            image_w,
            source="row_anchor_alt_midline",
        )
        if candidate is not None:
            candidates.append(candidate)

    filtered = filter_centerline_candidates(
        candidates,
        image_h,
        image_w,
        min_points=8,
        min_y_coverage=0.14,
        min_length=35.0,
        max_zigzag_ratio=2.6,
        reject_horizontal=True,
    )
    if not filtered:
        return []

    primary_filtered = [candidate for candidate in filtered if candidate.source == "row_anchor_primary_midline"]
    alt_filtered = [candidate for candidate in filtered if candidate.source != "row_anchor_primary_midline"]
    ranked_primary = rank_navigation_candidates(
        primary_filtered,
        image_h,
        image_w,
        target_x_ratio,
        prefer_sources=("row_anchor_primary_midline", "row_anchor_alt_midline", "rail_pair_midline"),
    )
    ranked_alts = rank_navigation_candidates(
        alt_filtered,
        image_h,
        image_w,
        target_x_ratio,
        prefer_sources=("row_anchor_primary_midline", "row_anchor_alt_midline", "rail_pair_midline"),
    )
    return _deduplicate_candidates(ranked_primary[:1] + ranked_alts, image_w)[:max_candidates]


def smooth_centerline(
    points: np.ndarray,
    image_h: int,
    image_w: int,
    num_out: int = 40,
    smoothing: float = 30.0,
) -> np.ndarray:
    """Fit a robust smooth x(y) curve and resample it."""
    raw = np.asarray(points, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float32)

    raw = raw[np.all(np.isfinite(raw), axis=1)]
    if raw.shape[0] < 4:
        return raw.astype(np.float32)

    raw = raw[np.argsort(raw[:, 1])]
    unique_y = np.unique(raw[:, 1])
    if unique_y.size < 4 or float(unique_y[-1] - unique_y[0]) < 2.0:
        return raw.astype(np.float32)

    xs = np.array([np.median(raw[raw[:, 1] == y, 0]) for y in unique_y], dtype=np.float32)
    ys = unique_y.astype(np.float32)

    try:
        spline = UnivariateSpline(ys, xs, k=min(3, len(ys) - 1), s=smoothing)
        out_y = np.linspace(float(ys[0]), float(ys[-1]), num_out, dtype=np.float32)
        out_x = spline(out_y).astype(np.float32)
    except Exception:
        return raw.astype(np.float32)

    out_x = np.clip(out_x, 0, max(0, image_w - 1))
    out_y = np.clip(out_y, 0, max(0, image_h - 1))
    return np.column_stack([out_x, out_y]).astype(np.float32)


def extract_corridor_centerline_candidates(
    mask: np.ndarray,
    num_samples: int = 40,
    y_min_ratio: float = 0.20,
    min_width: int = 8,
    target_x_ratio: float = 0.5,
) -> list[CenterlineCandidate]:
    """Extract a target-track corridor centerline without spanning unrelated tracks."""
    binary = (mask > 0).astype(np.uint8)
    image_h, image_w = binary.shape[:2]
    x_target = float(target_x_ratio * image_w)
    y_start = int(np.clip(image_h * y_min_ratio, 0, image_h - 1))
    rows = np.linspace(y_start, image_h - 1, num_samples, dtype=np.int32)

    points: list[tuple[float, float]] = []
    widths: list[float] = []
    prev_center: float | None = None
    for y in rows:
        xs = np.flatnonzero(binary[y] > 0)
        if xs.size == 0:
            continue

        segments = split_segments(xs)
        row_options = _corridor_row_options(segments, x_target, min_width)
        if not row_options:
            continue

        if prev_center is None:
            center_x, width = min(row_options, key=lambda item: abs(item[0] - x_target))
        else:
            center_x, width = min(
                row_options,
                key=lambda item: abs(item[0] - x_target) + 0.75 * abs(item[0] - prev_center),
            )
        if width < min_width:
            continue
        prev_center = float(center_x)
        points.append((float(center_x), float(y)))
        widths.append(float(width))

    min_rows = max(6, int(num_samples * 0.25))
    if len(points) < min_rows:
        return []

    raw_points = np.asarray(points, dtype=np.float32)
    smooth = smooth_centerline(raw_points, image_h, image_w, num_out=num_samples, smoothing=120.0)
    smooth_widths = _interpolate_widths(raw_points[:, 1], np.asarray(widths), smooth[:, 1])
    temp = CenterlineCandidate(smooth, smooth_widths, 0.0, "corridor_edges")
    score = float(
        np.clip(
            0.45 * (len(points) / max(1, num_samples))
            + 0.30 * candidate_bottom_reach(temp, image_h)
            + 0.25 * candidate_centrality_score(temp, image_w, target_x_ratio),
            0.0,
            1.0,
        )
    )
    return [CenterlineCandidate(smooth, smooth_widths, score, "corridor_edges")]


def extract_rail_line_component_candidates(
    mask: np.ndarray,
    min_area: int = 20,
    num_out: int = 40,
) -> list[CenterlineCandidate]:
    """Extract one candidate per connected rail-line component."""
    binary = (mask > 0).astype(np.uint8)
    image_h, image_w = binary.shape[:2]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    candidates: list[CenterlineCandidate] = []
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        ys, xs = np.where(labels == label_id)
        if ys.size < 4:
            continue

        raw_points, raw_widths = _row_median_points(xs, ys)
        if raw_points.shape[0] < 4:
            continue

        smooth = smooth_centerline(raw_points, image_h, image_w, num_out=num_out, smoothing=18.0)
        smooth_widths = _interpolate_widths(raw_points[:, 1], raw_widths, smooth[:, 1])
        if smooth_widths.size == 0 or np.nanmedian(smooth_widths) <= 0:
            smooth_widths = np.full((smooth.shape[0],), 2.0, dtype=np.float32)

        temp = CenterlineCandidate(smooth, smooth_widths.astype(np.float32), 1.0, "component_line")
        coverage = candidate_y_coverage(temp, image_h)
        bottom_reach = candidate_bottom_reach(temp, image_h)
        area_score = float(np.clip(np.log1p(area) / np.log1p(image_h * image_w * 0.03), 0.0, 1.0))
        score = float(np.clip(0.45 * coverage + 0.35 * bottom_reach + 0.20 * area_score, 0.0, 1.0))
        candidates.append(CenterlineCandidate(smooth, smooth_widths.astype(np.float32), score, "component_line"))

    return sorted(candidates, key=lambda candidate: candidate.score, reverse=True)


def extract_pair_centerline_candidates(
    line_candidates: list[CenterlineCandidate],
    image_w: int,
    image_h: int | None = None,
    target_x_ratio: float = 0.5,
    min_pair_distance: int = 12,
    max_pair_distance_ratio: float = 0.65,
    min_y_overlap_ratio: float = 0.30,
    max_width_cv: float = 1.0,
) -> list[CenterlineCandidate]:
    """Generate navigation midlines between plausible adjacent rail-line pairs."""
    if image_h is None:
        image_h = _infer_image_h(line_candidates)

    pairs: list[CenterlineCandidate] = []
    max_pair_distance = max_pair_distance_ratio * image_w

    for idx_a in range(len(line_candidates)):
        for idx_b in range(idx_a + 1, len(line_candidates)):
            first = line_candidates[idx_a]
            second = line_candidates[idx_b]
            aligned = _align_pair(
                first.points,
                second.points,
                num_out=40,
                min_y_overlap_ratio=min_y_overlap_ratio,
            )
            if aligned is None:
                continue

            common_y, x1, x2, overlap_ratio = aligned
            widths = np.abs(x1 - x2).astype(np.float32)
            median_width = float(np.median(widths))
            mean_width = float(np.mean(widths))
            width_cv = float(np.std(widths) / (mean_width + 1e-6))

            if median_width < min_pair_distance or median_width > max_pair_distance:
                continue
            if width_cv > max_width_cv:
                continue
            if not _pair_has_reasonable_geometry(common_y, x1, x2, image_h):
                continue

            raw_midline = np.column_stack([(x1 + x2) * 0.5, common_y]).astype(np.float32)
            smooth = smooth_centerline(raw_midline, image_h, image_w, num_out=40, smoothing=28.0)
            smooth_widths = _interpolate_widths(common_y, widths, smooth[:, 1])
            candidate = CenterlineCandidate(smooth, smooth_widths, 0.0, "rail_pair_midline")

            width_consistency_score = 1.0 - min(1.0, width_cv)
            avg_line_score = 0.5 * (first.score + second.score)
            bottom_reach = candidate_bottom_reach(candidate, image_h)
            centrality = candidate_centrality_score(candidate, image_w, target_x_ratio)
            score = float(
                np.clip(
                    0.25 * avg_line_score
                    + 0.20 * overlap_ratio
                    + 0.20 * width_consistency_score
                    + 0.20 * bottom_reach
                    + 0.15 * centrality,
                    0.0,
                    1.0,
                )
            )
            pairs.append(CenterlineCandidate(smooth, smooth_widths, score, "rail_pair_midline"))

    return sorted(pairs, key=lambda candidate: candidate.score, reverse=True)


def extract_centerline_candidates(
    mask: np.ndarray,
    mode: str = "auto",
    image_shape: tuple | None = None,
    max_candidates: int = 5,
    target_x_ratio: float = 0.5,
    apply_geometry_refinement: bool = False,
    component_aware: bool = False,
) -> list[CenterlineCandidate]:
    """Extract and rank centerline candidates with a bottom-center track prior."""
    if mask is None:
        return []

    image_h, image_w = image_shape[:2] if image_shape is not None else mask.shape[:2]
    mode = mode.lower()
    if mode == "ego_track":
        mode = "corridor"
        component_aware = True
        apply_geometry_refinement = True

    geometry_mask = (np.asarray(mask) > 0).astype(np.uint8)

    def finish(candidates: list[CenterlineCandidate], min_y_coverage: float = 0.20) -> list[CenterlineCandidate]:
        finalized = _finalize_candidates(
            candidates,
            image_h,
            image_w,
            max_candidates,
            target_x_ratio,
            min_y_coverage=min_y_coverage,
        )
        if apply_geometry_refinement and finalized:
            from latrack.geometry_constraints import filter_and_refine_candidates_geometry

            finalized = filter_and_refine_candidates_geometry(
                finalized,
                geometry_mask,
                image_w,
                image_h,
                target_x_ratio=target_x_ratio,
                max_candidates=max_candidates,
                allow_fallback=True,
            )
        return finalized[:max_candidates]

    if mode in {"erdc", "rail_lines"}:
        row_anchor_candidates = extract_row_anchor_pair_candidates(
            mask,
            image_shape=image_shape,
            target_x_ratio=target_x_ratio,
            num_rows=60,
            max_candidates=max_candidates,
        )
        if row_anchor_candidates:
            if apply_geometry_refinement:
                from latrack.geometry_constraints import filter_and_refine_candidates_geometry

                return filter_and_refine_candidates_geometry(
                    row_anchor_candidates,
                    geometry_mask,
                    image_w,
                    image_h,
                    target_x_ratio=target_x_ratio,
                    max_candidates=max_candidates,
                    allow_fallback=True,
                )
            return row_anchor_candidates[:max_candidates]

        binary = preprocess_binary_mask(mask, close_kernel=3, open_kernel=0)
        line_candidates = filter_centerline_candidates(
            extract_rail_line_component_candidates(binary, min_area=12),
            image_h,
            image_w,
            min_points=8,
            min_y_coverage=0.12,
            min_length=35.0,
            max_zigzag_ratio=4.0,
        )
        pair_candidates = filter_centerline_candidates(
            extract_pair_centerline_candidates(line_candidates, image_w, image_h, target_x_ratio),
            image_h,
            image_w,
            min_points=8,
            min_y_coverage=0.18,
            min_length=50.0,
            max_zigzag_ratio=2.2,
        )
        ranked_pairs = rank_navigation_candidates(pair_candidates, image_h, image_w, target_x_ratio)
        if len(ranked_pairs) >= max_candidates and not apply_geometry_refinement:
            return ranked_pairs[:max_candidates]
        ranked_lines = rank_navigation_candidates(line_candidates, image_h, image_w, target_x_ratio)
        candidates = (ranked_pairs + ranked_lines)[:max_candidates]
        if apply_geometry_refinement and candidates:
            from latrack.geometry_constraints import filter_and_refine_candidates_geometry

            return filter_and_refine_candidates_geometry(
                candidates,
                geometry_mask,
                image_w,
                image_h,
                target_x_ratio=target_x_ratio,
                max_candidates=max_candidates,
                allow_fallback=True,
            )
        return candidates

    selected_mask = mask
    component_modes = {"track_human", "semantic", "corridor"}
    if component_aware and mode in component_modes:
        from latrack.geometry_constraints import (
            row_segment_centerline_from_mask,
            select_ego_component_mask,
        )

        selected_mask, components = select_ego_component_mask(
            mask,
            image_w,
            image_h,
            target_x_ratio=target_x_ratio,
        )
        geometry_mask = selected_mask
        row_points = row_segment_centerline_from_mask(
            selected_mask,
            image_w,
            image_h,
            target_x_ratio=target_x_ratio,
            num_rows=60,
        )
        component_seed_candidates: list[CenterlineCandidate] = []
        if row_points is not None and row_points.shape[0] >= 4:
            component_seed_candidates.append(
                CenterlineCandidate(
                    row_points,
                    np.full((row_points.shape[0],), 40.0, dtype=np.float32),
                    float(components[0].score if components else 0.65),
                    "row_segment_component",
                    {
                        "component_aware": True,
                        "num_components": len(components),
                        "component_score": float(components[0].score if components else 0.0),
                    },
                )
            )
    else:
        component_seed_candidates = []

    binary = preprocess_binary_mask(selected_mask)
    if mode == "track_human":
        candidates = component_seed_candidates + extract_corridor_centerline_candidates(binary, target_x_ratio=target_x_ratio)
        if not candidates:
            lines = extract_rail_line_component_candidates(binary, min_area=30)
            candidates = extract_pair_centerline_candidates(lines, image_w, image_h, target_x_ratio)
        return finish(candidates, min_y_coverage=0.15)

    if mode == "semantic":
        candidates = component_seed_candidates + extract_corridor_centerline_candidates(binary, target_x_ratio=target_x_ratio)
        lines = filter_centerline_candidates(
            extract_rail_line_component_candidates(binary, min_area=30),
            image_h,
            image_w,
            min_points=8,
            min_y_coverage=0.12,
            min_length=35.0,
            max_zigzag_ratio=2.8,
            reject_horizontal=True,
        )
        candidates.extend(extract_pair_centerline_candidates(lines, image_w, image_h, target_x_ratio))
        return finish(candidates, min_y_coverage=0.15)

    if mode == "corridor":
        candidates = component_seed_candidates + extract_corridor_centerline_candidates(binary, target_x_ratio=target_x_ratio)
        return finish(candidates, min_y_coverage=0.15)

    if mode == "auto":
        corridor = extract_corridor_centerline_candidates(binary, target_x_ratio=target_x_ratio)
        row_anchor = extract_row_anchor_pair_candidates(
            binary,
            image_shape=image_shape,
            target_x_ratio=target_x_ratio,
            max_candidates=max_candidates,
        )
        lines = extract_rail_line_component_candidates(binary)
        pairs = extract_pair_centerline_candidates(lines, image_w, image_h, target_x_ratio)
        return finish(row_anchor + corridor + lines + pairs)

    raise ValueError(f"Unknown centerline extraction mode: {mode}")


def get_bottom_point(candidate: CenterlineCandidate) -> np.ndarray:
    points = np.asarray(candidate.points, dtype=np.float32)
    if points.size == 0:
        return np.array([np.nan, np.nan], dtype=np.float32)
    return points[np.nanargmax(points[:, 1])]


def get_top_point(candidate: CenterlineCandidate) -> np.ndarray:
    points = np.asarray(candidate.points, dtype=np.float32)
    if points.size == 0:
        return np.array([np.nan, np.nan], dtype=np.float32)
    return points[np.nanargmin(points[:, 1])]


def candidate_bottom_x(candidate: CenterlineCandidate) -> float:
    return float(get_bottom_point(candidate)[0])


def candidate_bottom_reach(candidate: CenterlineCandidate, image_h: int) -> float:
    if image_h <= 0 or candidate.points.size == 0:
        return 0.0
    return float(np.clip(get_bottom_point(candidate)[1] / image_h, 0.0, 1.0))


def candidate_centrality_score(
    candidate: CenterlineCandidate,
    image_w: int,
    target_x_ratio: float = 0.5,
) -> float:
    if image_w <= 0 or candidate.points.size == 0:
        return 0.0
    x_target = target_x_ratio * image_w
    centrality_cost = abs(candidate_bottom_x(candidate) - x_target) / image_w
    return float(np.clip(1.0 - min(1.0, centrality_cost * 2.0), 0.0, 1.0))


def candidate_zigzag_ratio(candidate: CenterlineCandidate) -> float:
    points = np.asarray(candidate.points, dtype=np.float32)
    if points.shape[0] < 2:
        return float("inf")
    length = centerline_length(candidate)
    straight = float(np.linalg.norm(points[-1] - points[0]))
    if straight < 1e-6:
        return float("inf")
    return float(length / straight)


def is_mostly_forward(candidate: CenterlineCandidate, image_h: int) -> bool:
    top = get_top_point(candidate)
    bottom = get_bottom_point(candidate)
    if not np.all(np.isfinite(top)) or not np.all(np.isfinite(bottom)):
        return False
    dy = abs(float(bottom[1] - top[1]))
    dx = abs(float(bottom[0] - top[0]))
    return dy >= 0.20 * image_h and dy >= 0.35 * dx


def filter_centerline_candidates(
    candidates: list[CenterlineCandidate],
    image_h: int,
    image_w: int,
    min_points: int = 8,
    min_y_coverage: float = 0.20,
    min_length: float = 60.0,
    max_zigzag_ratio: float = 2.5,
    reject_horizontal: bool = True,
) -> list[CenterlineCandidate]:
    """Remove short, noisy, horizontal, or invalid candidates."""
    valid: list[CenterlineCandidate] = []
    for candidate in candidates:
        points = np.asarray(candidate.points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < min_points:
            continue
        if not np.all(np.isfinite(points)):
            continue

        points[:, 0] = np.clip(points[:, 0], 0, max(0, image_w - 1))
        points[:, 1] = np.clip(points[:, 1], 0, max(0, image_h - 1))
        widths = _normalized_widths(candidate.widths, points.shape[0])
        clipped = CenterlineCandidate(points, widths, float(np.clip(candidate.score, 0.0, 1.0)), candidate.source)

        if candidate_y_coverage(clipped, image_h) < min_y_coverage:
            continue
        if centerline_length(clipped) < min_length:
            continue
        if reject_horizontal and not is_mostly_forward(clipped, image_h):
            continue
        if _has_large_horizontal_step(clipped, image_w):
            continue
        if candidate_zigzag_ratio(clipped) > max_zigzag_ratio:
            continue
        valid.append(clipped)

    return sorted(valid, key=lambda candidate: candidate.score, reverse=True)


def rank_navigation_candidates(
    candidates: list[CenterlineCandidate],
    image_h: int,
    image_w: int,
    target_x_ratio: float = 0.5,
    prefer_sources: tuple[str, ...] = (
        "row_anchor_primary_midline",
        "row_anchor_alt_midline",
        "rail_pair_midline",
        "corridor_edges",
    ),
) -> list[CenterlineCandidate]:
    """Rank candidates according to the bottom-center navigation prior."""
    ranked: list[CenterlineCandidate] = []
    for candidate in candidates:
        centrality = candidate_centrality_score(candidate, image_w, target_x_ratio)
        bottom_reach = candidate_bottom_reach(candidate, image_h)
        source_score = 1.0 if candidate.source in prefer_sources else 0.6
        smoothness_score = 1.0 / max(1.0, candidate_zigzag_ratio(candidate))
        navigation_score = float(
            np.clip(
                0.30 * centrality
                + 0.25 * bottom_reach
                + 0.20 * source_score
                + 0.15 * candidate.score
                + 0.10 * smoothness_score,
                0.0,
                1.0,
            )
        )
        ranked.append(
            CenterlineCandidate(
                points=candidate.points,
                widths=candidate.widths,
                score=navigation_score,
                source=candidate.source,
            )
        )

    return sorted(ranked, key=lambda candidate: candidate.score, reverse=True)


def centerline_bottom_error(candidate: CenterlineCandidate, image_width: int) -> float:
    """Distance of the bottom-most centerline point from image center, normalized."""
    if candidate.points.size == 0 or image_width <= 0:
        return 1.0
    return float(abs(candidate_bottom_x(candidate) - image_width * 0.5) / image_width)


def centerline_length(candidate: CenterlineCandidate) -> float:
    """Polyline length in pixels."""
    points = np.asarray(candidate.points, dtype=np.float32)
    if points.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def candidate_y_coverage(candidate: CenterlineCandidate, image_h: int) -> float:
    """Vertical image coverage of a centerline candidate."""
    points = np.asarray(candidate.points, dtype=np.float32)
    if points.size == 0 or image_h <= 0:
        return 0.0
    return float(np.clip((np.nanmax(points[:, 1]) - np.nanmin(points[:, 1])) / image_h, 0.0, 1.0))


def draw_centerline(
    image: np.ndarray,
    candidate: CenterlineCandidate,
    color: tuple[int, int, int] = (0, 165, 255),
    thickness: int = 2,
) -> np.ndarray:
    """Draw one centerline candidate on a BGR image."""
    output = image.copy()
    points = np.asarray(candidate.points, dtype=np.float32)
    points = points[np.all(np.isfinite(points), axis=1)]
    if points.shape[0] < 2:
        return output

    int_points = np.rint(points).astype(np.int32)
    for p1, p2 in zip(int_points[:-1], int_points[1:]):
        cv2.line(output, tuple(p1), tuple(p2), color, thickness, cv2.LINE_AA)

    bottom = int_points[np.argmax(int_points[:, 1])]
    cv2.circle(output, tuple(bottom), max(3, thickness + 1), color, -1, cv2.LINE_AA)
    return output


def draw_centerline_candidates(
    image: np.ndarray,
    candidates: list[CenterlineCandidate],
    max_draw: int = 5,
    max_labels: int = 3,
) -> np.ndarray:
    """Draw a clean navigation preview with a primary candidate."""
    output = image.copy()
    colors = [
        (0, 165, 255),
        (255, 0, 255),
        (255, 180, 0),
        (0, 255, 255),
        (40, 80, 255),
    ]

    visible = candidates[:max_draw]
    for index, candidate in enumerate(visible):
        color = colors[index % len(colors)]
        thickness = 4 if index == 0 else 2
        output = draw_centerline(output, candidate, color=color, thickness=thickness)

        if index < max_labels and candidate.points.shape[0] >= 2:
            bottom = np.rint(get_bottom_point(candidate)).astype(int)
            label_y = int(np.clip(bottom[1] - 10 - index * 18, 16, image.shape[0] - 8))
            label_x = int(np.clip(bottom[0] + 8, 4, image.shape[1] - 240))
            prefix = "primary" if index == 0 else f"alt{index}"
            label = f"{prefix} {candidate.score:.2f} {candidate.source}"
            _draw_text(output, label, (label_x, label_y), color, scale=0.45)

    return output


def _finalize_candidates(
    candidates: list[CenterlineCandidate],
    image_h: int,
    image_w: int,
    max_candidates: int,
    target_x_ratio: float,
    min_y_coverage: float = 0.20,
) -> list[CenterlineCandidate]:
    filtered = filter_centerline_candidates(
        candidates,
        image_h,
        image_w,
        min_points=8,
        min_y_coverage=min_y_coverage,
        min_length=45.0,
        max_zigzag_ratio=2.5,
        reject_horizontal=True,
    )
    ranked = rank_navigation_candidates(filtered, image_h, image_w, target_x_ratio)
    return ranked[:max_candidates]


def _corridor_row_options(
    segments: list[np.ndarray],
    x_target: float,
    min_width: int,
) -> list[tuple[float, float]]:
    options: list[tuple[float, float]] = []
    segment_infos = []
    for segment in segments:
        left = float(np.percentile(segment, 5))
        right = float(np.percentile(segment, 95))
        width = max(1.0, right - left)
        center = (left + right) * 0.5
        segment_infos.append((left, right, center, width))
        if width >= min_width:
            options.append((center, width))

    for first, second in zip(segment_infos[:-1], segment_infos[1:]):
        left_center = first[2]
        right_center = second[2]
        pair_width = abs(right_center - left_center)
        if pair_width >= min_width:
            options.append(((left_center + right_center) * 0.5, pair_width))

    if not options and segment_infos:
        closest = min(segment_infos, key=lambda item: abs(item[2] - x_target))
        options.append((closest[2], closest[3]))
    return options


def _select_row_anchor_alt_seeds(
    pair_states_by_y: dict[int, list[RowPairState]],
    primary_seed: RowPairState,
    image_h: int,
    image_w: int,
    target_x_ratio: float,
    limit: int = 10,
    bottom_roi_ratio: float = 0.60,
) -> list[RowPairState]:
    scored: list[tuple[float, RowPairState]] = []
    for y, row_pairs in pair_states_by_y.items():
        if y < bottom_roi_ratio * image_h:
            continue
        for pair in row_pairs:
            if abs(pair.y - primary_seed.y) < 1e-3 and abs(pair.x_mid - primary_seed.x_mid) < 3.0:
                continue
            ego_score = row_pair_ego_score(pair, image_h, image_w, target_x_ratio)
            width_score = 1.0 - min(1.0, pair.width / max(1.0, image_w * 0.60))
            score = 0.80 * ego_score + 0.20 * width_score
            scored.append((float(score), pair))

    scored.sort(key=lambda item: item[0], reverse=True)
    seeds: list[RowPairState] = []
    for score, pair in scored:
        if any(abs(pair.x_mid - seed.x_mid) < 12.0 and abs(pair.y - seed.y) < image_h * 0.08 for seed in seeds):
            continue
        seeds.append(RowPairState(pair.y, pair.x_left, pair.x_right, pair.x_mid, pair.width, score))
        if len(seeds) >= limit:
            break
    return seeds


def _deduplicate_candidates(
    candidates: list[CenterlineCandidate],
    image_w: int,
    bottom_x_thr: float = 16.0,
) -> list[CenterlineCandidate]:
    deduped: list[CenterlineCandidate] = []
    for candidate in candidates:
        bottom_x = candidate_bottom_x(candidate)
        if any(abs(bottom_x - candidate_bottom_x(existing)) < bottom_x_thr for existing in deduped):
            continue
        if _has_large_horizontal_step(candidate, image_w):
            continue
        deduped.append(candidate)
    return deduped


def _row_median_points(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = np.unique(ys)
    points: list[tuple[float, float]] = []
    widths: list[float] = []
    for y in rows:
        row_xs = xs[ys == y]
        if row_xs.size == 0:
            continue
        points.append((float(np.median(row_xs)), float(y)))
        widths.append(float(np.max(row_xs) - np.min(row_xs) + 1))
    return np.asarray(points, dtype=np.float32), np.asarray(widths, dtype=np.float32)


def _interpolate_widths(src_y: np.ndarray, src_widths: np.ndarray, dst_y: np.ndarray) -> np.ndarray:
    if dst_y.size == 0:
        return np.empty((0,), dtype=np.float32)
    if src_y.size == 0 or src_widths.size == 0:
        return np.ones((dst_y.size,), dtype=np.float32)

    order = np.argsort(src_y)
    y_sorted = src_y[order].astype(np.float32)
    widths_sorted = src_widths[order].astype(np.float32)
    unique_y, unique_indices = np.unique(y_sorted, return_index=True)
    unique_widths = widths_sorted[unique_indices]
    if unique_y.size == 1:
        return np.full((dst_y.size,), float(unique_widths[0]), dtype=np.float32)
    return np.interp(dst_y, unique_y, unique_widths).astype(np.float32)


def _align_pair(
    first_points: np.ndarray,
    second_points: np.ndarray,
    num_out: int = 40,
    min_y_overlap_ratio: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    first = _unique_sorted_points(first_points)
    second = _unique_sorted_points(second_points)
    if first.shape[0] < 4 or second.shape[0] < 4:
        return None

    y_min = max(float(first[:, 1].min()), float(second[:, 1].min()))
    y_max = min(float(first[:, 1].max()), float(second[:, 1].max()))
    if y_max <= y_min:
        return None

    first_range = max(1.0, float(first[:, 1].max() - first[:, 1].min()))
    second_range = max(1.0, float(second[:, 1].max() - second[:, 1].min()))
    overlap_ratio = (y_max - y_min) / min(first_range, second_range)
    if overlap_ratio < min_y_overlap_ratio:
        return None

    common_y = np.linspace(y_min, y_max, num_out, dtype=np.float32)
    x1 = np.interp(common_y, first[:, 1], first[:, 0]).astype(np.float32)
    x2 = np.interp(common_y, second[:, 1], second[:, 0]).astype(np.float32)
    return common_y, x1, x2, float(np.clip(overlap_ratio, 0.0, 1.0))


def _unique_sorted_points(points: np.ndarray) -> np.ndarray:
    raw = np.asarray(points, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float32)
    raw = raw[np.all(np.isfinite(raw), axis=1)]
    if raw.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    raw = raw[np.argsort(raw[:, 1])]
    unique_y = np.unique(raw[:, 1])
    out = [(float(np.median(raw[raw[:, 1] == y, 0])), float(y)) for y in unique_y]
    return np.asarray(out, dtype=np.float32)


def _pair_has_reasonable_geometry(
    common_y: np.ndarray,
    x1: np.ndarray,
    x2: np.ndarray,
    image_h: int,
) -> bool:
    top_width = abs(float(x1[0] - x2[0]))
    bottom_width = abs(float(x1[-1] - x2[-1]))
    if bottom_width < 1.0:
        return False
    convergence_ok = top_width <= bottom_width * 1.8
    midline = CenterlineCandidate(
        points=np.column_stack([(x1 + x2) * 0.5, common_y]).astype(np.float32),
        widths=np.abs(x1 - x2).astype(np.float32),
        score=1.0,
        source="rail_pair_midline",
    )
    return convergence_ok and is_mostly_forward(midline, image_h)


def _normalized_widths(widths: np.ndarray, num_points: int) -> np.ndarray:
    widths = np.asarray(widths, dtype=np.float32)
    if widths.shape[0] == num_points and np.all(np.isfinite(widths)):
        return widths
    value = float(np.nanmedian(widths)) if widths.size else 1.0
    if not np.isfinite(value):
        value = 1.0
    return np.full((num_points,), value, dtype=np.float32)


def _has_large_horizontal_step(candidate: CenterlineCandidate, image_w: int) -> bool:
    points = np.asarray(candidate.points, dtype=np.float32)
    if points.shape[0] < 2:
        return False
    deltas = np.diff(points, axis=0)
    abs_dx = np.abs(deltas[:, 0])
    abs_dy = np.abs(deltas[:, 1])
    max_allowed_dx = max(35.0, image_w * 0.10)
    horizontal_steps = (abs_dx > max_allowed_dx) & (abs_dx > 2.5 * (abs_dy + 1.0))
    return bool(np.any(horizontal_steps))


def _infer_image_h(candidates: list[CenterlineCandidate]) -> int:
    max_y = 1.0
    for candidate in candidates:
        points = np.asarray(candidate.points, dtype=np.float32)
        if points.size:
            max_y = max(max_y, float(np.nanmax(points[:, 1])))
    return int(max_y + 1)


def _draw_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    scale: float = 0.45,
) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
