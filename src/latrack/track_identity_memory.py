"""Ego-track identity memory for preserving the followed rail corridor."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrackIdentityMemoryConfig:
    enabled: bool = True
    num_anchors: int = 40
    memory_decay: float = 0.90
    corridor_width_bottom_px: float = 90.0
    corridor_width_top_px: float = 180.0
    min_memory_overlap: float = 0.35
    min_bottom_memory_overlap: float = 0.30
    strong_memory_overlap: float = 0.60
    max_bottom_identity_jump_norm: float = 0.18
    switch_confirm_frames: int = 4
    lost_before_switch_frames: int = 6
    relocalize_confirm_frames: int = 3
    identity_penalty_weight: float = 2.0
    switch_penalty_weight: float = 3.0
    target_init_mode: str = "bottom_center"
    manual_init_x: float | None = None
    target_lock_enabled: bool = True
    allow_auto_switch: bool = False
    target_memory_decay: float = 0.98
    min_target_overlap: float = 0.40
    min_bottom_target_overlap: float = 0.35
    max_target_bottom_jump_norm: float = 0.22
    target_switch_hard_reject: bool = True
    clear_target_after_long_lost: bool = False
    long_lost_clear_frames: int = 999999


@dataclass
class TrackIdentityState:
    state: str
    locked: bool
    locked_centerline: object
    memory_centerline: object
    short_term_memory_centerline: object
    long_term_target_centerline: object
    lost_count: int
    switch_candidate_count: int
    last_frame_id: int
    target_locked_frame_id: int


@dataclass
class TrackIdentityScore:
    memory_available: bool
    memory_overlap: float = 0.0
    bottom_memory_overlap: float = 0.0
    bottom_identity_jump_norm: float = 0.0
    identity_penalty: float = 0.0
    switch_penalty: float = 0.0
    identity_reject_reasons: list[str] = field(default_factory=list)
    target_memory_available: bool = False
    target_memory_overlap: float = 0.0
    target_bottom_memory_overlap: float = 0.0
    target_bottom_jump_norm: float = 0.0
    target_penalty: float = 0.0
    target_reject_reasons: list[str] = field(default_factory=list)
    target_relocalization_allowed: bool = True


class TrackIdentityMemory:
    """Maintain an online memory of the accepted ego-track identity."""

    def __init__(self, config: TrackIdentityMemoryConfig | None = None):
        self.config = config or TrackIdentityMemoryConfig()
        self.locked_centerline: np.ndarray | None = None
        self.memory_centerline: np.ndarray | None = None
        self.short_term_memory_centerline: np.ndarray | None = None
        self.long_term_target_centerline: np.ndarray | None = None
        self.state: str = "uninitialized"
        self.locked: bool = False
        self.lost_count: int = 0
        self.switch_candidate_count: int = 0
        self.last_frame_id: int = -1
        self.target_locked_frame_id: int = -1
        self._switch_candidate_centerline: np.ndarray | None = None
        self.switch_count: int = 0

    def reset(self) -> None:
        self.locked_centerline = None
        self.memory_centerline = None
        self.short_term_memory_centerline = None
        self.long_term_target_centerline = None
        self.state = "uninitialized"
        self.locked = False
        self.lost_count = 0
        self.switch_candidate_count = 0
        self.last_frame_id = -1
        self.target_locked_frame_id = -1
        self._switch_candidate_centerline = None
        self.switch_count = 0

    def get_state(self) -> TrackIdentityState:
        return TrackIdentityState(
            state=self.state,
            locked=self.locked,
            locked_centerline=self.locked_centerline,
            memory_centerline=self.memory_centerline,
            short_term_memory_centerline=self.short_term_memory_centerline,
            long_term_target_centerline=self.long_term_target_centerline,
            lost_count=self.lost_count,
            switch_candidate_count=self.switch_candidate_count,
            last_frame_id=self.last_frame_id,
            target_locked_frame_id=self.target_locked_frame_id,
        )

    def resample_centerline(self, centerline, image_shape) -> np.ndarray | None:
        points = _sanitize_centerline(centerline)
        if points.shape[0] < 2:
            return None
        image_h = int(image_shape[0])
        y_min = float(np.min(points[:, 1]))
        y_max = float(np.max(points[:, 1]))
        if not np.isfinite(y_min) or not np.isfinite(y_max) or y_max <= y_min:
            return None
        anchors_y = np.linspace(y_min, y_max, int(max(2, self.config.num_anchors)), dtype=np.float32)
        unique_y = np.unique(points[:, 1])
        if unique_y.size < 2:
            return None
        xs = np.asarray([np.median(points[points[:, 1] == y, 0]) for y in unique_y], dtype=np.float32)
        anchors_x = np.interp(anchors_y, unique_y, xs).astype(np.float32)
        anchors_y = np.clip(anchors_y, 0, max(0, image_h - 1)).astype(np.float32)
        return np.column_stack([anchors_x, anchors_y]).astype(np.float32)

    def initialize(self, centerline, image_shape, frame_id=None) -> None:
        sampled = self.resample_centerline(centerline, image_shape)
        if sampled is None:
            return
        self.locked_centerline = sampled.copy()
        self.memory_centerline = sampled.copy()
        self.short_term_memory_centerline = sampled.copy()
        if self.long_term_target_centerline is None:
            self.long_term_target_centerline = sampled.copy()
            self.target_locked_frame_id = -1 if frame_id is None else int(frame_id)
        self.state = "locked"
        self.locked = True
        self.lost_count = 0
        self.switch_candidate_count = 0
        self.last_frame_id = -1 if frame_id is None else int(frame_id)

    def build_corridor_widths(self, image_shape, centerline=None) -> np.ndarray:
        base = self.memory_centerline if centerline is None else centerline
        if base is None:
            return np.empty((0,), dtype=np.float32)
        y = np.asarray(base, dtype=np.float32)[:, 1]
        image_h = max(1.0, float(image_shape[0] - 1))
        y_norm = np.clip(y / image_h, 0.0, 1.0)
        # bottom is y_norm near 1.0; top is near 0.0
        widths = self.config.corridor_width_top_px + y_norm * (
            self.config.corridor_width_bottom_px - self.config.corridor_width_top_px
        )
        return np.asarray(widths, dtype=np.float32)

    def compute_memory_overlap(self, candidate_centerline, image_shape, memory_centerline=None) -> tuple[float, float]:
        memory = self.memory_centerline if memory_centerline is None else memory_centerline
        if memory is None:
            return 0.0, 0.0
        candidate = self.resample_centerline(candidate_centerline, image_shape)
        if candidate is None or candidate.shape != memory.shape:
            return 0.0, 0.0
        widths = np.maximum(self.build_corridor_widths(image_shape, memory), 1.0)
        dx = np.abs(candidate[:, 0] - memory[:, 0])
        overlap = np.exp(-0.5 * (dx / widths) ** 2)
        y_norm = candidate[:, 1] / max(1.0, float(image_shape[0] - 1))
        bottom_mask = y_norm >= 0.60
        memory_overlap = float(np.mean(overlap)) if overlap.size else 0.0
        bottom_overlap = float(np.mean(overlap[bottom_mask])) if np.any(bottom_mask) else memory_overlap
        return memory_overlap, bottom_overlap

    def score_candidate(self, candidate_centerline, image_shape) -> TrackIdentityScore:
        if not self.config.enabled or self.memory_centerline is None:
            return TrackIdentityScore(memory_available=False)
        candidate = self.resample_centerline(candidate_centerline, image_shape)
        if candidate is None or candidate.shape != self.memory_centerline.shape:
            return TrackIdentityScore(
                memory_available=True,
                identity_penalty=1.0,
                switch_penalty=1.0,
                identity_reject_reasons=["identity_centerline_unavailable"],
            )
        memory_overlap, bottom_overlap = self.compute_memory_overlap(candidate, image_shape, self.memory_centerline)
        image_w = max(1.0, float(image_shape[1]))
        bottom_identity_jump_norm = float(abs(_bottom_x(candidate) - _bottom_x(self.memory_centerline)) / image_w)
        reasons: list[str] = []
        if memory_overlap < self.config.min_memory_overlap:
            reasons.append("memory_overlap_too_low")
        if bottom_overlap < self.config.min_bottom_memory_overlap:
            reasons.append("bottom_memory_overlap_too_low")
        if bottom_identity_jump_norm > self.config.max_bottom_identity_jump_norm:
            reasons.append("bottom_identity_jump_too_large")
        identity_penalty = float(np.clip(1.0 - memory_overlap, 0.0, 1.0))
        switch_penalty = float(np.clip(bottom_identity_jump_norm / max(1e-6, self.config.max_bottom_identity_jump_norm), 0.0, 2.0))
        if memory_overlap >= self.config.strong_memory_overlap and bottom_overlap >= self.config.strong_memory_overlap:
            switch_penalty *= 0.25
        target_available = self.long_term_target_centerline is not None
        target_overlap = 0.0
        target_bottom_overlap = 0.0
        target_bottom_jump_norm = 0.0
        target_penalty = 0.0
        target_reasons: list[str] = []
        target_allowed = True
        if target_available:
            target_overlap, target_bottom_overlap = self.compute_memory_overlap(
                candidate,
                image_shape,
                self.long_term_target_centerline,
            )
            target_bottom_jump_norm = float(abs(_bottom_x(candidate) - _bottom_x(self.long_term_target_centerline)) / image_w)
            target_penalty = float(np.clip(1.0 - target_overlap, 0.0, 1.0))
            if target_overlap < self.config.min_target_overlap:
                target_reasons.append("target_memory_overlap_too_low")
            if target_bottom_overlap < self.config.min_bottom_target_overlap:
                target_reasons.append("target_bottom_memory_overlap_too_low")
            if target_bottom_jump_norm > self.config.max_target_bottom_jump_norm:
                target_reasons.append("target_bottom_jump_too_large")
            target_allowed = self.can_relocalize_to_candidate_values(
                target_overlap,
                target_bottom_overlap,
                target_bottom_jump_norm,
            )
        return TrackIdentityScore(
            memory_available=True,
            memory_overlap=memory_overlap,
            bottom_memory_overlap=bottom_overlap,
            bottom_identity_jump_norm=bottom_identity_jump_norm,
            identity_penalty=identity_penalty,
            switch_penalty=switch_penalty,
            identity_reject_reasons=reasons,
            target_memory_available=target_available,
            target_memory_overlap=target_overlap,
            target_bottom_memory_overlap=target_bottom_overlap,
            target_bottom_jump_norm=target_bottom_jump_norm,
            target_penalty=target_penalty,
            target_reject_reasons=target_reasons,
            target_relocalization_allowed=target_allowed,
        )

    def update_accepted(self, centerline, image_shape, frame_id=None) -> None:
        sampled = self.resample_centerline(centerline, image_shape)
        if sampled is None:
            self.update_rejected()
            return
        if self.memory_centerline is None:
            self.initialize(sampled, image_shape, frame_id=frame_id)
            return
        decay = float(np.clip(self.config.memory_decay, 0.0, 1.0))
        self.memory_centerline = (decay * self.memory_centerline + (1.0 - decay) * sampled).astype(np.float32)
        self.short_term_memory_centerline = self.memory_centerline.copy()
        if self.long_term_target_centerline is None:
            self.long_term_target_centerline = sampled.copy()
            self.target_locked_frame_id = -1 if frame_id is None else int(frame_id)
        else:
            target_overlap, target_bottom_overlap = self.compute_memory_overlap(sampled, image_shape, self.long_term_target_centerline)
            if target_overlap >= self.config.strong_memory_overlap and target_bottom_overlap >= self.config.strong_memory_overlap:
                target_decay = float(np.clip(self.config.target_memory_decay, 0.0, 1.0))
                self.long_term_target_centerline = (
                    target_decay * self.long_term_target_centerline + (1.0 - target_decay) * sampled
                ).astype(np.float32)
        self.locked_centerline = sampled.copy()
        self.state = "locked"
        self.locked = True
        self.lost_count = 0
        self.switch_candidate_count = 0
        self._switch_candidate_centerline = None
        self.last_frame_id = -1 if frame_id is None else int(frame_id)

    def update_rejected(self) -> None:
        if self.memory_centerline is None:
            self.state = "uninitialized"
            return
        self.lost_count += 1
        if (
            self.config.clear_target_after_long_lost
            and self.lost_count >= self.config.long_lost_clear_frames
        ):
            self.long_term_target_centerline = None
            self.target_locked_frame_id = -1
        if self.lost_count >= self.config.lost_before_switch_frames:
            self.state = "lost"
        else:
            self.state = "uncertain"

    def allow_switch(self, candidate_score: TrackIdentityScore, path_filter_status: str) -> bool:
        if self.config.target_lock_enabled and self.long_term_target_centerline is not None and not self.config.allow_auto_switch:
            return candidate_score.target_relocalization_allowed
        if not candidate_score.memory_available:
            return True
        if candidate_score.memory_overlap >= self.config.strong_memory_overlap:
            return True
        if self.lost_count < self.config.lost_before_switch_frames:
            return False
        if self.switch_candidate_count < self.config.switch_confirm_frames:
            return False
        if path_filter_status not in {"lost", "no_track", "hold_previous", "relocalizing"}:
            return False
        return True

    def can_relocalize_to_candidate(self, candidate_score: TrackIdentityScore) -> bool:
        if not self.config.target_lock_enabled or self.long_term_target_centerline is None:
            return True
        if self.config.allow_auto_switch:
            return True
        return bool(candidate_score.target_relocalization_allowed)

    def can_relocalize_to_candidate_values(
        self,
        target_overlap: float,
        target_bottom_overlap: float,
        target_bottom_jump_norm: float,
    ) -> bool:
        if not self.config.target_lock_enabled or self.long_term_target_centerline is None:
            return True
        return bool(
            target_overlap >= self.config.min_target_overlap
            and target_bottom_overlap >= self.config.min_bottom_target_overlap
            and target_bottom_jump_norm <= self.config.max_target_bottom_jump_norm
        )

    def update_switch_candidate(self, candidate_centerline, candidate_score: TrackIdentityScore) -> None:
        if not candidate_score.memory_available or not candidate_score.identity_reject_reasons:
            self.switch_candidate_count = 0
            self._switch_candidate_centerline = None
            return
        sampled = _sanitize_centerline(candidate_centerline)
        if sampled.shape[0] < 2:
            return
        if self._switch_candidate_centerline is None:
            self._switch_candidate_centerline = sampled.copy()
            self.switch_candidate_count = 1
            return
        current_bottom = _bottom_x(sampled)
        previous_bottom = _bottom_x(self._switch_candidate_centerline)
        if abs(current_bottom - previous_bottom) <= 50.0:
            self.switch_candidate_count += 1
            self._switch_candidate_centerline = sampled.copy()
        else:
            self.switch_candidate_count = 1
            self._switch_candidate_centerline = sampled.copy()


def _sanitize_centerline(centerline) -> np.ndarray:
    if centerline is None:
        return np.empty((0, 2), dtype=np.float32)
    points = np.asarray(centerline, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float32)
    points = points[np.all(np.isfinite(points), axis=1)]
    if points.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32)
    return points[np.argsort(points[:, 1])].astype(np.float32)


def _bottom_x(points: np.ndarray) -> float:
    pts = _sanitize_centerline(points)
    if pts.shape[0] == 0:
        return float("nan")
    return float(pts[np.argmax(pts[:, 1]), 0])
