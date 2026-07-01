"""Motion-aware short-term corridor gate for experimental LATRack runtime."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class DynamicCorridorGateConfig:
    enabled: bool = True
    recent_window_frames: int = 15
    reset_after_lost_frames: int = 30
    velocity_ema_alpha: float = 0.70
    max_velocity_norm: float = 0.08
    bottom_width_norm: float = 0.16
    middle_width_norm: float = 0.14
    top_width_norm: float = 0.22
    max_width_scale: float = 2.0
    lost_width_growth: float = 0.04
    min_corridor_overlap: float = 0.45
    min_bottom_corridor_overlap: float = 0.35
    max_mean_violation_norm: float = 0.08
    max_bottom_violation_norm: float = 0.12
    max_bottom_jump_norm: float = 0.22
    switch_confirm_frames: int = 4
    pending_consistency_norm: float = 0.06
    switch_penalty: float = 3.0
    hard_reject_before_confirm: bool = True
    unavailable_after_long_lost: bool = True
    trusted_update_enabled: bool = True
    trusted_update_min_overlap: float = 0.65
    trusted_update_min_bottom_overlap: float = 0.55
    trusted_update_max_mean_violation_norm: float = 0.04
    trusted_update_max_bottom_violation_norm: float = 0.06
    trusted_update_max_bottom_jump_norm: float = 0.10
    drift_guard_enabled: bool = True
    drift_window: int = 8
    max_cumulative_bottom_drift_norm: float = 0.16
    max_cumulative_mean_drift_norm: float = 0.12
    min_drift_direction_consistency: float = 0.70
    drift_confirm_frames: int = 3
    freeze_anchor_on_suspected_drift: bool = True
    reject_on_confirmed_drift: bool = True
    max_trusted_anchor_age: int = 20
    stale_anchor_soft_mode: bool = True
    drift_lockout_enabled: bool = True
    drift_lockout_frames: int = 20
    safe_reacquire_confirm_frames: int = 5
    safe_reacquire_max_bottom_offset_norm: float = 0.08
    safe_reacquire_max_mean_offset_norm: float = 0.06
    safe_reacquire_min_corridor_overlap: float = 0.70
    safe_reacquire_min_bottom_overlap: float = 0.60
    reject_same_drift_direction_in_lockout: bool = True
    lockout_direction_margin_norm: float = 0.03
    block_trusted_update_in_uncertain: bool = True
    require_consecutive_safe_updates: bool = True
    safe_update_confirm_frames: int = 3
    safety_gate_enabled: bool = True
    reject_if_trusted_update_disallowed: bool = True
    trusted_disallowed_reject_bottom_offset_norm: float = 0.10
    trusted_disallowed_reject_mean_offset_norm: float = 0.08
    reject_confirmed_switch: bool = True
    confirmed_switch_enters_lockout: bool = True
    reject_large_absolute_offset: bool = True
    max_safe_bottom_offset_norm: float = 0.12
    max_safe_mean_offset_norm: float = 0.10
    require_corridor_when_recently_unstable: bool = True
    recent_unstable_window_frames: int = 30
    unstable_active_block_frames: int = 20


@dataclass
class DynamicCorridorGateState:
    last_accepted_centerline: object = None
    previous_accepted_centerline: object = None
    smoothed_velocity: object = None
    last_accepted_frame_id: int | None = None
    trusted_anchor_centerline: object = None
    trusted_anchor_frame_id: int | None = None
    last_displayed_centerline: object = None
    recent_bottom_offsets: list[float] = field(default_factory=list)
    recent_mean_offsets: list[float] = field(default_factory=list)
    recent_drift_signs: list[int] = field(default_factory=list)
    drift_suspect_count: int = 0
    anchor_frozen: bool = False
    drift_lockout_active: bool = False
    drift_lockout_until_frame: int | None = None
    drift_lockout_direction: int = 0
    safe_reacquire_count: int = 0
    consecutive_safe_update_count: int = 0
    last_unstable_frame_id: int | None = None
    active_block_until_frame: int | None = None
    last_safety_reject_reason: list[str] = field(default_factory=list)
    pending_switch_count: int = 0
    pending_switch_bottom_x_norm: float | None = None
    pending_switch_mean_x_norm: float | None = None
    state: str = "uninitialized"


@dataclass
class DynamicCorridorGateScore:
    available: bool
    predicted_centerline: object = None
    trusted_anchor_centerline: object = None
    corridor_widths: object = None
    trusted_anchor_available: bool = False
    trusted_anchor_age: int = 0
    anchor_frozen: bool = False
    trusted_update_allowed: bool = False
    corridor_overlap: float = 0.0
    bottom_corridor_overlap: float = 0.0
    mean_violation_norm: float = 0.0
    bottom_violation_norm: float = 0.0
    bottom_jump_norm: float = 0.0
    bottom_offset_norm: float = 0.0
    mean_offset_norm: float = 0.0
    cumulative_bottom_drift_norm: float = 0.0
    cumulative_mean_drift_norm: float = 0.0
    drift_direction_consistency: float = 0.0
    drift_suspected: bool = False
    drift_confirmed: bool = False
    drift_lockout_active: bool = False
    drift_lockout_direction: int = 0
    safe_reacquire_candidate: bool = False
    safe_reacquire_count: int = 0
    lockout_reject: bool = False
    lockout_reject_reasons: list[str] = field(default_factory=list)
    consecutive_safe_update_count: int = 0
    safety_gate_reject: bool = False
    safety_gate_reject_reasons: list[str] = field(default_factory=list)
    recently_unstable: bool = False
    active_blocked: bool = False
    active_block_until_frame: int | None = None
    last_unstable_frame_id: int | None = None
    switch_suspected: bool = False
    switch_confirmed: bool = False
    pending_switch_count: int = 0
    penalty: float = 0.0
    reject_reasons: list[str] = field(default_factory=list)


class MotionAwareDynamicCorridorGate:
    """Gate ego-track candidates using a short-term motion-predicted corridor."""

    def __init__(self, config: DynamicCorridorGateConfig | None = None):
        self.config = config or DynamicCorridorGateConfig()
        self.state = DynamicCorridorGateState()

    def reset(self) -> None:
        self.state = DynamicCorridorGateState()

    def update_accepted(self, centerline, frame_id: int, image_shape, score: DynamicCorridorGateScore | None = None) -> None:
        sampled = _resample_centerline(centerline)
        if sampled.shape[0] < 2:
            self.update_rejected(frame_id)
            return

        previous = _as_centerline(self.state.last_displayed_centerline)
        self.state.previous_accepted_centerline = previous.copy() if previous.shape[0] >= 2 else None
        self.state.last_accepted_centerline = sampled.copy()
        self.state.last_displayed_centerline = sampled.copy()
        self.state.last_accepted_frame_id = int(frame_id)
        self.state.state = "tracking"

        if previous.shape[0] < 2:
            self.state.smoothed_velocity = np.zeros_like(sampled, dtype=np.float32)
        else:
            aligned_previous = _align_to_y(previous, sampled[:, 1])
            if aligned_previous.shape != sampled.shape:
                self.state.smoothed_velocity = np.zeros_like(sampled, dtype=np.float32)
            else:
                velocity = (sampled - aligned_previous).astype(np.float32)
                velocity[:, 1] = 0.0
                max_velocity_px = max(1.0, float(image_shape[1]) * float(self.config.max_velocity_norm))
                velocity[:, 0] = np.clip(velocity[:, 0], -max_velocity_px, max_velocity_px)
                previous_velocity = _as_centerline(self.state.smoothed_velocity)
                alpha = float(np.clip(self.config.velocity_ema_alpha, 0.0, 1.0))
                if previous_velocity.shape == velocity.shape:
                    velocity = (alpha * previous_velocity + (1.0 - alpha) * velocity).astype(np.float32)
                    velocity[:, 0] = np.clip(velocity[:, 0], -max_velocity_px, max_velocity_px)
                self.state.smoothed_velocity = velocity

        if _as_centerline(self.state.trusted_anchor_centerline).shape[0] < 2:
            self.state.trusted_anchor_centerline = sampled.copy()
            self.state.trusted_anchor_frame_id = int(frame_id)
            self.state.anchor_frozen = False
            self._clear_drift_history()
            return
        if (
            score is not None
            and not score.available
            and score.trusted_anchor_available
            and score.trusted_anchor_age > self.config.max_trusted_anchor_age
            and self.config.stale_anchor_soft_mode
        ):
            self.state.trusted_anchor_centerline = sampled.copy()
            self.state.trusted_anchor_frame_id = int(frame_id)
            self.state.anchor_frozen = False
            self._clear_drift_history()
            return

        update_allowed = self._trusted_update_allowed(score)
        if update_allowed and self.config.require_consecutive_safe_updates:
            self.state.consecutive_safe_update_count += 1
            update_allowed = self.state.consecutive_safe_update_count >= int(self.config.safe_update_confirm_frames)
        elif not update_allowed:
            self.state.consecutive_safe_update_count = 0
        if update_allowed:
            anchor = _as_centerline(self.state.trusted_anchor_centerline)
            aligned_sampled = _align_to_y(sampled, anchor[:, 1]) if anchor.shape[0] >= 2 else sampled
            if aligned_sampled.shape == anchor.shape:
                self.state.trusted_anchor_centerline = (0.90 * anchor + 0.10 * aligned_sampled).astype(np.float32)
            else:
                self.state.trusted_anchor_centerline = sampled.copy()
            self.state.trusted_anchor_frame_id = int(frame_id)
            self.state.anchor_frozen = False
            self.state.pending_switch_count = 0
            self.state.pending_switch_bottom_x_norm = None
            self.state.pending_switch_mean_x_norm = None
            self.state.consecutive_safe_update_count = 0
        elif self.config.freeze_anchor_on_suspected_drift:
            self.state.anchor_frozen = True

    def update_rejected(self, frame_id: int) -> None:
        last_frame = self.state.last_accepted_frame_id
        if last_frame is None:
            self.state.state = "uninitialized"
            return
        frame_age = int(frame_id) - int(last_frame)
        self.state.state = "lost" if frame_age > self.config.recent_window_frames else "uncertain"
        if frame_age > self.config.reset_after_lost_frames:
            self.state.pending_switch_count = 0
            self.state.pending_switch_bottom_x_norm = None
            self.state.pending_switch_mean_x_norm = None
            self._release_lockout()
            self._clear_drift_history()
            if self.config.unavailable_after_long_lost:
                self.reset()

    def predict_centerline(self, frame_id: int, image_shape) -> np.ndarray | None:
        anchor = _as_centerline(self.state.trusted_anchor_centerline)
        if not self.config.enabled or anchor.shape[0] < 2 or self.state.trusted_anchor_frame_id is None:
            return None
        frame_age = max(0, int(frame_id) - int(self.state.trusted_anchor_frame_id))
        if frame_age > self.config.max_trusted_anchor_age:
            if self.config.stale_anchor_soft_mode:
                self._clear_drift_history()
                return None
        if (
            self.config.unavailable_after_long_lost
            and frame_age > self.config.recent_window_frames
            and not self.state.drift_lockout_active
        ):
            return None

        velocity = _as_centerline(self.state.smoothed_velocity)
        if velocity.shape != anchor.shape:
            velocity = np.zeros_like(anchor, dtype=np.float32)
        predicted = (anchor + velocity).astype(np.float32)
        image_h, image_w = int(image_shape[0]), int(image_shape[1])
        predicted[:, 0] = np.clip(predicted[:, 0], 0, max(0, image_w - 1))
        predicted[:, 1] = np.clip(predicted[:, 1], 0, max(0, image_h - 1))
        return predicted

    def build_corridor(self, predicted_centerline, frame_age: int, image_shape) -> np.ndarray:
        predicted = _as_centerline(predicted_centerline)
        if predicted.shape[0] < 2:
            return np.empty((0,), dtype=np.float32)
        image_h = max(1.0, float(image_shape[0] - 1))
        image_w = max(1.0, float(image_shape[1]))
        y_norm = np.clip(predicted[:, 1] / image_h, 0.0, 1.0)
        widths_norm = np.where(
            y_norm < 0.5,
            self.config.top_width_norm + (self.config.middle_width_norm - self.config.top_width_norm) * (y_norm / 0.5),
            self.config.middle_width_norm
            + (self.config.bottom_width_norm - self.config.middle_width_norm) * ((y_norm - 0.5) / 0.5),
        )
        width_scale = min(float(self.config.max_width_scale), 1.0 + float(self.config.lost_width_growth) * max(0, int(frame_age)))
        return (np.maximum(widths_norm, 0.0) * image_w * width_scale).astype(np.float32)

    def score_candidate(self, candidate_centerline, frame_id: int, image_shape) -> DynamicCorridorGateScore:
        anchor = _as_centerline(self.state.trusted_anchor_centerline)
        anchor_age = max(0, int(frame_id) - int(self.state.trusted_anchor_frame_id or frame_id))
        recently_unstable = self._recently_unstable(frame_id)
        active_blocked = self._active_blocked(frame_id)
        if self._lockout_timed_out(frame_id) and self.config.stale_anchor_soft_mode:
            self._release_lockout()
            self._clear_drift_history()
            recently_unstable = self._recently_unstable(frame_id)
            active_blocked = self._active_blocked(frame_id)
            return DynamicCorridorGateScore(
                available=False,
                trusted_anchor_centerline=anchor,
                trusted_anchor_available=anchor.shape[0] >= 2,
                trusted_anchor_age=anchor_age,
                anchor_frozen=self.state.anchor_frozen,
                recently_unstable=recently_unstable,
                active_blocked=active_blocked,
                active_block_until_frame=self.state.active_block_until_frame,
                last_unstable_frame_id=self.state.last_unstable_frame_id,
                pending_switch_count=self.state.pending_switch_count,
                consecutive_safe_update_count=self.state.consecutive_safe_update_count,
            )
        predicted = self.predict_centerline(frame_id, image_shape)
        if predicted is None or predicted.shape[0] < 2:
            safety_reasons: list[str] = []
            if self.config.safety_gate_enabled and recently_unstable and self.config.require_corridor_when_recently_unstable:
                safety_reasons.append("corridor_unavailable_after_recent_instability")
            if self.config.safety_gate_enabled and active_blocked:
                safety_reasons.append("active_block_after_switch_or_drift")
            safety_reject = bool(safety_reasons)
            if safety_reject:
                self._mark_unstable(frame_id, safety_reasons)
            return DynamicCorridorGateScore(
                available=False,
                trusted_anchor_centerline=anchor,
                trusted_anchor_available=anchor.shape[0] >= 2,
                trusted_anchor_age=anchor_age,
                anchor_frozen=self.state.anchor_frozen,
                drift_lockout_active=self.state.drift_lockout_active,
                drift_lockout_direction=self.state.drift_lockout_direction,
                safe_reacquire_count=self.state.safe_reacquire_count,
                safety_gate_reject=safety_reject,
                safety_gate_reject_reasons=safety_reasons,
                recently_unstable=recently_unstable,
                active_blocked=active_blocked,
                active_block_until_frame=self.state.active_block_until_frame,
                last_unstable_frame_id=self.state.last_unstable_frame_id,
                pending_switch_count=self.state.pending_switch_count,
                consecutive_safe_update_count=self.state.consecutive_safe_update_count,
            )

        frame_age = anchor_age
        widths = self.build_corridor(predicted, frame_age, image_shape)
        candidate = _align_to_y(candidate_centerline, predicted[:, 1])
        if candidate.shape != predicted.shape or widths.shape[0] != predicted.shape[0]:
            return DynamicCorridorGateScore(
                available=True,
                predicted_centerline=predicted,
                trusted_anchor_centerline=anchor,
                corridor_widths=widths,
                trusted_anchor_available=anchor.shape[0] >= 2,
                trusted_anchor_age=frame_age,
                anchor_frozen=self.state.anchor_frozen,
                drift_lockout_active=self.state.drift_lockout_active,
                drift_lockout_direction=self.state.drift_lockout_direction,
                safe_reacquire_count=self.state.safe_reacquire_count,
                recently_unstable=recently_unstable,
                active_blocked=active_blocked,
                active_block_until_frame=self.state.active_block_until_frame,
                last_unstable_frame_id=self.state.last_unstable_frame_id,
                penalty=float(self.config.switch_penalty),
                reject_reasons=["dynamic_corridor_centerline_unavailable"],
                pending_switch_count=self.state.pending_switch_count,
                consecutive_safe_update_count=self.state.consecutive_safe_update_count,
            )

        image_h = max(1.0, float(image_shape[0] - 1))
        image_w = max(1.0, float(image_shape[1]))
        dx = np.abs(candidate[:, 0] - predicted[:, 0])
        inside = dx <= np.maximum(widths, 1.0)
        y_norm = predicted[:, 1] / image_h
        bottom_mask = y_norm >= 0.70
        violations_px = np.maximum(0.0, dx - widths)

        corridor_overlap = float(np.mean(inside)) if inside.size else 0.0
        bottom_corridor_overlap = float(np.mean(inside[bottom_mask])) if np.any(bottom_mask) else corridor_overlap
        mean_violation_norm = float(np.mean(violations_px) / image_w) if violations_px.size else 0.0
        bottom_violation_norm = (
            float(np.mean(violations_px[bottom_mask]) / image_w) if np.any(bottom_mask) else mean_violation_norm
        )
        bottom_jump_norm = float(abs(_bottom_x(candidate) - _bottom_x(predicted)) / image_w)
        anchor_aligned = _align_to_y(anchor, predicted[:, 1])
        offset_reference = anchor_aligned if anchor_aligned.shape == candidate.shape else predicted
        signed_dx = (candidate[:, 0] - offset_reference[:, 0]) / image_w
        bottom_offset_norm = float(np.mean(signed_dx[bottom_mask])) if np.any(bottom_mask) else float(np.mean(signed_dx))
        mean_offset_norm = float(np.mean(signed_dx))
        (
            cumulative_bottom_drift_norm,
            cumulative_mean_drift_norm,
            drift_direction_consistency,
            drift_suspected,
            drift_confirmed,
        ) = self._update_drift_history(bottom_offset_norm, mean_offset_norm)

        switch_suspected = bool(
            corridor_overlap < self.config.min_corridor_overlap
            or bottom_corridor_overlap < self.config.min_bottom_corridor_overlap
            or mean_violation_norm > self.config.max_mean_violation_norm
            or bottom_violation_norm > self.config.max_bottom_violation_norm
            or bottom_jump_norm > self.config.max_bottom_jump_norm
        )
        switch_confirmed = False
        reject_reasons: list[str] = []
        penalty = 0.0
        trusted_update_allowed = self._score_allows_trusted_update(
            corridor_overlap,
            bottom_corridor_overlap,
            mean_violation_norm,
            bottom_violation_norm,
            bottom_jump_norm,
            drift_suspected,
            drift_confirmed,
        )

        if switch_suspected:
            bottom_x_norm = float(_bottom_x(candidate) / image_w)
            mean_x_norm = float(np.mean(candidate[:, 0]) / image_w)
            if self._matches_pending_switch(bottom_x_norm, mean_x_norm):
                self.state.pending_switch_count += 1
            else:
                self.state.pending_switch_count = 1
                self.state.pending_switch_bottom_x_norm = bottom_x_norm
                self.state.pending_switch_mean_x_norm = mean_x_norm
            switch_confirmed = self.state.pending_switch_count >= int(self.config.switch_confirm_frames)
            if not switch_confirmed:
                reject_reasons.append("dynamic_corridor_switch_not_confirmed")
                penalty = float(self.config.switch_penalty)
        else:
            self.state.pending_switch_count = 0
            self.state.pending_switch_bottom_x_norm = None
            self.state.pending_switch_mean_x_norm = None
        if drift_suspected and not drift_confirmed:
            reject_reasons.append("cumulative_lateral_drift_suspected")
            penalty = max(penalty, float(self.config.switch_penalty))
            if self.config.freeze_anchor_on_suspected_drift:
                self.state.anchor_frozen = True
        if drift_confirmed and self.config.reject_on_confirmed_drift:
            reject_reasons.append("cumulative_lateral_drift_confirmed")
            penalty = max(penalty, float(self.config.switch_penalty))
        if drift_confirmed and self.config.drift_lockout_enabled:
            self._enter_lockout(frame_id, _drift_direction(cumulative_bottom_drift_norm, cumulative_mean_drift_norm))
        if switch_confirmed and self.config.confirmed_switch_enters_lockout:
            self._enter_lockout(frame_id, _drift_direction(bottom_offset_norm, mean_offset_norm))

        lockout_active = bool(self.state.drift_lockout_active)
        lockout_reject = False
        lockout_reasons: list[str] = []
        safe_reacquire_candidate = False
        if lockout_active:
            safe_reacquire_candidate = self._is_safe_reacquire(
                bottom_offset_norm,
                mean_offset_norm,
                corridor_overlap,
                bottom_corridor_overlap,
                drift_suspected,
                drift_confirmed,
            )
            same_direction = self._same_lockout_direction(bottom_offset_norm, mean_offset_norm)
            if safe_reacquire_candidate:
                self.state.safe_reacquire_count += 1
                if self.state.safe_reacquire_count >= int(self.config.safe_reacquire_confirm_frames):
                    self._release_lockout()
                    lockout_active = False
                    self.state.anchor_frozen = False
                else:
                    lockout_reject = True
                    lockout_reasons.append("safe_reacquire_wait")
            else:
                self.state.safe_reacquire_count = 0
                lockout_reject = True
                lockout_reasons.append("drift_lockout_active")
            if (
                lockout_active
                and self.config.reject_same_drift_direction_in_lockout
                and same_direction
            ):
                lockout_reject = True
                lockout_reasons.append("drift_lockout_same_direction")
            if lockout_reject:
                penalty = max(penalty, float(self.config.switch_penalty))
                reject_reasons.extend(lockout_reasons)
                trusted_update_allowed = False
        if self.config.block_trusted_update_in_uncertain and (
            drift_suspected
            or drift_confirmed
            or lockout_active
            or switch_suspected
            or switch_confirmed
        ):
            trusted_update_allowed = False
        active_blocked = self._active_blocked(frame_id)
        safety_reject, safety_reasons = self._score_safety_gate(
            frame_id=frame_id,
            trusted_anchor_available=anchor.shape[0] >= 2,
            trusted_update_allowed=trusted_update_allowed,
            switch_suspected=switch_suspected,
            switch_confirmed=switch_confirmed,
            drift_suspected=drift_suspected,
            drift_confirmed=drift_confirmed,
            lockout_reject=lockout_reject,
            active_blocked=active_blocked,
            safe_reacquire_candidate=safe_reacquire_candidate,
            bottom_offset_norm=bottom_offset_norm,
            mean_offset_norm=mean_offset_norm,
        )
        if safety_reject:
            penalty = max(penalty, float(self.config.switch_penalty))
            reject_reasons.extend(safety_reasons)
        if safety_reject or switch_suspected or drift_suspected or switch_confirmed or drift_confirmed:
            self._mark_unstable(frame_id, safety_reasons)
        recently_unstable = self._recently_unstable(frame_id)

        return DynamicCorridorGateScore(
            available=True,
            predicted_centerline=predicted,
            trusted_anchor_centerline=anchor,
            corridor_widths=widths,
            trusted_anchor_available=anchor.shape[0] >= 2,
            trusted_anchor_age=frame_age,
            anchor_frozen=self.state.anchor_frozen,
            trusted_update_allowed=trusted_update_allowed,
            corridor_overlap=corridor_overlap,
            bottom_corridor_overlap=bottom_corridor_overlap,
            mean_violation_norm=mean_violation_norm,
            bottom_violation_norm=bottom_violation_norm,
            bottom_jump_norm=bottom_jump_norm,
            bottom_offset_norm=bottom_offset_norm,
            mean_offset_norm=mean_offset_norm,
            cumulative_bottom_drift_norm=cumulative_bottom_drift_norm,
            cumulative_mean_drift_norm=cumulative_mean_drift_norm,
            drift_direction_consistency=drift_direction_consistency,
            drift_suspected=drift_suspected,
            drift_confirmed=drift_confirmed,
            drift_lockout_active=lockout_active,
            drift_lockout_direction=self.state.drift_lockout_direction,
            safe_reacquire_candidate=safe_reacquire_candidate,
            safe_reacquire_count=self.state.safe_reacquire_count,
            lockout_reject=lockout_reject,
            lockout_reject_reasons=list(dict.fromkeys(lockout_reasons)),
            switch_suspected=switch_suspected,
            switch_confirmed=switch_confirmed,
            pending_switch_count=self.state.pending_switch_count,
            consecutive_safe_update_count=self.state.consecutive_safe_update_count,
            safety_gate_reject=safety_reject,
            safety_gate_reject_reasons=list(dict.fromkeys(safety_reasons)),
            recently_unstable=recently_unstable,
            active_blocked=active_blocked,
            active_block_until_frame=self.state.active_block_until_frame,
            last_unstable_frame_id=self.state.last_unstable_frame_id,
            penalty=penalty,
            reject_reasons=list(dict.fromkeys(reject_reasons)),
        )

    def _trusted_update_allowed(self, score: DynamicCorridorGateScore | None) -> bool:
        if not self.config.trusted_update_enabled:
            return True
        if score is None or not score.available:
            return False
        if self.config.block_trusted_update_in_uncertain and (
            score.drift_suspected
            or score.drift_confirmed
            or score.drift_lockout_active
            or score.switch_suspected
            or score.switch_confirmed
        ):
            return False
        return bool(score.trusted_update_allowed)

    def _score_allows_trusted_update(
        self,
        corridor_overlap: float,
        bottom_corridor_overlap: float,
        mean_violation_norm: float,
        bottom_violation_norm: float,
        bottom_jump_norm: float,
        drift_suspected: bool,
        drift_confirmed: bool,
    ) -> bool:
        if not self.config.trusted_update_enabled:
            return True
        return bool(
            corridor_overlap >= self.config.trusted_update_min_overlap
            and bottom_corridor_overlap >= self.config.trusted_update_min_bottom_overlap
            and mean_violation_norm <= self.config.trusted_update_max_mean_violation_norm
            and bottom_violation_norm <= self.config.trusted_update_max_bottom_violation_norm
            and bottom_jump_norm <= self.config.trusted_update_max_bottom_jump_norm
            and not drift_suspected
            and not drift_confirmed
        )

    def _update_drift_history(self, bottom_offset_norm: float, mean_offset_norm: float) -> tuple[float, float, float, bool, bool]:
        if not self.config.drift_guard_enabled:
            return 0.0, 0.0, 0.0, False, False
        bottom = float(bottom_offset_norm)
        mean = float(mean_offset_norm)
        sign_value = mean if abs(mean) >= abs(bottom) else bottom
        sign = 1 if sign_value > 1e-4 else -1 if sign_value < -1e-4 else 0
        self.state.recent_bottom_offsets.append(bottom)
        self.state.recent_mean_offsets.append(mean)
        self.state.recent_drift_signs.append(sign)
        window = max(2, int(self.config.drift_window))
        self.state.recent_bottom_offsets = self.state.recent_bottom_offsets[-window:]
        self.state.recent_mean_offsets = self.state.recent_mean_offsets[-window:]
        self.state.recent_drift_signs = self.state.recent_drift_signs[-window:]
        cumulative_bottom = bottom - self.state.recent_bottom_offsets[0]
        cumulative_mean = mean - self.state.recent_mean_offsets[0]
        consistency = _direction_consistency(self.state.recent_drift_signs)
        enough_history = len(self.state.recent_bottom_offsets) >= max(3, min(window, 4))
        drift_suspected = bool(
            enough_history
            and (
                abs(cumulative_bottom) > self.config.max_cumulative_bottom_drift_norm
                or abs(cumulative_mean) > self.config.max_cumulative_mean_drift_norm
            )
            and consistency >= self.config.min_drift_direction_consistency
        )
        if drift_suspected:
            self.state.drift_suspect_count += 1
        else:
            self.state.drift_suspect_count = max(0, self.state.drift_suspect_count - 1)
            if abs(bottom) < self.config.trusted_update_max_bottom_jump_norm * 0.5 and abs(mean) < self.config.trusted_update_max_mean_violation_norm:
                self.state.drift_suspect_count = 0
        drift_confirmed = self.state.drift_suspect_count >= int(self.config.drift_confirm_frames)
        return cumulative_bottom, cumulative_mean, consistency, drift_suspected, drift_confirmed

    def _clear_drift_history(self) -> None:
        self.state.recent_bottom_offsets.clear()
        self.state.recent_mean_offsets.clear()
        self.state.recent_drift_signs.clear()
        self.state.drift_suspect_count = 0

    def _enter_lockout(self, frame_id: int, direction: int) -> None:
        self.state.drift_lockout_active = True
        self.state.drift_lockout_until_frame = int(frame_id) + int(self.config.drift_lockout_frames)
        self.state.drift_lockout_direction = int(direction)
        self.state.anchor_frozen = True
        self.state.safe_reacquire_count = 0
        self.state.active_block_until_frame = int(frame_id) + int(self.config.unstable_active_block_frames)
        self._clear_drift_history()

    def _release_lockout(self) -> None:
        self.state.drift_lockout_active = False
        self.state.drift_lockout_until_frame = None
        self.state.drift_lockout_direction = 0
        self.state.safe_reacquire_count = 0
        self.state.active_block_until_frame = None

    def _lockout_timed_out(self, frame_id: int) -> bool:
        return bool(
            self.state.drift_lockout_active
            and self.state.drift_lockout_until_frame is not None
            and int(frame_id) > int(self.state.drift_lockout_until_frame)
        )

    def _is_safe_reacquire(
        self,
        bottom_offset_norm: float,
        mean_offset_norm: float,
        corridor_overlap: float,
        bottom_corridor_overlap: float,
        drift_suspected: bool,
        drift_confirmed: bool,
    ) -> bool:
        return bool(
            abs(float(bottom_offset_norm)) <= self.config.safe_reacquire_max_bottom_offset_norm
            and abs(float(mean_offset_norm)) <= self.config.safe_reacquire_max_mean_offset_norm
            and corridor_overlap >= self.config.safe_reacquire_min_corridor_overlap
            and bottom_corridor_overlap >= self.config.safe_reacquire_min_bottom_overlap
            and not drift_suspected
            and not drift_confirmed
        )

    def _same_lockout_direction(self, bottom_offset_norm: float, mean_offset_norm: float) -> bool:
        direction = int(self.state.drift_lockout_direction)
        if direction == 0:
            return False
        offset = float(bottom_offset_norm) if abs(float(bottom_offset_norm)) >= abs(float(mean_offset_norm)) else float(mean_offset_norm)
        return bool(np.sign(offset) == direction and abs(offset) > self.config.lockout_direction_margin_norm)

    def _score_safety_gate(
        self,
        frame_id: int,
        trusted_anchor_available: bool,
        trusted_update_allowed: bool,
        switch_suspected: bool,
        switch_confirmed: bool,
        drift_suspected: bool,
        drift_confirmed: bool,
        lockout_reject: bool,
        active_blocked: bool,
        safe_reacquire_candidate: bool,
        bottom_offset_norm: float,
        mean_offset_norm: float,
    ) -> tuple[bool, list[str]]:
        if not self.config.safety_gate_enabled:
            return False, []
        reasons: list[str] = []
        bottom_abs = abs(float(bottom_offset_norm))
        mean_abs = abs(float(mean_offset_norm))
        if self.config.reject_large_absolute_offset and trusted_anchor_available:
            if bottom_abs > self.config.max_safe_bottom_offset_norm or mean_abs > self.config.max_safe_mean_offset_norm:
                reasons.append("large_absolute_offset_from_trusted_anchor")
        if self.config.reject_if_trusted_update_disallowed and not trusted_update_allowed:
            if (
                bottom_abs > self.config.trusted_disallowed_reject_bottom_offset_norm
                or mean_abs > self.config.trusted_disallowed_reject_mean_offset_norm
            ):
                reasons.append("trusted_update_disallowed_large_offset")
        if switch_confirmed and self.config.reject_confirmed_switch:
            reasons.append("confirmed_switch_rejected")
            if self.config.confirmed_switch_enters_lockout:
                self._enter_lockout(frame_id, _drift_direction(bottom_offset_norm, mean_offset_norm))
                active_blocked = True
        if drift_confirmed and self.config.reject_on_confirmed_drift:
            reasons.append("cumulative_lateral_drift_confirmed")
        if lockout_reject:
            reasons.append("lockout_reject")
        safe_reacquire_released = bool(
            safe_reacquire_candidate
            and self.state.safe_reacquire_count >= int(self.config.safe_reacquire_confirm_frames)
        )
        if active_blocked and not safe_reacquire_released:
            reasons.append("active_block_after_switch_or_drift")
        if switch_suspected or drift_suspected:
            self.state.active_block_until_frame = max(
                int(self.state.active_block_until_frame or frame_id),
                int(frame_id) + int(self.config.unstable_active_block_frames),
            )
        return bool(reasons), list(dict.fromkeys(reasons))

    def _recently_unstable(self, frame_id: int) -> bool:
        if not self.config.require_corridor_when_recently_unstable:
            return False
        last = self.state.last_unstable_frame_id
        return bool(last is not None and int(frame_id) - int(last) <= int(self.config.recent_unstable_window_frames))

    def _active_blocked(self, frame_id: int) -> bool:
        until = self.state.active_block_until_frame
        return bool(until is not None and int(frame_id) <= int(until))

    def _mark_unstable(self, frame_id: int, reasons: list[str] | None = None) -> None:
        self.state.last_unstable_frame_id = int(frame_id)
        self.state.last_safety_reject_reason = list(reasons or [])

    def _matches_pending_switch(self, bottom_x_norm: float, mean_x_norm: float) -> bool:
        if self.state.pending_switch_bottom_x_norm is None or self.state.pending_switch_mean_x_norm is None:
            return False
        threshold = float(self.config.pending_consistency_norm)
        return bool(
            abs(bottom_x_norm - self.state.pending_switch_bottom_x_norm) <= threshold
            and abs(mean_x_norm - self.state.pending_switch_mean_x_norm) <= threshold
        )


def _resample_centerline(centerline, num_anchors: int = 40) -> np.ndarray:
    points = _as_centerline(centerline)
    if points.shape[0] < 2:
        return np.empty((0, 2), dtype=np.float32)
    y_min = float(np.min(points[:, 1]))
    y_max = float(np.max(points[:, 1]))
    if not np.isfinite(y_min) or not np.isfinite(y_max) or y_max <= y_min:
        return np.empty((0, 2), dtype=np.float32)
    target_y = np.linspace(y_min, y_max, int(max(2, num_anchors)), dtype=np.float32)
    return _align_to_y(points, target_y)


def _align_to_y(centerline, target_y: np.ndarray) -> np.ndarray:
    points = _as_centerline(centerline)
    target = np.asarray(target_y, dtype=np.float32)
    if points.shape[0] < 2 or target.ndim != 1 or target.size < 2:
        return np.empty((0, 2), dtype=np.float32)
    unique_y = np.unique(points[:, 1])
    if unique_y.size < 2:
        return np.empty((0, 2), dtype=np.float32)
    xs = np.asarray([np.median(points[points[:, 1] == y, 0]) for y in unique_y], dtype=np.float32)
    aligned_x = np.interp(target, unique_y, xs).astype(np.float32)
    return np.column_stack([aligned_x, target]).astype(np.float32)


def _as_centerline(centerline) -> np.ndarray:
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
    pts = _as_centerline(points)
    if pts.shape[0] == 0:
        return float("nan")
    return float(pts[np.argmax(pts[:, 1]), 0])


def _direction_consistency(signs: list[int]) -> float:
    non_zero = [int(sign) for sign in signs if int(sign) != 0]
    if not non_zero:
        return 0.0
    positives = sum(1 for sign in non_zero if sign > 0)
    negatives = sum(1 for sign in non_zero if sign < 0)
    return float(max(positives, negatives) / max(1, len(non_zero)))


def _drift_direction(cumulative_bottom: float, cumulative_mean: float) -> int:
    value = float(cumulative_bottom) if abs(float(cumulative_bottom)) >= abs(float(cumulative_mean)) else float(cumulative_mean)
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0
