"""Swarm engagement planning utilities.

This module provides:
1. A pure target-order planner that minimizes deterministic breakthrough damage.
2. A runtime adapter that converts live detections into planner targets.

It orders camera target selection across simulated multi-drone scenes. `damage_weight`,
`engage` and `threat` are historical scoring terms of a camera-pointing study; there is no
physical effector.
"""

from __future__ import annotations

import logging
import math
import multiprocessing as mp
import time
from collections import Counter, deque
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Empty, Full
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from common.control import (
    AxisPair,
    ControlConfig,
    SwarmFeatureNormalizationConfig,
    SwarmEvalConfig,
    SwarmTimingConfig,
    angular_error_from_pixel_delta,
    pixel_delta,
)
from common.perception import (
    PerceptionSnapshotV2,
    TrackAssessmentV2,
)
from common.schemas import CamState
from common.threat_calc import (
    compute_breakthrough_time,
    compute_zone_feature_vector,
    estimate_time_to_engage,
    get_zone_id_for_distance,
)
try:
    from jetson.swarm_policy_model import THREAT_CLASS_NAMES, load_swarm_policy_checkpoint
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    THREAT_CLASS_NAMES = ("benign", "suspicious", "threatening")
    load_swarm_policy_checkpoint = None  # type: ignore[assignment]
try:
    from jetson.swarm_policy_trt import (
        SwarmPolicyTensorRTEngine,
        TensorRTRuntimeUnavailableError,
    )
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    SwarmPolicyTensorRTEngine = None  # type: ignore[assignment]
    TensorRTRuntimeUnavailableError = RuntimeError  # type: ignore[assignment]

from jetson.threat_intent import STEP_S, ThreatIntentModel, TrackObservation, WINDOW_S, track_features

_EPS = 1e-9
_LOG = logging.getLogger("jetson.swarm_planner")

__all__ = [
    "PlannerTarget",
    "PlannerCandidateResult",
    "PlannerDecision",
    "PlannerFrameObservation",
    "PlannerObservationResult",
    "PlannerSnapshotResult",
    "PlannerTrackObservation",
    "SwarmPlannerSettings",
    "evaluate_swarm_targets",
    "advance_planner_state",
    "SwarmPlannerRuntime",
]


@dataclass(frozen=True)
class SwarmPlannerSettings:
    """Numeric planner settings detached from the full control config."""

    yaw_rate_limit_rad_s: float
    pitch_rate_limit_rad_s: float
    yaw_accel_limit_rad_s2: float
    pitch_accel_limit_rad_s2: float
    max_engage_distance_m: Optional[float]
    exact_search_limit: int
    beam_width: int
    switch_absolute_damage_gain: float
    switch_relative_improvement: float
    timing: SwarmTimingConfig

    @classmethod
    def from_control_config(cls, config: ControlConfig) -> "SwarmPlannerSettings":
        swarm_cfg = config.swarm_eval
        return cls(
            yaw_rate_limit_rad_s=abs(float(config.rate_limits.yaw)),
            pitch_rate_limit_rad_s=abs(float(config.rate_limits.pitch)),
            yaw_accel_limit_rad_s2=abs(float(config.accel_limits.yaw)),
            pitch_accel_limit_rad_s2=abs(float(config.accel_limits.pitch)),
            max_engage_distance_m=swarm_cfg.max_engage_distance_m,
            exact_search_limit=int(swarm_cfg.exact_search_limit),
            beam_width=int(swarm_cfg.beam_width),
            switch_absolute_damage_gain=float(swarm_cfg.switch_absolute_damage_gain),
            switch_relative_improvement=float(swarm_cfg.switch_relative_improvement),
            timing=swarm_cfg.timing,
        )


@dataclass(frozen=True)
class PlannerTarget:
    """Planner-facing target state for one candidate hostile."""

    target_id: int
    box_index: int
    cls: str
    confidence: float
    damage_weight: float
    distance_m: float
    radial_closing_speed_m_s: float
    yaw_error_rad: float
    pitch_error_rad: float
    bbox_area_norm: float
    track_observations: int
    track_age_s: float = 0.0
    confidence_mean_recent: Optional[float] = None
    confidence_min_recent: Optional[float] = None
    closing_speed_mean_recent_m_s: Optional[float] = None
    closing_speed_std_recent_m_s: float = 0.0
    range_source: Optional[str] = None
    threat_level: Optional[str] = None
    tracker_mode: Optional[str] = None
    predictive_only: bool = False

    def breakthrough_time_s(self) -> float:
        return compute_breakthrough_time(self.distance_m, self.radial_closing_speed_m_s)


@dataclass(frozen=True)
class PlannerCandidateResult:
    """Evaluation result for selecting one target next."""

    target_id: int
    box_index: int
    expected_total_damage: float
    order: Tuple[int, ...]
    breakthrough_time_s: float
    time_to_engage_s: float
    damage_weight: float
    engageable_now: bool
    within_engage_distance: bool = True


# When no candidate can be engaged before breakthrough, still engage the one
# with the best remaining margin: an attempt costs nothing, idling guarantees
# the breach. Keep the previous target unless another beats it by this much.
_LAST_CHANCE_SWITCH_MARGIN_S = 0.1
# A vanished selected track is continued by the track nearest its last image
# position within this radius and age.
_CARRY_OVER_RADIUS_PX = 80.0
_CARRY_OVER_MAX_AGE_S = 0.5


@dataclass(frozen=True)
class PlannerDecision:
    """Chosen target plus full candidate diagnostics."""

    chosen_target_id: Optional[int]
    chosen_box_index: Optional[int]
    expected_total_damage: float
    candidate_results: Tuple[PlannerCandidateResult, ...]


@dataclass(frozen=True)
class PlannerTrackObservation:
    """Immutable planner input for one tracked normalized object."""

    track_id: int
    x: float
    y: float
    w: float
    h: float
    class_id: str
    confidence: float
    missed_frames: int = 0
    distance_m: Optional[float] = None
    distance_src: Optional[str] = None
    threat_level: Optional[str] = None
    damage_weight: Optional[float] = None


@dataclass(frozen=True)
class PlannerFrameObservation:
    """Immutable frame geometry and ordered tracks consumed by the planner."""

    frame_id: int
    width: int
    height: int
    tracks: Tuple[PlannerTrackObservation, ...]
    tracker_mode: Optional[str] = None


@dataclass(frozen=True)
class PlannerObservationResult:
    """Immutable decision and per-track diagnostics from one planner update."""

    decision: PlannerDecision
    assessments: Tuple[TrackAssessmentV2, ...]


@dataclass(frozen=True)
class PlannerSnapshotResult:
    """Immutable planner output for a V2 perception snapshot."""

    decision: PlannerDecision
    selected_track_id: Optional[int]
    assessments: Tuple[TrackAssessmentV2, ...]


_ASSESSMENT_FIELDS = (
    "distance_m",
    "distance_src",
    "threat_level",
    "threat_confidence",
    "threat_score_benign",
    "threat_score_suspicious",
    "threat_score_threatening",
    "priority_score",
    "engagement_rank",
    "breakthrough_time_s",
    "time_to_engage_s",
    "damage_weight",
    "engageable_now",
    "expected_damage_if_ignored",
    "expected_total_damage_if_selected",
)


@dataclass
class _PlannerWorkingBox:
    """Private mutable state used by the existing planner implementation."""

    x: float
    y: float
    w: float
    h: float
    cls: str
    conf: float
    track_id: Optional[int]
    missed_frames: int = 0
    distance_m: Optional[float] = None
    distance_src: Optional[str] = None
    threat_level: Optional[str] = None
    threat_confidence: Optional[float] = None
    threat_score_benign: Optional[float] = None
    threat_score_suspicious: Optional[float] = None
    threat_score_threatening: Optional[float] = None
    priority_score: Optional[float] = None
    engagement_rank: Optional[int] = None
    breakthrough_time_s: Optional[float] = None
    time_to_engage_s: Optional[float] = None
    damage_weight: Optional[float] = None
    engageable_now: Optional[bool] = None
    expected_damage_if_ignored: Optional[float] = None
    expected_total_damage_if_selected: Optional[float] = None


@dataclass
class _PlannerWorkingFrame:
    img_w: int
    img_h: int
    boxes: List[_PlannerWorkingBox]
    tracker_mode: Optional[str]
    swarm_expected_total_damage: Optional[float] = None


@dataclass(frozen=True)
class _PlanningState:
    targets: Tuple[PlannerTarget, ...]
    current_yaw_rate_rad_s: float = 0.0
    current_pitch_rate_rad_s: float = 0.0


@dataclass
class _RuntimeTrackState:
    """Minimal per-track history for live breakthrough estimates."""

    last_seen_time_s: float
    last_center_uv: Tuple[float, float]
    last_distance_m: Optional[float]
    consecutive_hits: int = 1
    track_age_s: float = 0.0
    radial_closing_speed_m_s: float = 0.0
    closing_speed_sum: float = 0.0
    closing_speed_sq_sum: float = 0.0
    closing_speed_count: int = 0
    confidence_sum: float = 0.0
    confidence_count: int = 0
    confidence_min: float = 1.0
    # Recent (time_s, range_m) samples for the closing-speed fit.
    range_samples: Tuple[Tuple[float, float], ...] = ()


# Closing speed is the least-squares slope of range over this window: a
# one-step difference of known-size range (+-10-20% noise) read several m/s
# at 2-3 m and made close drones look impossible to engage.
_CLOSING_WINDOW_S = 1.0
_CLOSING_MIN_SPAN_S = 0.25
_CLOSING_MIN_SAMPLES = 3


def _closing_speed_from_samples(samples: Sequence[Tuple[float, float]]) -> Optional[float]:
    """Closing speed (m/s, >= 0) from a range history; None if too short."""
    if len(samples) < _CLOSING_MIN_SAMPLES or samples[-1][0] - samples[0][0] < _CLOSING_MIN_SPAN_S:
        return None
    times = np.array([t for t, _ in samples], dtype=np.float64)
    ranges = np.array([r for _, r in samples], dtype=np.float64)
    times -= times.mean()
    slope = float(np.dot(times, ranges - ranges.mean()) / max(float(np.dot(times, times)), _EPS))
    return max(0.0, -slope)


@dataclass(frozen=True)
class _AsyncInferenceRequest:
    request_id: int
    target_ids: Tuple[int, ...]
    previous_target_id: Optional[int]
    target_features: np.ndarray
    global_features: np.ndarray
    target_mask: np.ndarray


@dataclass(frozen=True)
class _AsyncInferenceResult:
    request_id: int
    completed_at_s: float
    target_ids: Tuple[int, ...]
    previous_target_id: Optional[int]
    chosen_target_id: int
    policy_logits: np.ndarray
    value_predictions: Optional[np.ndarray]
    class_predictions: Dict[int, Tuple[str, float, np.ndarray]]


def _decode_class_predictions_from_probs_static(
    target_ids: Sequence[int],
    class_probs: np.ndarray,
) -> Dict[int, Tuple[str, float, np.ndarray]]:
    predictions: Dict[int, Tuple[str, float, np.ndarray]] = {}
    if class_probs.ndim != 3 or class_probs.shape[0] == 0:
        return predictions
    for index, target_id in enumerate(target_ids):
        probs = class_probs[0, index]
        class_id = int(np.argmax(probs))
        if class_id >= len(THREAT_CLASS_NAMES):
            continue
        predictions[int(target_id)] = (
            str(THREAT_CLASS_NAMES[class_id]),
            float(probs[class_id]),
            probs.astype(np.float32, copy=False),
        )
    return predictions


def _decode_class_predictions_static(
    target_ids: Sequence[int],
    class_logits: np.ndarray,
) -> Dict[int, Tuple[str, float, np.ndarray]]:
    shifted = class_logits - np.max(class_logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    class_probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    return _decode_class_predictions_from_probs_static(target_ids, class_probs)


def _learned_inference_worker_main(
    model_path: str,
    backend: str,
    request_queue: "mp.Queue[object]",
    result_queue: "mp.Queue[object]",
) -> None:
    try:
        if backend == "tensorrt":
            if SwarmPolicyTensorRTEngine is None:
                raise TensorRTRuntimeUnavailableError(
                    "TensorRT runtime module is unavailable"
                )
            runtime = SwarmPolicyTensorRTEngine(model_path)
            result_queue.put(
                {
                    "type": "ready",
                    "max_targets": int(runtime.max_targets),
                    "target_feature_size": int(runtime.target_feature_size),
                    "global_feature_size": int(runtime.global_feature_size),
                }
            )
            while True:
                request = request_queue.get()
                if request is None:
                    return
                outputs = runtime.predict(
                    request["target_features"],
                    request["global_features"],
                    request["target_mask"],
                )
                logits = outputs[runtime.policy_output_name]
                value_predictions = None
                if runtime.supports_value_head and runtime._value_output_name is not None:
                    value_predictions = outputs.get(runtime._value_output_name)
                class_predictions: Dict[int, Tuple[str, float, np.ndarray]] = {}
                if (
                    runtime.threat_class_output_name is not None
                    and runtime.threat_class_output_name in outputs
                ):
                    class_predictions = _decode_class_predictions_static(
                        request["target_ids"],
                        outputs[runtime.threat_class_output_name],
                    )
                result_queue.put(
                    {
                        "type": "result",
                        "request_id": int(request["request_id"]),
                        "target_ids": tuple(int(target_id) for target_id in request["target_ids"]),
                        "previous_target_id": request.get("previous_target_id"),
                        "chosen_target_id": int(request["target_ids"][int(np.argmax(logits[0]))]),
                        "policy_logits": logits[0].astype(np.float32, copy=False),
                        "value_predictions": (
                            value_predictions[0].astype(np.float32, copy=False)
                            if value_predictions is not None
                            else None
                        ),
                        "class_predictions": class_predictions,
                        "completed_at_s": float(time.monotonic()),
                    }
                )
        else:
            if load_swarm_policy_checkpoint is None:
                raise RuntimeError("Torch runtime is unavailable for swarm learned model")
            selector, metadata = load_swarm_policy_checkpoint(Path(model_path))
            result_queue.put(
                {
                    "type": "ready",
                    "max_targets": int(
                        metadata.get("max_targets_tensor", metadata.get("max_targets", 8))
                    ),
                    "target_feature_size": int(metadata["target_feature_size"]),
                    "global_feature_size": int(metadata["global_feature_size"]),
                }
            )
            while True:
                request = request_queue.get()
                if request is None:
                    return
                logits, value_predictions, class_probs = selector.predict_outputs_numpy(
                    request["target_features"],
                    request["global_features"],
                    request["target_mask"],
                )
                class_predictions = {}
                if class_probs is not None:
                    class_predictions = _decode_class_predictions_from_probs_static(
                        request["target_ids"],
                        class_probs,
                    )
                result_queue.put(
                    {
                        "type": "result",
                        "request_id": int(request["request_id"]),
                        "target_ids": tuple(int(target_id) for target_id in request["target_ids"]),
                        "previous_target_id": request.get("previous_target_id"),
                        "chosen_target_id": int(request["target_ids"][int(np.argmax(logits[0]))]),
                        "policy_logits": logits[0].astype(np.float32, copy=False),
                        "value_predictions": value_predictions[0].astype(np.float32, copy=False),
                        "class_predictions": class_predictions,
                        "completed_at_s": float(time.monotonic()),
                    }
                )
    except Exception as exc:
        try:
            result_queue.put({"type": "error", "message": str(exc)})
        except Exception:
            pass


def evaluate_swarm_targets(
    targets: Sequence[PlannerTarget],
    settings: SwarmPlannerSettings,
    *,
    previous_target_id: Optional[int] = None,
    current_yaw_rate_rad_s: float = 0.0,
    current_pitch_rate_rad_s: float = 0.0,
) -> PlannerDecision:
    """Evaluate all candidates and choose the next target with hysteresis."""
    if not targets:
        return PlannerDecision(
            chosen_target_id=None,
            chosen_box_index=None,
            expected_total_damage=0.0,
            candidate_results=tuple(),
        )

    state = _PlanningState(
        targets=tuple(targets),
        current_yaw_rate_rad_s=float(current_yaw_rate_rad_s),
        current_pitch_rate_rad_s=float(current_pitch_rate_rad_s),
    )
    candidate_results: List[PlannerCandidateResult] = []
    for target in state.targets:
        time_to_engage_s = _estimate_target_time_to_engage(target, state, settings)
        immediate_damage, next_state = _simulate_action(state, target.target_id, settings)
        future_damage, future_order = _evaluate_best_order(next_state, settings)
        total_damage = immediate_damage + future_damage
        within_engage_distance = _target_within_engage_distance(target, settings)
        candidate_results.append(
            PlannerCandidateResult(
                target_id=target.target_id,
                box_index=target.box_index,
                expected_total_damage=total_damage,
                order=(target.target_id,) + future_order,
                breakthrough_time_s=target.breakthrough_time_s(),
                time_to_engage_s=time_to_engage_s,
                damage_weight=target.damage_weight,
                engageable_now=within_engage_distance
                and target.breakthrough_time_s() > time_to_engage_s,
                within_engage_distance=within_engage_distance,
            )
        )

    candidate_results.sort(
        key=lambda item: (
            not item.engageable_now,
            item.expected_total_damage,
            item.breakthrough_time_s,
            item.time_to_engage_s,
            -item.damage_weight,
            item.target_id,
        )
    )
    chosen = _apply_hysteresis(candidate_results, previous_target_id, settings)
    if chosen is None:
        return PlannerDecision(
            chosen_target_id=None,
            chosen_box_index=None,
            expected_total_damage=candidate_results[0].expected_total_damage,
            candidate_results=tuple(candidate_results),
        )
    return PlannerDecision(
        chosen_target_id=chosen.target_id,
        chosen_box_index=chosen.box_index,
        expected_total_damage=chosen.expected_total_damage,
        candidate_results=tuple(candidate_results),
    )


def advance_planner_state(
    targets: Sequence[PlannerTarget],
    settings: SwarmPlannerSettings,
    *,
    target_id: int,
    current_yaw_rate_rad_s: float = 0.0,
    current_pitch_rate_rad_s: float = 0.0,
) -> Tuple[float, float, Tuple[PlannerTarget, ...]]:
    """Advance one planner step by engaging the requested target."""
    state = _PlanningState(
        targets=tuple(targets),
        current_yaw_rate_rad_s=float(current_yaw_rate_rad_s),
        current_pitch_rate_rad_s=float(current_pitch_rate_rad_s),
    )
    chosen = next(target for target in state.targets if target.target_id == target_id)
    elapsed_s = _estimate_target_time_to_engage(chosen, state, settings)
    immediate_damage, next_state = _simulate_action(state, target_id, settings)
    return elapsed_s, immediate_damage, next_state.targets


def _apply_hysteresis(
    results: Sequence[PlannerCandidateResult],
    previous_target_id: Optional[int],
    settings: SwarmPlannerSettings,
) -> Optional[PlannerCandidateResult]:
    engageable_results = [item for item in results if item.engageable_now]
    if not engageable_results:
        return _last_chance(results, previous_target_id)

    best = engageable_results[0]
    if previous_target_id is None:
        return best

    previous = next((item for item in results if item.target_id == previous_target_id), None)
    if previous is None:
        return best
    if previous.target_id == best.target_id:
        return previous
    if not previous.engageable_now:
        return best

    improvement = previous.expected_total_damage - best.expected_total_damage
    relative = improvement / max(previous.expected_total_damage, _EPS)
    if (
        improvement >= settings.switch_absolute_damage_gain
        or relative >= settings.switch_relative_improvement
    ):
        return best
    return previous


def _last_chance(
    results: Sequence[PlannerCandidateResult],
    previous_target_id: Optional[int],
) -> Optional[PlannerCandidateResult]:
    """Best in-range candidate when none can be engaged in time."""
    in_range = [item for item in results if item.within_engage_distance]
    if not in_range:
        return None

    def margin(item: PlannerCandidateResult) -> float:
        return item.breakthrough_time_s - item.time_to_engage_s

    best = max(in_range, key=lambda item: (margin(item), -item.target_id))
    previous = next((item for item in in_range if item.target_id == previous_target_id), None)
    if previous is not None and margin(previous) >= margin(best) - _LAST_CHANCE_SWITCH_MARGIN_S:
        return previous
    return best


def _target_within_engage_distance(
    target: PlannerTarget,
    settings: SwarmPlannerSettings,
) -> bool:
    if settings.max_engage_distance_m is None:
        return True
    return math.isfinite(target.distance_m) and target.distance_m <= settings.max_engage_distance_m


def _evaluate_best_order(
    state: _PlanningState,
    settings: SwarmPlannerSettings,
) -> Tuple[float, Tuple[int, ...]]:
    if not state.targets:
        return 0.0, tuple()
    if len(state.targets) <= settings.exact_search_limit:
        return _evaluate_best_order_exact(state, settings)
    return _evaluate_best_order_beam(state, settings)


def _evaluate_best_order_exact(
    state: _PlanningState,
    settings: SwarmPlannerSettings,
) -> Tuple[float, Tuple[int, ...]]:
    if not state.targets:
        return 0.0, tuple()

    best_damage = math.inf
    best_order: Tuple[int, ...] = tuple()
    for target in state.targets:
        immediate_damage, next_state = _simulate_action(state, target.target_id, settings)
        future_damage, future_order = _evaluate_best_order_exact(next_state, settings)
        total_damage = immediate_damage + future_damage
        order = (target.target_id,) + future_order
        if _is_order_better(total_damage, order, best_damage, best_order):
            best_damage = total_damage
            best_order = order
    return best_damage, best_order


def _evaluate_best_order_beam(
    state: _PlanningState,
    settings: SwarmPlannerSettings,
) -> Tuple[float, Tuple[int, ...]]:
    partials: List[Tuple[float, Tuple[int, ...], _PlanningState]] = [(0.0, tuple(), state)]
    for _ in range(len(state.targets)):
        expanded: List[Tuple[float, float, Tuple[int, ...], _PlanningState]] = []
        for damage_so_far, order_so_far, partial_state in partials:
            if not partial_state.targets:
                expanded.append((damage_so_far, damage_so_far, order_so_far, partial_state))
                continue
            for target in partial_state.targets:
                immediate_damage, next_state = _simulate_action(
                    partial_state, target.target_id, settings
                )
                next_damage = damage_so_far + immediate_damage
                greedy_tail_damage, _ = _greedy_rollout(next_state, settings)
                expanded.append(
                    (
                        next_damage + greedy_tail_damage,
                        next_damage,
                        order_so_far + (target.target_id,),
                        next_state,
                    )
                )
        expanded.sort(key=lambda item: (item[0], item[1], item[2]))
        partials = [(actual_damage, order, partial_state) for _, actual_damage, order, partial_state in expanded[: settings.beam_width]]

    best_damage = math.inf
    best_order: Tuple[int, ...] = tuple()
    for damage_so_far, order_so_far, partial_state in partials:
        completion_damage, completion_order = _greedy_rollout(partial_state, settings)
        total_damage = damage_so_far + completion_damage
        order = order_so_far + completion_order
        if _is_order_better(total_damage, order, best_damage, best_order):
            best_damage = total_damage
            best_order = order
    return best_damage, best_order


def _greedy_rollout(
    state: _PlanningState,
    settings: SwarmPlannerSettings,
) -> Tuple[float, Tuple[int, ...]]:
    if not state.targets:
        return 0.0, tuple()

    total_damage = 0.0
    order: List[int] = []
    working_state = state
    while working_state.targets:
        ranked = sorted(
            working_state.targets,
            key=lambda target: (
                _immediate_action_damage(working_state, target, settings),
                target.breakthrough_time_s(),
                _estimate_target_time_to_engage(target, working_state, settings),
                -target.damage_weight,
                target.target_id,
            ),
        )
        chosen = ranked[0]
        immediate_damage, working_state = _simulate_action(
            working_state, chosen.target_id, settings
        )
        total_damage += immediate_damage
        order.append(chosen.target_id)
    return total_damage, tuple(order)


def _immediate_action_damage(
    state: _PlanningState,
    target: PlannerTarget,
    settings: SwarmPlannerSettings,
) -> float:
    immediate_damage, _ = _simulate_action(state, target.target_id, settings)
    return immediate_damage


def _estimate_target_time_to_engage(
    target: PlannerTarget,
    state: _PlanningState,
    settings: SwarmPlannerSettings,
) -> float:
    timing = settings.timing
    return estimate_time_to_engage(
        distance_m=target.distance_m,
        yaw_error_rad=target.yaw_error_rad,
        pitch_error_rad=target.pitch_error_rad,
        yaw_rate_limit_rad_s=settings.yaw_rate_limit_rad_s,
        pitch_rate_limit_rad_s=settings.pitch_rate_limit_rad_s,
        yaw_accel_limit_rad_s2=settings.yaw_accel_limit_rad_s2,
        pitch_accel_limit_rad_s2=settings.pitch_accel_limit_rad_s2,
        current_yaw_rate_rad_s=state.current_yaw_rate_rad_s,
        current_pitch_rate_rad_s=state.current_pitch_rate_rad_s,
        tracker_mode=target.tracker_mode,
        confidence=target.confidence,
        track_observations=target.track_observations,
        range_source=target.range_source,
        predictive_only=target.predictive_only,
        base_track_lock_s=timing.base_track_lock_s,
        search_track_lock_s=timing.search_track_lock_s,
        recover_track_lock_s=timing.recover_track_lock_s,
        low_conf_threshold=timing.low_conf_threshold,
        low_conf_penalty_s=timing.low_conf_penalty_s,
        min_track_observations=timing.min_track_observations,
        low_continuity_penalty_s=timing.low_continuity_penalty_s,
        missing_range_penalty_s=timing.missing_range_penalty_s,
        predictive_penalty_s=timing.predictive_penalty_s,
        effect_time_s=timing.effect_time_s,
        effect_distance_scale_s_per_m=timing.effect_distance_scale_s_per_m,
        confirm_time_s=timing.confirm_time_s,
        confirm_distance_scale_s_per_m=timing.confirm_distance_scale_s_per_m,
        settle_margin_s=timing.settle_margin_s,
    )


def _simulate_action(
    state: _PlanningState,
    target_id: int,
    settings: SwarmPlannerSettings,
) -> Tuple[float, _PlanningState]:
    chosen = next(target for target in state.targets if target.target_id == target_id)
    elapsed_s = _estimate_target_time_to_engage(chosen, state, settings)

    damage = 0.0
    survivors: List[PlannerTarget] = []
    for target in state.targets:
        breakthrough_time_s = target.breakthrough_time_s()
        if breakthrough_time_s <= elapsed_s + _EPS:
            damage += target.damage_weight
            continue
        if target.target_id == chosen.target_id:
            continue
        survivors.append(
            PlannerTarget(
                target_id=target.target_id,
                box_index=target.box_index,
                cls=target.cls,
                confidence=target.confidence,
                damage_weight=target.damage_weight,
                distance_m=max(
                    0.0,
                    target.distance_m - target.radial_closing_speed_m_s * elapsed_s,
                ),
                radial_closing_speed_m_s=target.radial_closing_speed_m_s,
                yaw_error_rad=target.yaw_error_rad - chosen.yaw_error_rad,
                pitch_error_rad=target.pitch_error_rad - chosen.pitch_error_rad,
                bbox_area_norm=target.bbox_area_norm,
                track_observations=target.track_observations,
                track_age_s=target.track_age_s + elapsed_s,
                confidence_mean_recent=target.confidence_mean_recent,
                confidence_min_recent=target.confidence_min_recent,
                closing_speed_mean_recent_m_s=target.closing_speed_mean_recent_m_s,
                closing_speed_std_recent_m_s=target.closing_speed_std_recent_m_s,
                range_source=target.range_source,
                threat_level=target.threat_level,
                tracker_mode=target.tracker_mode,
                predictive_only=target.predictive_only,
            )
        )

    return damage, _PlanningState(tuple(survivors), 0.0, 0.0)


def _is_order_better(
    total_damage: float,
    order: Tuple[int, ...],
    best_damage: float,
    best_order: Tuple[int, ...],
) -> bool:
    if total_damage + _EPS < best_damage:
        return True
    if abs(total_damage - best_damage) <= _EPS and (not best_order or order < best_order):
        return True
    return False


class SelectionCommitment:
    """Temporal hysteresis after either learned or rules-based proposal.

    Holds only a currently eligible observed candidate; absence releases it at
    once. An imminent, materially larger preventable loss can interrupt dwell.
    This never changes track freshness or the controller's loss/age watchdogs.
    """
    def __init__(self):
        self.target_id = None
        self.since_s = -math.inf
        self.challenger_id = None
        self.challenger_since_s = -math.inf
        self.rank_order = ()
        self.rank_proposal = ()
        self.rank_since_s = -math.inf
        self.stats = {"held_dwell":0,"held_confirmation":0,"urgent_switch":0,"switch":0}

    def apply(self, decision, *, previous_target_id, now_s, min_dwell_s, confirm_s):
        by_id = {r.target_id:r for r in decision.candidate_results}
        chosen = by_id.get(decision.chosen_target_id)
        previous = by_id.get(previous_target_id)
        # Preserve dwell across the existing short spatial ID carry-over.
        if previous is not None and self.target_id != previous_target_id:
            if self.target_id is None:self.since_s = now_s
            self.target_id = previous_target_id
        if chosen is None:
            self.challenger_id = None
            return decision
        if previous is not None and previous.within_engage_distance and chosen.target_id != previous.target_id:
            if self.challenger_id != chosen.target_id:
                self.challenger_id, self.challenger_since_s = chosen.target_id, now_s
            remaining = max(0., min_dwell_s - (now_s-self.since_s))
            gain = previous.expected_total_damage - chosen.expected_total_damage
            urgent = (chosen.engageable_now and math.isfinite(chosen.breakthrough_time_s)
                and chosen.breakthrough_time_s <= chosen.time_to_engage_s + max(remaining,confirm_s)
                and previous.breakthrough_time_s > chosen.breakthrough_time_s + min_dwell_s
                and gain >= max(1., previous.damage_weight*.5))
            if urgent:self.stats['urgent_switch'] += 1
            if not urgent and (remaining > _EPS or now_s-self.challenger_since_s+_EPS < confirm_s):
                self.stats['held_dwell' if remaining > _EPS else 'held_confirmation'] += 1
                chosen = previous
        else:
            self.challenger_id = None
        if chosen.target_id != self.target_id:
            if self.target_id is not None:self.stats['switch'] += 1
            self.target_id, self.since_s = chosen.target_id, now_s
            self.challenger_id = None
        # Display engagement order: committed target is R1, remaining raw order
        # must persist for the same confirmation interval. Scores remain raw.
        proposed = tuple(r.target_id for r in decision.candidate_results if r.target_id != chosen.target_id)
        if proposed != self.rank_proposal:
            self.rank_proposal, self.rank_since_s = proposed, now_s
        remaining_ids = set(proposed)
        if now_s-self.rank_since_s+_EPS >= confirm_s:
            tail = proposed
        else:
            tail = tuple(i for i in self.rank_order if i in remaining_ids)
            tail += tuple(i for i in proposed if i not in tail)
        self.rank_order = (chosen.target_id,)+tail
        return replace(decision,chosen_target_id=chosen.target_id,chosen_box_index=chosen.box_index,
            expected_total_damage=chosen.expected_total_damage,
            candidate_results=tuple(by_id[i] for i in self.rank_order))


class SwarmPlannerRuntime:
    """Live runtime adapter that annotates boxes and chooses one target."""

    # Flight-intent model state (set up in __init__; defaults keep partially
    # constructed runtimes and source resets safe).
    _intent_model: Optional[ThreatIntentModel] = None
    _intent_history: Dict[int, list] = {}
    latest_intent: Dict[int, np.ndarray] = {}

    def __init__(self, control_config: ControlConfig):
        self._control_config = control_config
        self._swarm_config: SwarmEvalConfig = control_config.swarm_eval
        self._settings = SwarmPlannerSettings.from_control_config(control_config)
        self._track_history: Dict[int, _RuntimeTrackState] = {}
        # (target id, image centre, time) of the last choice, to keep the same
        # drone selected when the tracker re-identifies it.
        self._last_choice: Optional[Tuple[int, Tuple[float, float], float]] = None
        self._commitment = SelectionCommitment()
        self._learned_selector = None
        self._learned_tensorrt = None
        self._latest_model_class_predictions: Dict[int, Tuple[str, float, np.ndarray]] = {}
        self._learned_max_targets = int(self._swarm_config.learned_model.max_targets_tensor)
        self._learned_target_feature_size = 10
        self._learned_global_feature_size = 4
        self._learned_normalization = self._swarm_config.learned_model.normalization
        self._learned_model_path: Optional[str] = None
        self._learned_backend: Optional[str] = None
        self._async_enabled = bool(self._swarm_config.learned_model.async_worker)
        max_update_rate_hz = self._swarm_config.learned_model.max_update_rate_hz
        self._learned_min_update_period_s = (
            0.0 if max_update_rate_hz in (None, 0.0) else 1.0 / float(max_update_rate_hz)
        )
        self._last_learned_request_started_s = -math.inf
        self._async_max_result_age_s = (
            float(self._swarm_config.learned_model.max_result_age_ms) / 1000.0
        )
        self._async_latest_result: Optional[_AsyncInferenceResult] = None
        self._sync_latest_result: Optional[_AsyncInferenceResult] = None
        self._async_request_counter = 0
        self._async_mp_context = mp.get_context("spawn")
        self._async_request_queue: Optional["mp.Queue[object]"] = None
        self._async_result_queue: Optional["mp.Queue[object]"] = None
        self._async_worker_process: Optional[mp.Process] = None
        self._load_learned_model()
        self._start_async_worker_if_needed()
        # System 1 flight-intent model: escalation / prioritisation only.
        self._intent_model: Optional[ThreatIntentModel] = None
        # track -> [first seen s, observation deque, last inference s]
        self._intent_history: Dict[int, list] = {}
        self.latest_intent: Dict[int, np.ndarray] = {}
        self.intent_stats: Counter = Counter()
        intent_cfg = self._swarm_config.intent_model
        if intent_cfg.enabled:
            path = Path(intent_cfg.model_path).expanduser()
            if not path.is_absolute():
                path = Path(__file__).resolve().parents[1] / path
            self._intent_model = ThreatIntentModel.load(path)

    @property
    def enabled(self) -> bool:
        return bool(self._swarm_config.enabled)

    def reconfigure(self, control_config: ControlConfig) -> None:
        """Selection/timing changes only; model lifecycle keys require restart."""
        settings = SwarmPlannerSettings.from_control_config(control_config)
        self._control_config = control_config
        self._swarm_config = control_config.swarm_eval
        self._settings = settings

    def reset_source_history(self) -> None:
        """Retire scene evidence while preserving loaded model/worker handles."""
        self._track_history.clear()
        self._intent_history={};self.latest_intent={}
        self._last_choice=None
        self._commitment = SelectionCommitment()
        self._latest_model_class_predictions.clear()
        self._async_latest_result=self._sync_latest_result=None
        self._last_learned_request_started_s=-math.inf
        # Async requests already executing are not cancellable. Their IDs stay
        # monotonic, so no completion from before this boundary can be reused
        # even if NvDCF assigns the same numeric target IDs in the new source.
        self._minimum_source_request_id=self._async_request_counter+1

    def set_excluded_target_classes(self, classes) -> None:
        """Replace the classes never selected (the operator's target-type choice)."""
        self._swarm_config = replace(
            self._swarm_config, excluded_target_classes=tuple(sorted(str(c) for c in classes)))

    def _has_learned_backend(self) -> bool:
        process_alive = (
            self._async_enabled
            and self._async_worker_process is not None
            and self._async_worker_process.is_alive()
        )
        return (
            self._learned_selector is not None
            or self._learned_tensorrt is not None
            or process_alive
        )

    def _should_run_learned_update(self, now_s: float) -> bool:
        if self._learned_min_update_period_s <= 0.0:
            return True
        return (now_s - self._last_learned_request_started_s) >= self._learned_min_update_period_s

    def update_and_select(
        self,
        msg: Any,
        *,
        current_time_s: float,
        cam_state: Optional[CamState],
        previous_target_id: Optional[int],
        candidates: Optional[Sequence[Tuple[int, Any]]] = None,
    ) -> PlannerDecision:
        """Legacy controller adapter over the shared planner implementation."""

        return self._update_and_select_mutable(
            msg,
            current_time_s=current_time_s,
            cam_state=cam_state,
            previous_target_id=previous_target_id,
            candidates=candidates,
        )

    def _update_and_select_mutable(
        self,
        msg: Any,
        *,
        current_time_s: float,
        cam_state: Optional[CamState],
        previous_target_id: Optional[int],
        candidates: Optional[Sequence[Tuple[int, Any]]] = None,
        intent_pose: Optional[Tuple[float, float, float]] = None,
    ) -> PlannerDecision:
        enumerated = list(candidates if candidates is not None else enumerate(msg.boxes))
        active_track_ids: set[int] = set()
        planner_targets: List[PlannerTarget] = []
        self._latest_model_class_predictions = {}
        current_rates = AxisPair(0.0, 0.0)
        if cam_state is not None:
            current_rates = AxisPair(
                yaw=0.0 if cam_state.pan_rate is None else float(cam_state.pan_rate),
                pitch=0.0 if cam_state.tilt_rate is None else float(cam_state.tilt_rate),
            )

        for index, box in enumerated:
            track_key = self._track_key(index, box)
            if track_key >= 0:
                active_track_ids.add(track_key)

            if getattr(box, 'missed_frames', 0) > 0 or float(box.conf) <= 0:
                # Keep last observed history while NvDCF coasts. A predicted box
                # is not another range/intent measurement or a challenger.
                self._clear_swarm_fields(box)
                continue

            history = self._update_track_history(
                track_key,
                box,
                msg=msg,
                current_time_s=current_time_s,
            )
            self._clear_swarm_fields(box)

            center_u = (box.x + box.w / 2.0) * msg.img_w
            center_v = (box.y + box.h / 2.0) * msg.img_h
            px_err = pixel_delta(
                center_u,
                center_v,
                self._control_config.cx_px,
                self._control_config.cy_px,
                self._control_config,
            )
            ang_err = angular_error_from_pixel_delta(px_err, self._control_config)
            damage_weight = self._damage_weight_for_box(box)
            distance_m = self._distance_for_box(box)
            intent = self._observe_intent(track_key, box, current_time_s=current_time_s, cam_state=cam_state,
                                          yaw_error_rad=ang_err.yaw, pitch_error_rad=ang_err.pitch,
                                          distance_m=distance_m, intent_pose=intent_pose)
            threat_level = self._classify_live_threat_level(
                distance_m=distance_m,
                radial_closing_speed_m_s=history.radial_closing_speed_m_s,
                yaw_error_rad=ang_err.yaw,
                pitch_error_rad=ang_err.pitch,
                confidence=float(box.conf),
                track_observations=history.consecutive_hits,
                range_source=box.distance_src,
                tracker_mode=msg.tracker_mode,
                predictive_only=False,
                current_yaw_rate_rad_s=current_rates.yaw,
                current_pitch_rate_rad_s=current_rates.pitch,
            )
            threat_level, damage_weight = self._apply_intent(threat_level, damage_weight, intent)
            self._apply_rule_based_threat_annotation(box, threat_level)
            box.damage_weight = damage_weight

            if self.is_excluded_target_class(box):
                continue

            include_for_ranking = self._is_hostile(box)
            if self._has_learned_backend():
                include_for_ranking = True
            if not include_for_ranking:
                continue

            planner_targets.append(
                PlannerTarget(
                    target_id=track_key,
                    box_index=index,
                    cls=box.cls,
                    confidence=float(box.conf),
                    damage_weight=damage_weight,
                    distance_m=distance_m,
                    radial_closing_speed_m_s=history.radial_closing_speed_m_s,
                    yaw_error_rad=ang_err.yaw,
                    pitch_error_rad=ang_err.pitch,
                    bbox_area_norm=float(box.w * box.h),
                    track_observations=history.consecutive_hits,
                    track_age_s=history.track_age_s,
                    confidence_mean_recent=(
                        history.confidence_sum / max(1, history.confidence_count)
                    ),
                    confidence_min_recent=history.confidence_min,
                    closing_speed_mean_recent_m_s=(
                        history.closing_speed_sum / max(1, history.closing_speed_count)
                    ),
                    closing_speed_std_recent_m_s=self._closing_speed_std(history),
                    range_source=box.distance_src,
                    threat_level=threat_level,
                    tracker_mode=msg.tracker_mode,
                    predictive_only=False,
                )
            )

        self._track_history = {
            key: value for key, value in self._track_history.items() if key in active_track_ids
        }
        if self._intent_history:
            self._intent_history = {k: v for k, v in self._intent_history.items() if k in active_track_ids}
            self.latest_intent = {k: v for k, v in self.latest_intent.items() if k in active_track_ids}
        previous_target_id = self._carry_over_previous(
            previous_target_id, planner_targets, current_time_s
        )

        if self._has_learned_backend() and planner_targets:
            decision = self._evaluate_with_learned_model(
                planner_targets,
                previous_target_id=previous_target_id,
                current_yaw_rate_rad_s=current_rates.yaw,
                current_pitch_rate_rad_s=current_rates.pitch,
            )
        else:
            decision = evaluate_swarm_targets(
                planner_targets,
                self._settings,
                previous_target_id=previous_target_id,
                current_yaw_rate_rad_s=current_rates.yaw,
                current_pitch_rate_rad_s=current_rates.pitch,
            )
        decision = self._intent_priority(decision, previous_target_id)
        decision = self._commitment.apply(decision, previous_target_id=previous_target_id,
            now_s=current_time_s, min_dwell_s=self._swarm_config.selection_min_dwell_s,
            confirm_s=self._swarm_config.switch_confirm_s)
        if decision.chosen_target_id is not None and decision.chosen_target_id in self._track_history:
            self._last_choice = (
                decision.chosen_target_id,
                self._track_history[decision.chosen_target_id].last_center_uv,
                current_time_s,
            )
        self._annotate_boxes(msg, decision)
        return decision

    def _carry_over_previous(
        self,
        previous_target_id: Optional[int],
        planner_targets: Sequence[PlannerTarget],
        current_time_s: float,
    ) -> Optional[int]:
        """Map a vanished previous target to the track now where it was.

        NvDCF re-identifies a drone after a short loss; without this the
        planner treated it as a new target and switching hysteresis was
        bypassed (34 of 100 selection changes in the first swarm recording
        followed a lost track, 7 were the same drone under a new id).
        """
        ids = {target.target_id for target in planner_targets}
        if previous_target_id is None or previous_target_id in ids or self._last_choice is None:
            return previous_target_id
        last_id, (last_u, last_v), last_s = self._last_choice
        if last_id != previous_target_id or current_time_s - last_s > _CARRY_OVER_MAX_AGE_S:
            return previous_target_id
        best_id, best_px = None, _CARRY_OVER_RADIUS_PX
        for target in planner_targets:
            history = self._track_history.get(target.target_id)
            if history is None:
                continue
            u, v = history.last_center_uv
            distance_px = math.hypot(u - last_u, v - last_v)
            if distance_px <= best_px:
                best_id, best_px = target.target_id, distance_px
        return best_id if best_id is not None else previous_target_id

    def update_and_select_observation(
        self,
        observation: PlannerFrameObservation,
        *,
        current_time_s: float,
        previous_target_id: Optional[int],
        intent_pose: Optional[Tuple[float, float, float]] = None,
    ) -> PlannerObservationResult:
        """Evaluate immutable planner observations and return immutable results."""

        working_boxes = [
            _PlannerWorkingBox(
                x=track.x,
                y=track.y,
                w=track.w,
                h=track.h,
                cls=track.class_id,
                conf=track.confidence,
                track_id=track.track_id,
                missed_frames=track.missed_frames,
                distance_m=track.distance_m,
                distance_src=track.distance_src,
                threat_level=track.threat_level,
                damage_weight=track.damage_weight,
            )
            for track in observation.tracks
        ]
        working_frame = _PlannerWorkingFrame(
            img_w=observation.width,
            img_h=observation.height,
            boxes=working_boxes,
            tracker_mode=observation.tracker_mode,
        )
        decision = self._update_and_select_mutable(
            working_frame,
            current_time_s=current_time_s,
            cam_state=None,
            previous_target_id=previous_target_id,
            intent_pose=intent_pose,
        )
        return PlannerObservationResult(
            decision=decision,
            assessments=self._assessments_from_boxes(working_boxes),
        )

    @staticmethod
    def _assessments_from_boxes(
        boxes: Sequence[Any],
    ) -> Tuple[TrackAssessmentV2, ...]:
        assessments = []
        for box in boxes:
            if box.track_id is None:
                continue
            values = {}
            for field in _ASSESSMENT_FIELDS:
                value = getattr(box, field)
                if value is None:
                    continue
                if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
                    continue
                values[field] = value
            if values:
                assessments.append(TrackAssessmentV2(track_id=box.track_id, **values))
        return tuple(assessments)

    def update_and_select_snapshot(
        self,
        snapshot: PerceptionSnapshotV2,
        *,
        current_time_s: float,
        previous_target_id: Optional[int],
        intent_pose: Optional[Tuple[float, float, float]] = None,
    ) -> PlannerSnapshotResult:
        """Evaluate a V2 snapshot without materializing legacy message types.

        ``intent_pose`` (frame time s, mount pan, tilt) feeds only the
        flight-intent model; the rules' inputs are unchanged.
        """

        assessments_by_id = {item.track_id: item for item in snapshot.assessments}
        observation = PlannerFrameObservation(
            frame_id=snapshot.frame.frame_id,
            width=snapshot.frame.width,
            height=snapshot.frame.height,
            tracks=tuple(
                PlannerTrackObservation(
                    track_id=track.track_id,
                    x=track.box.x,
                    y=track.box.y,
                    w=track.box.w,
                    h=track.box.h,
                    class_id=track.class_id,
                    confidence=track.confidence,
                    missed_frames=track.missed_frames,
                    distance_m=(
                        assessments_by_id[track.track_id].distance_m
                        if track.track_id in assessments_by_id
                        else None
                    ),
                    distance_src=(
                        assessments_by_id[track.track_id].distance_src
                        if track.track_id in assessments_by_id
                        else None
                    ),
                    threat_level=(
                        assessments_by_id[track.track_id].threat_level
                        if track.track_id in assessments_by_id
                        else None
                    ),
                    damage_weight=(
                        assessments_by_id[track.track_id].damage_weight
                        if track.track_id in assessments_by_id
                        else None
                    ),
                )
                for track in snapshot.tracks
            ),
        )
        result = self.update_and_select_observation(
            observation,
            current_time_s=current_time_s,
            previous_target_id=previous_target_id,
            intent_pose=intent_pose,
        )
        selected_track_id = (
            None
            if result.decision.chosen_target_id is None
            else int(result.decision.chosen_target_id)
        )
        return PlannerSnapshotResult(
            decision=result.decision,
            selected_track_id=selected_track_id,
            assessments=result.assessments,
        )

    def _start_async_worker_if_needed(self) -> None:
        if not self._async_enabled:
            return
        if not self._learned_model_path or not self._learned_backend:
            return
        if self._async_worker_process is not None:
            return
        self._async_request_queue = self._async_mp_context.Queue(maxsize=1)
        self._async_result_queue = self._async_mp_context.Queue(maxsize=1)
        self._async_worker_process = self._async_mp_context.Process(
            target=_learned_inference_worker_main,
            name="swarm-learned-worker",
            args=(
                self._learned_model_path,
                self._learned_backend,
                self._async_request_queue,
                self._async_result_queue,
            ),
            daemon=True,
        )
        self._async_worker_process.start()
        self._initialize_async_worker_state()

    def _initialize_async_worker_state(self) -> None:
        if self._async_result_queue is None:
            return
        try:
            startup = self._async_result_queue.get(timeout=10.0)
        except Empty:
            _LOG.warning(
                "Swarm learned worker did not report ready state in time; using planner fallback"
            )
            self._async_enabled = False
            return
        if not isinstance(startup, dict):
            _LOG.warning("Swarm learned worker returned invalid startup payload; using planner fallback")
            self._async_enabled = False
            return
        if startup.get("type") == "error":
            _LOG.warning(
                "Swarm learned worker failed to start: %s; using planner fallback",
                startup.get("message", "unknown error"),
            )
            self._async_enabled = False
            return
        if startup.get("type") != "ready":
            _LOG.warning(
                "Swarm learned worker returned unexpected startup payload; using planner fallback"
            )
            self._async_enabled = False
            return
        self._learned_max_targets = max(1, int(startup.get("max_targets", self._learned_max_targets)))
        self._learned_target_feature_size = max(
            1,
            int(startup.get("target_feature_size", self._learned_target_feature_size)),
        )
        self._learned_global_feature_size = max(
            1,
            int(startup.get("global_feature_size", self._learned_global_feature_size)),
        )
        _LOG.info(
            "Started swarm learned worker (%s) with max_targets=%d target_features=%d global_features=%d",
            self._learned_backend,
            self._learned_max_targets,
            self._learned_target_feature_size,
            self._learned_global_feature_size,
        )

    def _load_learned_model(self) -> None:
        learned_cfg = self._swarm_config.learned_model
        if not learned_cfg.enabled:
            return
        if not learned_cfg.model_path:
            if not learned_cfg.fallback_to_planner:
                raise ValueError(
                    "swarm learned model enabled without swarm_eval.learned_model.model_path"
                )
            _LOG.warning(
                "swarm learned model enabled without swarm_eval.learned_model.model_path; using planner fallback"
            )
            return

        model_path = Path(learned_cfg.model_path).expanduser()
        if not model_path.is_absolute():
            model_path = Path(__file__).resolve().parents[1] / model_path

        backend = learned_cfg.backend
        if backend == "auto":
            backend = "tensorrt" if model_path.suffix.lower() == ".engine" else "torch"
        self._learned_model_path = str(model_path)
        self._learned_backend = backend

        if model_path.exists():
            from common.swarm_metadata import load_normalization
            try:
                self._learned_normalization = self._normalization_from_mapping(load_normalization(model_path))
            except (ValueError, OSError, KeyError) as exc:
                if not learned_cfg.fallback_to_planner:
                    raise
                _LOG.error("Swarm model/normalization binding rejected: %s; using planner fallback", exc)
                self._async_enabled = False
                return

        if self._async_enabled:
            if backend == "torch":
                try:
                    selector, metadata = load_swarm_policy_checkpoint(model_path)
                    if "normalization" in metadata and isinstance(metadata["normalization"], dict):
                        self._learned_normalization = self._normalization_from_mapping(
                            metadata["normalization"]
                        )
                except Exception as exc:  # pragma: no cover - defensive runtime logging
                    if not learned_cfg.fallback_to_planner:
                        raise
                    _LOG.warning(
                        "Failed to inspect async swarm learned model metadata from %s: %s; using planner fallback",
                        model_path,
                        exc,
                    )
                    self._async_enabled = False
            return

        try:
            if backend == "tensorrt":
                if SwarmPolicyTensorRTEngine is None:
                    raise TensorRTRuntimeUnavailableError(
                        "TensorRT runtime module is unavailable"
                    )
                engine = SwarmPolicyTensorRTEngine(model_path)
                self._learned_tensorrt = engine
                if engine.max_targets > 0:
                    self._learned_max_targets = int(engine.max_targets)
                self._learned_target_feature_size = int(engine.target_feature_size)
                self._learned_global_feature_size = int(engine.global_feature_size)
                _LOG.info("Loaded swarm TensorRT engine from %s", model_path)
                return
            if load_swarm_policy_checkpoint is None:
                raise RuntimeError("Torch runtime is unavailable for swarm learned model")
            selector, metadata = load_swarm_policy_checkpoint(model_path)
        except Exception as exc:  # pragma: no cover - defensive runtime logging
            if not learned_cfg.fallback_to_planner:
                raise
            _LOG.warning(
                "Failed to load swarm learned model from %s: %s; using planner fallback",
                model_path,
                exc,
            )
            return

        self._learned_selector = selector
        if "normalization" in metadata and isinstance(metadata["normalization"], dict):
            self._learned_normalization = self._normalization_from_mapping(
                metadata["normalization"]
            )
        if "max_targets_tensor" in metadata:
            self._learned_max_targets = max(1, int(metadata["max_targets_tensor"]))
        elif "max_targets" in metadata:
            self._learned_max_targets = max(1, int(metadata["max_targets"]))
        if "target_feature_size" in metadata:
            self._learned_target_feature_size = max(1, int(metadata["target_feature_size"]))
        if "global_feature_size" in metadata:
            self._learned_global_feature_size = max(1, int(metadata["global_feature_size"]))
        _LOG.info("Loaded swarm learned model from %s", model_path)

    def _normalization_from_mapping(
        self,
        mapping: Dict[str, float],
    ) -> SwarmFeatureNormalizationConfig:
        return SwarmFeatureNormalizationConfig(
            max_distance_m=float(
                mapping.get(
                    "max_distance_m", self._swarm_config.learned_model.normalization.max_distance_m
                )
            ),
            max_closing_speed_m_s=float(
                mapping.get(
                    "max_closing_speed_m_s",
                    self._swarm_config.learned_model.normalization.max_closing_speed_m_s,
                )
            ),
            max_breakthrough_time_s=float(
                mapping.get(
                    "max_breakthrough_time_s",
                    self._swarm_config.learned_model.normalization.max_breakthrough_time_s,
                )
            ),
            max_time_to_engage_s=float(
                mapping.get(
                    "max_time_to_engage_s",
                    self._swarm_config.learned_model.normalization.max_time_to_engage_s,
                )
            ),
            max_damage_weight=float(
                mapping.get(
                    "max_damage_weight",
                    self._swarm_config.learned_model.normalization.max_damage_weight,
                )
            ),
            max_angle_rad=float(
                mapping.get(
                    "max_angle_rad", self._swarm_config.learned_model.normalization.max_angle_rad
                )
            ),
            max_track_observations=float(
                mapping.get(
                    "max_track_observations",
                    self._swarm_config.learned_model.normalization.max_track_observations,
                )
            ),
            max_track_age_s=float(
                mapping.get(
                    "max_track_age_s",
                    self._swarm_config.learned_model.normalization.max_track_age_s,
                )
            ),
        )

    def _apply_learned_selection(
        self,
        planner_targets: Sequence[PlannerTarget],
        planner_decision: PlannerDecision,
        *,
        previous_target_id: Optional[int],
    ) -> PlannerDecision:
        try:
            chosen_target_id, model_class_predictions = self._predict_learned_outputs(
                planner_targets,
                planner_decision.candidate_results,
                previous_target_id=previous_target_id,
            )
        except Exception as exc:  # pragma: no cover - defensive runtime logging
            if not self._swarm_config.learned_model.fallback_to_planner:
                raise
            _LOG.warning(
                "Swarm learned selector failed during inference: %s; using planner fallback",
                exc,
            )
            return planner_decision
        self._latest_model_class_predictions = model_class_predictions

        result_by_target = {
            result.target_id: result for result in planner_decision.candidate_results
        }
        learned_result = result_by_target.get(chosen_target_id)
        if learned_result is None:
            return planner_decision

        chosen_result = self._apply_learned_hysteresis(
            learned_result,
            planner_decision.candidate_results,
            previous_target_id=previous_target_id,
        )
        return PlannerDecision(
            chosen_target_id=chosen_result.target_id,
            chosen_box_index=chosen_result.box_index,
            expected_total_damage=chosen_result.expected_total_damage,
            candidate_results=planner_decision.candidate_results,
        )

    def _evaluate_with_learned_model(
        self,
        planner_targets: Sequence[PlannerTarget],
        *,
        previous_target_id: Optional[int],
        current_yaw_rate_rad_s: float,
        current_pitch_rate_rad_s: float,
    ) -> PlannerDecision:
        now_s = time.monotonic()
        bootstrap_results = self._build_model_candidate_results(
            planner_targets,
            current_yaw_rate_rad_s=current_yaw_rate_rad_s,
            current_pitch_rate_rad_s=current_pitch_rate_rad_s,
        )
        if not bootstrap_results:
            return PlannerDecision(
                chosen_target_id=None,
                chosen_box_index=None,
                expected_total_damage=0.0,
                candidate_results=tuple(),
            )

        if self._async_enabled:
            target_ids = tuple(int(target.target_id) for target in planner_targets)
            if self._should_run_learned_update(now_s):
                target_features, global_features, target_mask = self._encode_model_inputs(
                    planner_targets,
                    bootstrap_results,
                    previous_target_id=previous_target_id,
                )
                self._submit_async_request(
                    target_ids,
                    previous_target_id,
                    target_features,
                    global_features,
                    target_mask,
                )
            latest_result = self._get_async_result(target_ids, previous_target_id)
            if latest_result is None:
                return self._decision_from_candidate_results(
                    bootstrap_results,
                    previous_target_id=previous_target_id,
                )
            self._latest_model_class_predictions = latest_result.class_predictions
            scored_results = self._merge_model_scores_into_results(
                bootstrap_results,
                latest_result.policy_logits,
                latest_result.value_predictions,
            )
            return self._decision_from_candidate_results(
                scored_results,
                previous_target_id=previous_target_id,
                preferred_target_id=latest_result.chosen_target_id,
            )

        try:
            target_ids = tuple(int(target.target_id) for target in planner_targets)
            if (
                not self._should_run_learned_update(now_s)
                and self._sync_latest_result is not None
                and self._sync_latest_result.target_ids == target_ids
                and self._sync_latest_result.previous_target_id == previous_target_id
                and (now_s - self._sync_latest_result.completed_at_s) <= self._async_max_result_age_s
            ):
                latest_result = self._sync_latest_result
                chosen_target_id = latest_result.chosen_target_id
                policy_logits = latest_result.policy_logits
                value_predictions = latest_result.value_predictions
                model_class_predictions = latest_result.class_predictions
            else:
                self._last_learned_request_started_s = now_s
                chosen_target_id, policy_logits, value_predictions, model_class_predictions = (
                    self._predict_learned_outputs_with_scores(
                        planner_targets,
                        bootstrap_results,
                        previous_target_id=previous_target_id,
                    )
                )
                self._sync_latest_result = _AsyncInferenceResult(
                    request_id=0,
                    completed_at_s=time.monotonic(),
                    target_ids=target_ids,
                    previous_target_id=previous_target_id,
                    chosen_target_id=chosen_target_id,
                    policy_logits=np.asarray(policy_logits, dtype=np.float32),
                    value_predictions=(
                        None
                        if value_predictions is None
                        else np.asarray(value_predictions, dtype=np.float32)
                    ),
                    class_predictions=model_class_predictions,
                )
        except Exception as exc:  # pragma: no cover - defensive runtime logging
            if not self._swarm_config.learned_model.fallback_to_planner:
                raise
            _LOG.warning(
                "Swarm learned selector failed during inference: %s; using planner fallback",
                exc,
            )
            return evaluate_swarm_targets(
                planner_targets,
                self._settings,
                previous_target_id=previous_target_id,
                current_yaw_rate_rad_s=current_yaw_rate_rad_s,
                current_pitch_rate_rad_s=current_pitch_rate_rad_s,
            )

        self._latest_model_class_predictions = model_class_predictions
        scored_results = self._merge_model_scores_into_results(
            bootstrap_results,
            policy_logits,
            value_predictions,
        )
        return self._decision_from_candidate_results(
            scored_results,
            previous_target_id=previous_target_id,
            preferred_target_id=chosen_target_id,
        )

    def _apply_learned_selection_async(
        self,
        planner_targets: Sequence[PlannerTarget],
        planner_decision: PlannerDecision,
        *,
        previous_target_id: Optional[int],
    ) -> PlannerDecision:
        target_features, global_features, target_mask = self._encode_model_inputs(
            planner_targets,
            planner_decision.candidate_results,
            previous_target_id=previous_target_id,
        )
        target_ids = tuple(int(target.target_id) for target in planner_targets)
        self._submit_async_request(
            target_ids,
            previous_target_id,
            target_features,
            global_features,
            target_mask,
        )
        latest_result = self._get_async_result(target_ids, previous_target_id)
        if latest_result is None:
            return planner_decision

        self._latest_model_class_predictions = latest_result.class_predictions
        result_by_target = {
            result.target_id: result for result in planner_decision.candidate_results
        }
        learned_result = result_by_target.get(latest_result.chosen_target_id)
        if learned_result is None:
            return planner_decision

        chosen_result = self._apply_learned_hysteresis(
            learned_result,
            planner_decision.candidate_results,
            previous_target_id=previous_target_id,
        )
        return PlannerDecision(
            chosen_target_id=chosen_result.target_id,
            chosen_box_index=chosen_result.box_index,
            expected_total_damage=chosen_result.expected_total_damage,
            candidate_results=planner_decision.candidate_results,
        )

    def _submit_async_request(
        self,
        target_ids: Tuple[int, ...],
        previous_target_id: Optional[int],
        target_features: np.ndarray,
        global_features: np.ndarray,
        target_mask: np.ndarray,
    ) -> None:
        if self._async_request_queue is None:
            return
        self._last_learned_request_started_s = time.monotonic()
        self._async_request_counter += 1
        request = {
            "request_id": self._async_request_counter,
            "target_ids": tuple(int(target_id) for target_id in target_ids),
            "previous_target_id": previous_target_id,
            "target_features": np.array(target_features, copy=True),
            "global_features": np.array(global_features, copy=True),
            "target_mask": np.array(target_mask, copy=True),
        }
        while True:
            try:
                self._async_request_queue.put_nowait(request)
                return
            except Full:
                try:
                    self._async_request_queue.get_nowait()
                except Empty:
                    return

    def _get_async_result(
        self,
        target_ids: Tuple[int, ...],
        previous_target_id: Optional[int],
    ) -> Optional[_AsyncInferenceResult]:
        if self._async_result_queue is not None:
            while True:
                try:
                    payload = self._async_result_queue.get_nowait()
                except Empty:
                    break
                if not isinstance(payload, dict):
                    continue
                if payload.get("type") == "result":
                    if int(payload['request_id'])<getattr(self,'_minimum_source_request_id',0):
                        continue
                    self._async_latest_result = _AsyncInferenceResult(
                        request_id=int(payload["request_id"]),
                        completed_at_s=float(payload["completed_at_s"]),
                        target_ids=tuple(int(item) for item in payload["target_ids"]),
                        previous_target_id=payload.get("previous_target_id"),
                        chosen_target_id=int(payload["chosen_target_id"]),
                        policy_logits=np.asarray(
                            payload.get("policy_logits", []),
                            dtype=np.float32,
                        ),
                        value_predictions=(
                            None
                            if payload.get("value_predictions") is None
                            else np.asarray(payload["value_predictions"], dtype=np.float32)
                        ),
                        class_predictions=dict(payload.get("class_predictions", {})),
                    )
                elif payload.get("type") == "error":
                    _LOG.warning(
                        "Swarm learned worker reported error: %s; keeping planner fallback",
                        payload.get("message", "unknown error"),
                    )
                    self._async_enabled = False
        result = self._async_latest_result
        if result is None:
            return None
        if result.target_ids != target_ids:
            return None
        if result.previous_target_id != previous_target_id:
            return None
        if (time.monotonic() - result.completed_at_s) > self._async_max_result_age_s:
            return None
        return result

    def _predict_learned_outputs(
        self,
        planner_targets: Sequence[PlannerTarget],
        candidate_results: Sequence[PlannerCandidateResult],
        *,
        previous_target_id: Optional[int],
    ) -> Tuple[int, Dict[int, Tuple[str, float, np.ndarray]]]:
        chosen_target_id, _, _, class_predictions = self._predict_learned_outputs_with_scores(
            planner_targets,
            candidate_results,
            previous_target_id=previous_target_id,
        )
        return chosen_target_id, class_predictions

    def _predict_learned_outputs_with_scores(
        self,
        planner_targets: Sequence[PlannerTarget],
        candidate_results: Sequence[PlannerCandidateResult],
        *,
        previous_target_id: Optional[int],
    ) -> Tuple[int, np.ndarray, Optional[np.ndarray], Dict[int, Tuple[str, float, np.ndarray]]]:
        if self._learned_selector is None and self._learned_tensorrt is None:
            raise RuntimeError("Learned selector is not loaded")
        target_features, global_features, target_mask = self._encode_model_inputs(
            planner_targets,
            candidate_results,
            previous_target_id=previous_target_id,
        )
        return self._run_learned_inference(
            tuple(int(target.target_id) for target in planner_targets),
            target_features,
            global_features,
            target_mask,
        )

    def _run_learned_inference(
        self,
        target_ids: Tuple[int, ...],
        target_features: np.ndarray,
        global_features: np.ndarray,
        target_mask: np.ndarray,
    ) -> Tuple[int, np.ndarray, Optional[np.ndarray], Dict[int, Tuple[str, float, np.ndarray]]]:
        class_predictions: Dict[int, Tuple[str, float, np.ndarray]] = {}
        value_predictions: Optional[np.ndarray] = None
        if self._learned_tensorrt is not None:
            outputs = self._learned_tensorrt.predict(
                target_features,
                global_features,
                target_mask,
            )
            logits = outputs[self._learned_tensorrt.policy_output_name]
            if (
                self._learned_tensorrt.supports_value_head
                and self._learned_tensorrt._value_output_name is not None
                and self._learned_tensorrt._value_output_name in outputs
            ):
                value_predictions = outputs[self._learned_tensorrt._value_output_name]
            if (
                self._learned_tensorrt.threat_class_output_name is not None
                and self._learned_tensorrt.threat_class_output_name in outputs
            ):
                class_predictions = self._decode_class_predictions(
                    target_ids,
                    outputs[self._learned_tensorrt.threat_class_output_name],
                )
            action_index = int(np.argmax(logits[0]))
        else:
            logits, value_predictions, class_probs = self._learned_selector.predict_outputs_numpy(
                target_features,
                global_features,
                target_mask,
            )
            if class_probs is not None:
                class_predictions = self._decode_class_predictions_from_probs(
                    target_ids,
                    class_probs,
                )
            action_index = int(np.argmax(logits[0]))
        if action_index < 0 or action_index >= len(target_ids):
            raise ValueError(f"Learned selector returned invalid action index {action_index}")
        return (
            int(target_ids[action_index]),
            np.asarray(logits[0], dtype=np.float32),
            None
            if value_predictions is None
            else np.asarray(value_predictions[0], dtype=np.float32),
            class_predictions,
        )

    def _build_model_candidate_results(
        self,
        planner_targets: Sequence[PlannerTarget],
        *,
        current_yaw_rate_rad_s: float,
        current_pitch_rate_rad_s: float,
    ) -> Tuple[PlannerCandidateResult, ...]:
        state = _PlanningState(
            targets=tuple(planner_targets),
            current_yaw_rate_rad_s=float(current_yaw_rate_rad_s),
            current_pitch_rate_rad_s=float(current_pitch_rate_rad_s),
        )
        results: List[PlannerCandidateResult] = []
        for target in state.targets:
            breakthrough_time_s = target.breakthrough_time_s()
            time_to_engage_s = _estimate_target_time_to_engage(target, state, self._settings)
            engageable_now = _target_within_engage_distance(target, self._settings) and (
                breakthrough_time_s > time_to_engage_s
            )
            results.append(
                PlannerCandidateResult(
                    target_id=target.target_id,
                    box_index=target.box_index,
                    expected_total_damage=self._surrogate_expected_damage(
                        target,
                        breakthrough_time_s=breakthrough_time_s,
                        time_to_engage_s=time_to_engage_s,
                        engageable_now=engageable_now,
                    ),
                    order=(target.target_id,),
                    breakthrough_time_s=breakthrough_time_s,
                    time_to_engage_s=time_to_engage_s,
                    damage_weight=target.damage_weight,
                    engageable_now=engageable_now,
                    within_engage_distance=_target_within_engage_distance(target, self._settings),
                )
            )
        return tuple(results)

    def _surrogate_expected_damage(
        self,
        target: PlannerTarget,
        *,
        breakthrough_time_s: float,
        time_to_engage_s: float,
        engageable_now: bool,
    ) -> float:
        if not math.isfinite(breakthrough_time_s):
            time_pressure = 0.05 * max(0.0, time_to_engage_s)
        else:
            margin = breakthrough_time_s - time_to_engage_s
            if margin <= 0.0:
                time_pressure = float(target.damage_weight) + abs(margin)
            else:
                time_pressure = 1.0 / max(margin + 1.0, 1e-3)
        engage_penalty = 0.0 if engageable_now else (float(target.damage_weight) + 1.0)
        return engage_penalty + time_pressure

    def _merge_model_scores_into_results(
        self,
        candidate_results: Sequence[PlannerCandidateResult],
        policy_logits: np.ndarray,
        value_predictions: Optional[np.ndarray],
    ) -> Tuple[PlannerCandidateResult, ...]:
        logits = np.asarray(policy_logits, dtype=np.float32).reshape(-1)
        values = None
        if value_predictions is not None:
            values = np.asarray(value_predictions, dtype=np.float32).reshape(-1)
        if logits.shape[0] < len(candidate_results):
            raise ValueError(
                f"Learned selector returned {logits.shape[0]} logits for {len(candidate_results)} targets"
            )
        merged: List[Tuple[PlannerCandidateResult, float]] = []
        for index, result in enumerate(candidate_results):
            expected_total_damage = result.expected_total_damage
            if values is not None and index < values.shape[0] and math.isfinite(float(values[index])):
                expected_total_damage = float(values[index])
            merged.append(
                (
                    PlannerCandidateResult(
                        target_id=result.target_id,
                        box_index=result.box_index,
                        expected_total_damage=float(expected_total_damage),
                        order=result.order,
                        breakthrough_time_s=result.breakthrough_time_s,
                        time_to_engage_s=result.time_to_engage_s,
                        damage_weight=result.damage_weight,
                        engageable_now=result.engageable_now,
                        within_engage_distance=result.within_engage_distance,
                    ),
                    float(logits[index]),
                )
            )
        merged.sort(key=lambda item: self._candidate_sort_key(item[0]) + (-item[1],))
        return tuple(result for result, _ in merged)

    def _decision_from_candidate_results(
        self,
        candidate_results: Sequence[PlannerCandidateResult],
        *,
        previous_target_id: Optional[int],
        preferred_target_id: Optional[int] = None,
    ) -> PlannerDecision:
        ordered_results = tuple(sorted(candidate_results, key=self._candidate_sort_key))
        if not ordered_results:
            return PlannerDecision(
                chosen_target_id=None,
                chosen_box_index=None,
                expected_total_damage=0.0,
                candidate_results=tuple(),
            )

        chosen: Optional[PlannerCandidateResult]
        if preferred_target_id is not None:
            preferred = next(
                (item for item in ordered_results if item.target_id == preferred_target_id),
                None,
            )
            if preferred is not None and preferred.engageable_now:
                chosen = self._apply_learned_hysteresis(
                    preferred,
                    ordered_results,
                    previous_target_id=previous_target_id,
                )
            else:
                chosen = _apply_hysteresis(ordered_results, previous_target_id, self._settings)
        else:
            chosen = _apply_hysteresis(ordered_results, previous_target_id, self._settings)

        if chosen is None:
            return PlannerDecision(
                chosen_target_id=None,
                chosen_box_index=None,
                expected_total_damage=ordered_results[0].expected_total_damage,
                candidate_results=ordered_results,
            )
        return PlannerDecision(
            chosen_target_id=chosen.target_id,
            chosen_box_index=chosen.box_index,
            expected_total_damage=chosen.expected_total_damage,
            candidate_results=ordered_results,
        )

    def _candidate_sort_key(
        self,
        result: PlannerCandidateResult,
    ) -> Tuple[bool, float, float, float, float, int]:
        return (
            not result.engageable_now,
            result.expected_total_damage,
            result.breakthrough_time_s,
            result.time_to_engage_s,
            -result.damage_weight,
            result.target_id,
        )

    def _decode_class_predictions(
        self,
        target_ids: Sequence[int],
        class_logits: np.ndarray,
    ) -> Dict[int, Tuple[str, float, np.ndarray]]:
        shifted = class_logits - np.max(class_logits, axis=-1, keepdims=True)
        exp_logits = np.exp(shifted)
        class_probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
        return self._decode_class_predictions_from_probs(target_ids, class_probs)

    def _decode_class_predictions_from_probs(
        self,
        target_ids: Sequence[int],
        class_probs: np.ndarray,
    ) -> Dict[int, Tuple[str, float, np.ndarray]]:
        predictions: Dict[int, Tuple[str, float, np.ndarray]] = {}
        if class_probs.ndim != 3 or class_probs.shape[0] == 0:
            return predictions
        for index, target_id in enumerate(target_ids):
            probs = class_probs[0, index]
            class_id = int(np.argmax(probs))
            if class_id >= len(THREAT_CLASS_NAMES):
                continue
            predictions[int(target_id)] = (
                str(THREAT_CLASS_NAMES[class_id]),
                float(probs[class_id]),
                probs.astype(np.float32, copy=False),
            )
        return predictions

    def _encode_model_inputs(
        self,
        planner_targets: Sequence[PlannerTarget],
        candidate_results: Sequence[PlannerCandidateResult],
        *,
        previous_target_id: Optional[int],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(planner_targets) > self._learned_max_targets:
            raise ValueError(
                f"Runtime state has {len(planner_targets)} targets but model supports {self._learned_max_targets}"
            )

        norm = self._learned_normalization
        result_by_target = {result.target_id: result for result in candidate_results}
        target_features = np.zeros(
            (1, self._learned_max_targets, self._learned_target_feature_size),
            dtype=np.float32,
        )
        target_mask = np.zeros((1, self._learned_max_targets), dtype=bool)
        breakthroughs: List[float] = []
        engage_times: List[float] = []
        total_damage_weight = 0.0
        warning_count = 0.0
        restricted_count = 0.0
        critical_count = 0.0
        previous_target_visible = any(
            int(target.target_id) == int(previous_target_id)
            for target in planner_targets
            if previous_target_id is not None
        )

        for idx, target in enumerate(planner_targets):
            result = result_by_target[target.target_id]
            target_mask[0, idx] = True
            breakthroughs.append(
                self._clip_norm(result.breakthrough_time_s, norm.max_breakthrough_time_s)
            )
            engage_times.append(
                self._clip_norm(result.time_to_engage_s, norm.max_time_to_engage_s)
            )
            total_damage_weight += float(target.damage_weight)
            zone_features = compute_zone_feature_vector(
                float(target.distance_m),
                self._control_config.threat_eval.zone_radii,
            )
            warning_count += zone_features[0]
            restricted_count += zone_features[1]
            critical_count += zone_features[2]
            feature_vector = [
                self._clip_norm(target.distance_m, norm.max_distance_m),
                self._clip_norm(
                    target.radial_closing_speed_m_s, norm.max_closing_speed_m_s
                ),
                self._clip_norm(
                    result.breakthrough_time_s, norm.max_breakthrough_time_s
                ),
                self._clip_norm(result.time_to_engage_s, norm.max_time_to_engage_s),
                self._clip_norm(target.damage_weight, norm.max_damage_weight),
                float(target.confidence),
                self._signed_norm(target.yaw_error_rad, norm.max_angle_rad),
                self._signed_norm(target.pitch_error_rad, norm.max_angle_rad),
                float(target.bbox_area_norm),
                self._clip_norm(
                    target.track_observations, norm.max_track_observations
                ),
                zone_features[0],
                zone_features[1],
                zone_features[2],
                zone_features[3],
                self._clip_norm(target.track_age_s, norm.max_track_age_s),
                float(
                    target.confidence_mean_recent
                    if target.confidence_mean_recent is not None
                    else target.confidence
                ),
                float(
                    target.confidence_min_recent
                    if target.confidence_min_recent is not None
                    else target.confidence
                ),
                self._clip_norm(
                    target.closing_speed_mean_recent_m_s
                    if target.closing_speed_mean_recent_m_s is not None
                    else target.radial_closing_speed_m_s,
                    norm.max_closing_speed_m_s,
                ),
                self._clip_norm(
                    target.closing_speed_std_recent_m_s,
                    norm.max_closing_speed_m_s,
                ),
                1.0
                if previous_target_id is not None
                and int(target.target_id) == int(previous_target_id)
                else 0.0,
                1.0 if previous_target_visible else 0.0,
            ]
            if self._learned_target_feature_size > len(feature_vector):
                raise ValueError(
                    f"Model expects {self._learned_target_feature_size} target features but runtime provides only {len(feature_vector)}"
                )
            target_features[0, idx, :] = np.array(
                feature_vector[: self._learned_target_feature_size],
                dtype=np.float32,
            )

        global_vector = [
            len(planner_targets) / max(1, self._learned_max_targets),
            min(breakthroughs) if breakthroughs else 0.0,
            float(np.mean(engage_times)) if engage_times else 0.0,
            self._clip_norm(
                total_damage_weight,
                norm.max_damage_weight * self._learned_max_targets,
            ),
            warning_count / max(1, len(planner_targets)),
            restricted_count / max(1, len(planner_targets)),
            critical_count / max(1, len(planner_targets)),
        ]
        if self._learned_global_feature_size > len(global_vector):
            raise ValueError(
                f"Model expects {self._learned_global_feature_size} global features but runtime provides only {len(global_vector)}"
            )
        global_features = np.array(
            [[value for value in global_vector[: self._learned_global_feature_size]]],
            dtype=np.float32,
        )
        return target_features, global_features, target_mask

    def _apply_learned_hysteresis(
        self,
        chosen: PlannerCandidateResult,
        results: Sequence[PlannerCandidateResult],
        *,
        previous_target_id: Optional[int],
    ) -> PlannerCandidateResult:
        if previous_target_id is None:
            return chosen

        previous = next((item for item in results if item.target_id == previous_target_id), None)
        if previous is None or previous.target_id == chosen.target_id:
            return chosen
        if not previous.engageable_now:
            return chosen

        improvement = previous.expected_total_damage - chosen.expected_total_damage
        relative = improvement / max(previous.expected_total_damage, _EPS)
        if (
            improvement >= self._settings.switch_absolute_damage_gain
            or relative >= self._settings.switch_relative_improvement
        ):
            return chosen
        return previous

    def _track_key(self, index: int, box: Any) -> int:
        if box.track_id is not None:
            return int(box.track_id)
        return -(index + 1)

    def _is_hostile(self, box: Any) -> bool:
        if box.threat_level is None:
            return True
        return box.threat_level in self._swarm_config.hostile_levels

    def is_excluded_target_class(self, box: Any) -> bool:
        cls_name = str(box.cls).strip().lower()
        if not cls_name:
            return False
        return cls_name in {
            excluded.strip().lower()
            for excluded in self._swarm_config.excluded_target_classes
        }

    def _damage_weight_for_box(self, box: Any) -> float:
        if box.damage_weight is not None:
            return float(box.damage_weight)
        if box.cls in self._swarm_config.damage_by_class:
            return float(self._swarm_config.damage_by_class[box.cls])
        return float(self._swarm_config.default_damage_weight)

    def _observe_intent(self, track_key: int, box: Any, *, current_time_s: float, cam_state: Optional[CamState],
                        yaw_error_rad: float, pitch_error_rad: float, distance_m: float,
                        intent_pose: Optional[Tuple[float, float, float]] = None) -> Optional[np.ndarray]:
        """Append this frame to the track's history; intent probabilities, or None.

        The mount pose comes from ``intent_pose`` (frame time, pan, tilt) or,
        failing that, ``cam_state`` at ``current_time_s``.
        """
        if intent_pose is not None:
            current_time_s, pan, tilt = intent_pose
        elif cam_state is not None:
            pan, tilt = float(cam_state.pan), float(cam_state.tilt)
        else:
            return None
        if self._intent_model is None or track_key <= 0 or not math.isfinite(distance_m) or distance_m <= 0.0:
            return None
        entry = self._intent_history.setdefault(track_key, [current_time_s, deque(), -math.inf])
        first, history = entry[0], entry[1]
        if history and current_time_s <= history[-1].time_s:
            return self.latest_intent.get(track_key)
        # Bearing = mount pose + the target's angular offset (yaw right, pitch up).
        history.append(TrackObservation(current_time_s, pan + yaw_error_rad, tilt + pitch_error_rad,
                                        distance_m, float(box.conf)))
        while history and current_time_s - history[0].time_s > WINDOW_S + 0.2:
            history.popleft()
        # The history is resampled every STEP_S: infer at that rate per track,
        # not every frame (feature cost ~0.2-0.4 ms per track in Python).
        if current_time_s - entry[2] < STEP_S - 1e-6:
            return self.latest_intent.get(track_key)
        entry[2] = current_time_s
        features = track_features(history, camera_height_m=self._swarm_config.intent_model.camera_height_m,
                                  first_time_s=first)
        if features is None:
            self.latest_intent.pop(track_key, None)
            return None
        probs = self._intent_model.predict(features)[0]
        self.latest_intent[track_key] = probs
        return probs

    def _apply_intent(self, threat_level: str, damage_weight: float,
                      intent: Optional[np.ndarray]) -> Tuple[str, float]:
        """Escalate only; optional damage-weight prioritisation. Rules stay the floor."""
        if intent is None:
            return threat_level, damage_weight
        cfg = self._swarm_config.intent_model
        p_threat = float(intent[2])
        if p_threat >= cfg.escalate_threshold and threat_level != "threatening":
            self.intent_stats["escalated"] += 1
            threat_level = "threatening"
        return threat_level, damage_weight

    def _intent_priority(self, decision: PlannerDecision, previous_target_id: Optional[int] = None) -> PlannerDecision:
        """With ``prioritize``: engage the candidate the intent model rates clearly most threatening.

        The planner's own choice stands unless another candidate's
        p(threatening) exceeds the chosen one's by ``priority_margin``. A track
        too young for an estimate counts as 0.5 (neutral). Threat levels are
        not touched; this only orders engagement. ``priority_mode: on_change``
        keeps an engagement in progress: the model only picks the next target
        when the planner moves off the previous one (switching mid-engagement
        discards the aim dwell and costs slew time).
        """
        cfg = self._swarm_config.intent_model
        if (self._intent_model is None or not cfg.prioritize or decision.chosen_target_id is None
                or len(decision.candidate_results) < 2):
            return decision
        if (cfg.priority_mode == "on_change" and previous_target_id is not None
                and decision.chosen_target_id == previous_target_id):
            return decision
        p = lambda tid: float(self.latest_intent[tid][2]) if tid in self.latest_intent else 0.5  # noqa: E731
        best = max(decision.candidate_results, key=lambda c: p(c.target_id))
        if best.target_id == decision.chosen_target_id or p(best.target_id) - p(decision.chosen_target_id) < cfg.priority_margin:
            return decision
        self.intent_stats["reprioritised"] += 1
        return replace(decision, chosen_target_id=best.target_id, chosen_box_index=best.box_index)

    def _distance_for_box(self, box: Any) -> float:
        if box.distance_m is not None and math.isfinite(float(box.distance_m)):
            return max(0.0, float(box.distance_m))
        return math.inf

    def _update_track_history(
        self,
        track_key: int,
        box: Any,
        *,
        msg: Any,
        current_time_s: float,
    ) -> _RuntimeTrackState:
        center_u = (box.x + box.w / 2.0) * msg.img_w
        center_v = (box.y + box.h / 2.0) * msg.img_h
        distance_m = None
        if box.distance_m is not None and math.isfinite(float(box.distance_m)):
            distance_m = float(box.distance_m)

        prev = self._track_history.get(track_key)
        if prev is None:
            initial_confidence = float(np.clip(float(box.conf), 0.0, 1.0))
            initial_closing_speed = self._default_closing_speed_for_box(box)
            state = _RuntimeTrackState(
                last_seen_time_s=current_time_s,
                last_center_uv=(center_u, center_v),
                last_distance_m=distance_m,
                consecutive_hits=1,
                track_age_s=0.0,
                radial_closing_speed_m_s=initial_closing_speed,
                closing_speed_sum=initial_closing_speed,
                closing_speed_sq_sum=initial_closing_speed * initial_closing_speed,
                closing_speed_count=1,
                confidence_sum=initial_confidence,
                confidence_count=1,
                confidence_min=initial_confidence,
                range_samples=(() if distance_m is None else ((current_time_s, distance_m),)),
            )
            self._track_history[track_key] = state
            return state

        dt = max(current_time_s - prev.last_seen_time_s, _EPS)
        range_samples = prev.range_samples
        if distance_m is not None:
            range_samples = range_samples + ((current_time_s, distance_m),)
        range_samples = tuple(
            sample for sample in range_samples
            if current_time_s - sample[0] <= _CLOSING_WINDOW_S
        )
        closing_speed = _closing_speed_from_samples(range_samples)
        if closing_speed is None:
            closing_speed = prev.radial_closing_speed_m_s
            if closing_speed <= 0.0:
                closing_speed = self._default_closing_speed_for_box(box)

        consecutive_hits = prev.consecutive_hits + 1
        confidence = float(np.clip(float(box.conf), 0.0, 1.0))
        state = _RuntimeTrackState(
            last_seen_time_s=current_time_s,
            last_center_uv=(center_u, center_v),
            last_distance_m=distance_m,
            consecutive_hits=consecutive_hits,
            track_age_s=prev.track_age_s + dt,
            radial_closing_speed_m_s=closing_speed,
            closing_speed_sum=prev.closing_speed_sum + closing_speed,
            closing_speed_sq_sum=prev.closing_speed_sq_sum + closing_speed * closing_speed,
            closing_speed_count=prev.closing_speed_count + 1,
            confidence_sum=prev.confidence_sum + confidence,
            confidence_count=prev.confidence_count + 1,
            confidence_min=min(prev.confidence_min, confidence),
            range_samples=range_samples,
        )
        self._track_history[track_key] = state
        return state

    def _closing_speed_std(self, history: _RuntimeTrackState) -> float:
        count = max(0, int(history.closing_speed_count))
        if count <= 1:
            return 0.0
        mean = history.closing_speed_sum / count
        variance = max(
            0.0,
            (history.closing_speed_sq_sum / count) - mean * mean,
        )
        return math.sqrt(variance)

    def _default_closing_speed_for_box(self, box: Any) -> float:
        if box.threat_level == "threatening":
            return 3.0
        if box.threat_level == "suspicious":
            return 1.5
        return 0.0

    def _classify_live_threat_level(
        self,
        *,
        distance_m: float,
        radial_closing_speed_m_s: float,
        yaw_error_rad: float,
        pitch_error_rad: float,
        confidence: float,
        track_observations: int,
        range_source: Optional[str],
        tracker_mode: Optional[str],
        predictive_only: bool,
        current_yaw_rate_rad_s: float,
        current_pitch_rate_rad_s: float,
    ) -> str:
        if not math.isfinite(distance_m) or distance_m <= 0.0:
            return "benign"

        if self._control_config.threat_eval.enabled and self._control_config.threat_eval.zone_radii:
            try:
                zone_id = get_zone_id_for_distance(
                    distance_m,
                    self._control_config.threat_eval.zone_radii,
                )
            except ValueError:
                zone_id = "normal"
            if zone_id == "critical":
                return "threatening"
            if zone_id == "restricted" and radial_closing_speed_m_s > 0.0:
                return "threatening"
            if zone_id == "warning":
                return "suspicious"

        breakthrough_time_s = compute_breakthrough_time(distance_m, radial_closing_speed_m_s)
        time_to_engage_s = estimate_time_to_engage(
            distance_m=distance_m,
            yaw_error_rad=yaw_error_rad,
            pitch_error_rad=pitch_error_rad,
            yaw_rate_limit_rad_s=self._settings.yaw_rate_limit_rad_s,
            pitch_rate_limit_rad_s=self._settings.pitch_rate_limit_rad_s,
            yaw_accel_limit_rad_s2=self._settings.yaw_accel_limit_rad_s2,
            pitch_accel_limit_rad_s2=self._settings.pitch_accel_limit_rad_s2,
            current_yaw_rate_rad_s=current_yaw_rate_rad_s,
            current_pitch_rate_rad_s=current_pitch_rate_rad_s,
            tracker_mode=tracker_mode,
            confidence=confidence,
            track_observations=track_observations,
            range_source=range_source,
            predictive_only=predictive_only,
            base_track_lock_s=self._settings.timing.base_track_lock_s,
            search_track_lock_s=self._settings.timing.search_track_lock_s,
            recover_track_lock_s=self._settings.timing.recover_track_lock_s,
            low_conf_threshold=self._settings.timing.low_conf_threshold,
            low_conf_penalty_s=self._settings.timing.low_conf_penalty_s,
            min_track_observations=self._settings.timing.min_track_observations,
            low_continuity_penalty_s=self._settings.timing.low_continuity_penalty_s,
            missing_range_penalty_s=self._settings.timing.missing_range_penalty_s,
            predictive_penalty_s=self._settings.timing.predictive_penalty_s,
            effect_time_s=self._settings.timing.effect_time_s,
            effect_distance_scale_s_per_m=self._settings.timing.effect_distance_scale_s_per_m,
            confirm_time_s=self._settings.timing.confirm_time_s,
            confirm_distance_scale_s_per_m=self._settings.timing.confirm_distance_scale_s_per_m,
            settle_margin_s=self._settings.timing.settle_margin_s,
        )
        if not math.isfinite(breakthrough_time_s) or radial_closing_speed_m_s <= 0.05:
            if distance_m <= 20.0:
                return "threatening" if track_observations >= 2 and confidence >= 0.85 else "suspicious"
            if distance_m <= 40.0:
                return "suspicious"
            return "benign"

        engage_margin_s = breakthrough_time_s - time_to_engage_s
        if breakthrough_time_s <= max(5.0, time_to_engage_s + 1.0) or engage_margin_s <= 1.5:
            return "threatening"
        if breakthrough_time_s <= 15.0 or radial_closing_speed_m_s >= 0.5:
            return "suspicious"
        return "benign"

    def _apply_rule_based_threat_annotation(self, box: Any, threat_level: str) -> None:
        box.threat_level = threat_level
        box.threat_confidence = float(np.clip(float(box.conf), 0.0, 1.0))
        box.threat_score_benign = 1.0 if threat_level == "benign" else 0.0
        box.threat_score_suspicious = 1.0 if threat_level == "suspicious" else 0.0
        box.threat_score_threatening = 1.0 if threat_level == "threatening" else 0.0

    def _apply_model_threat_annotation(self, box: Any, track_key: int) -> None:
        prediction = self._latest_model_class_predictions.get(track_key)
        if prediction is None:
            return
        threat_level, confidence, probs = prediction
        # The rule level (already on the box) is a floor: the policy model may
        # raise it, never lower it.
        rule_level = box.threat_level
        if rule_level in THREAT_CLASS_NAMES and threat_level in THREAT_CLASS_NAMES:
            if THREAT_CLASS_NAMES.index(threat_level) < THREAT_CLASS_NAMES.index(rule_level):
                self.intent_stats["policy_downgrade_blocked"] += 1
                threat_level, confidence = rule_level, box.threat_confidence
        box.threat_level = threat_level
        box.threat_confidence = confidence
        box.threat_score_benign = float(probs[0]) if probs.shape[0] > 0 else None
        box.threat_score_suspicious = float(probs[1]) if probs.shape[0] > 1 else None
        box.threat_score_threatening = float(probs[2]) if probs.shape[0] > 2 else None

    def _annotate_boxes(self, msg: Any, decision: PlannerDecision) -> None:
        result_by_index = {result.box_index: result for result in decision.candidate_results}
        damages = [result.expected_total_damage for result in decision.candidate_results]
        min_damage = min(damages) if damages else 0.0
        max_damage = max(damages) if damages else 0.0

        for rank, result in enumerate(decision.candidate_results, start=1):
            box = msg.boxes[result.box_index]
            self._apply_model_threat_annotation(box, self._track_key(result.box_index, box))
            box.breakthrough_time_s = result.breakthrough_time_s
            box.time_to_engage_s = result.time_to_engage_s
            box.damage_weight = result.damage_weight
            box.engageable_now = result.engageable_now
            box.expected_damage_if_ignored = result.damage_weight if math.isfinite(result.breakthrough_time_s) else 0.0
            box.expected_total_damage_if_selected = result.expected_total_damage
            box.engagement_rank = rank
            if max_damage - min_damage <= _EPS:
                box.priority_score = 1.0
            else:
                box.priority_score = 1.0 - (
                    (result.expected_total_damage - min_damage) / (max_damage - min_damage)
                )

        for index, box in enumerate(msg.boxes):
            if index in result_by_index:
                continue
            self._apply_model_threat_annotation(box, self._track_key(index, box))
            if box.damage_weight is None:
                box.damage_weight = self._damage_weight_for_box(box)

        msg.swarm_expected_total_damage = (
            decision.expected_total_damage if decision.chosen_target_id is not None else None
        )

    def _clear_swarm_fields(self, box: Any) -> None:
        box.threat_level = None
        box.threat_confidence = None
        box.threat_score_benign = None
        box.threat_score_suspicious = None
        box.threat_score_threatening = None
        box.priority_score = None
        box.engagement_rank = None
        box.breakthrough_time_s = None
        box.time_to_engage_s = None
        box.engageable_now = None
        box.expected_damage_if_ignored = None
        box.expected_total_damage_if_selected = None

    def _clip_norm(self, value: float, max_value: float) -> float:
        if not math.isfinite(float(value)):
            return 1.0
        return float(np.clip(float(value) / max(max_value, 1e-6), 0.0, 1.0))

    def _signed_norm(self, value: float, max_abs: float) -> float:
        return float(np.clip(float(value) / max(max_abs, 1e-6), -1.0, 1.0))
