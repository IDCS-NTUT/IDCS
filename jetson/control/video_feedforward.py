"""Causal video target-rate estimator with frame-time camera-pose alignment.

This module has no socket or motor authority. It does not invent PC/Jetson
clock bounds, exposure times, encoder samples, or missing target measurements.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from common.schemas import CamState, ControlObservation
from jetson.control.feedforward import TargetRateKalman
import logging

from jetson.control.pose_history import CameraPoseHistory
from jetson.control.stage_pose import ImuStagePose, StagePoseConfig
from jetson.control.timing import ClockBounds


@dataclass(frozen=True)
class VideoFeedforwardEstimate:
    valid: bool
    reason: str
    yaw_rate_rad_s: float = 0.0
    pitch_rate_rad_s: float = 0.0
    capture_midpoint_ns: int | None = None
    clock_width_ns: int | None = None
    capture_camera_pose_rad: tuple[float, float] | None = None
    measured_target_world_rad: tuple[float, float] | None = None
    # Latency compensation: predicted target world angle and camera angle at
    # capture + predict * (decision - capture); their difference replaces the
    # raw frame bearing as the PID error when available.
    prediction_ns: int | None = None
    predicted_target_world_rad: tuple[float, float] | None = None
    predicted_bearing_error_rad: tuple[float, float] | None = None
    # Which camera pose the target world angle used: 'encoder' (motor) or 'imu' (stage gyro).
    pose_source: str = "encoder"


log = logging.getLogger(__name__)


class VideoTargetRateEstimator:
    def __init__(
        self, *, max_sample_age_s: float = 0.15,
        accel_sigma_rad_s2: float = 0.4,
        source_clock_domain: str = "pc_monotonic",
        pose_source: str = "encoder",
        stage_pose_config: StagePoseConfig | None = None,
    ) -> None:
        if pose_source not in ("encoder", "imu", "stage"):
            raise ValueError("pose source must be 'encoder', 'imu' or 'stage'")
        self._source_clock_domain = source_clock_domain
        # Camera pose for the target's world angle. 'imu' (camera source, 2026-11-29): the stage gyro, because
        # the motor encoders lead the stage (drive compliance) and pitch turns 0.72x the motor; the encoders stay
        # the fallback whenever the stage pose is not fresh or not trusted. SIM sessions use the encoders (the
        # SIM image is rendered from them).
        self._encoder_history = CameraPoseHistory()
        self._imu_history = CameraPoseHistory()
        self.stage = ImuStagePose(stage_pose_config) if pose_source == "imu" else None
        # 'stage' (SIM, 2026-11-29): the pose the SIM renderer draws (bridge render stream = the camera stage of the
        # SIM stage model, jetson.motion.stage_plant), absolute, so the SIM feedforward sees what the SIM camera saw
        # -- the SIM counterpart of the stage IMU. Encoders stay the fallback while it is not fresh.
        self._stage_stream = pose_source == "stage"
        self._imu_generation: int | None = None
        self.active_source = "encoder"
        # Match the video PID capture-age gate. Older observations cannot
        # contribute FF even if the Kalman state remains numerically stable.
        self._yaw = TargetRateKalman(max_sample_age_s=max_sample_age_s,
                                     acceleration_sigma_rad_s2=accel_sigma_rad_s2)
        self._pitch = TargetRateKalman(max_sample_age_s=max_sample_age_s,
                                       acceleration_sigma_rad_s2=accel_sigma_rad_s2)
        self._last_frame_id: int | None = None

    @property
    def pose_history(self) -> CameraPoseHistory:
        return self._imu_history if self.active_source in ("imu", "stage") else self._encoder_history

    def _select_source(self, now_ns: int) -> None:
        """Use the stage pose while it is trusted and fresh; any switch restarts the target filter, because
        the two pose frames differ by an offset (a world-angle step would read as target motion)."""
        wanted = "encoder"
        stage = self.stage
        if self._stage_stream and self._imu_history._yaw.samples:
            if 0 <= now_ns - self._imu_history._yaw.samples[-1][0] <= self.STAGE_STREAM_MAX_GAP_NS:
                wanted = "stage"
        elif stage is not None and stage.sign_fault is None and self._imu_history._yaw.samples:
            newest = self._imu_history._yaw.samples[-1][0]
            if 0 <= now_ns - newest <= stage.config.max_sample_gap_ns:
                wanted = "imu"
        if wanted != self.active_source:
            log.info("feedforward pose source %s -> %s", self.active_source, wanted)
            self.active_source = wanted
            self._yaw.reset()
            self._pitch.reset()

    STAGE_STREAM_MAX_GAP_NS = 100_000_000

    def observe_stage_pose(self, t_ns: int, yaw: float, pitch: float) -> bool:
        """One absolute stage pose (pose source 'stage'); True when it extended the stage pose history."""
        if not self._stage_stream:
            return False
        return self._imu_history.observe_axes(t_ns, yaw, t_ns, pitch)

    def observe_imu(self, t_ns: int, acc, gyro) -> bool:
        """Feed one stage-IMU sample; True when it extended the stage pose history."""
        if self.stage is None:
            return False
        sample = self.stage.observe_imu(t_ns, acc, gyro)
        if sample is None:
            return False
        if self.stage.generation != self._imu_generation:
            # Integration restarted (gap or first sample): a new relative frame.
            self._imu_generation = self.stage.generation
            self._imu_history.reset()
            if self.active_source == "imu":
                self._yaw.reset()
                self._pitch.reset()
        t, yaw, pitch = sample
        return self._imu_history.observe_axes(t, yaw, t, pitch)

    def reset(self) -> None:
        self._encoder_history.reset()
        self._imu_history.reset()
        self._imu_generation = None
        self._yaw.reset()
        self._pitch.reset()
        self._last_frame_id = None

    def coast(
        self, observation: ControlObservation, *, track_id: int | None, max_age_s: float,
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """Predicted (bearing error, target rate) for ``track_id`` with no detection.

        The target is predicted in world angles from its last estimate and
        compared with the measured camera angle now, so camera rotation during
        the gap does not disturb it (the image-space tracker loses targets
        exactly while the camera turns). None when there is no fresh-enough
        estimate for that track.
        """
        gimbal = observation.gimbal
        now_ns = observation.created_monotonic_ns
        self._select_source(now_ns)
        if (track_id is None or gimbal.yaw_rad is None or gimbal.pitch_rad is None
                or self._yaw.track_id != track_id or self._pitch.track_id != track_id):
            return None
        yaw = self._yaw.predict(decision_ns=now_ns, max_age_s=max_age_s)
        pitch = self._pitch.predict(decision_ns=now_ns, max_age_s=max_age_s)
        if not yaw.valid or not pitch.valid:
            return None
        camera = (gimbal.yaw_rad, gimbal.pitch_rad)
        if self.active_source == "imu":
            camera = self._imu_history.pose_at_or_latest(now_ns)
            if camera is None:
                return None
        return ((yaw.position_rad - camera[0], pitch.position_rad - camera[1]),
                (yaw.rate_rad_s, pitch.rate_rad_s))

    def observe_cam_state(self, state: CamState) -> bool:
        if self.stage is not None:
            times = [t for t in (state.pan_sample_monotonic_ns, state.tilt_sample_monotonic_ns) if t is not None]
            if times:
                self.stage.observe_encoder(max(times), state.pan, state.tilt)
        return self._encoder_history.observe(state)

    def estimate(
        self, observation: ControlObservation, clock: ClockBounds | None,
        *, predict: float = 0.0,
    ) -> VideoFeedforwardEstimate:
        if not math.isfinite(predict) or not 0.0 <= predict <= 1.0:
            raise ValueError("predict must be in [0, 1]")
        self._select_source(observation.created_monotonic_ns)
        if clock is None:
            return VideoFeedforwardEstimate(False, "clock_unavailable")
        if observation.source_identity_verified is not True:
            return VideoFeedforwardEstimate(False, "frame_identity_unverified")
        if observation.source_clock_domain != self._source_clock_domain:
            return VideoFeedforwardEstimate(False, "source_clock_domain_invalid")
        if observation.source_frame_id is None or observation.source_time_ns is None:
            return VideoFeedforwardEstimate(False, "source_frame_time_missing")
        target = observation.target
        if not target.valid or target.track_id is None or target.bearing_error_rad is None:
            return VideoFeedforwardEstimate(False, "target_invalid")
        if self._last_frame_id is not None and observation.source_frame_id < self._last_frame_id:
            self._yaw.reset()
            self._pitch.reset()
            return VideoFeedforwardEstimate(False, "source_frame_regressed")
        try:
            capture = clock.map_pc_event(
                observation.source_time_ns,
                jetson_now_ns=observation.created_monotonic_ns,
            )
        except ValueError:
            return VideoFeedforwardEstimate(False, "capture_clock_mapping_invalid")
        pose, reason = self.pose_history.at(capture)
        if pose is None:
            return VideoFeedforwardEstimate(False, reason)
        camera_pose = (pose.yaw_rad, pose.pitch_rad)
        world_measurement = (
            pose.yaw_rad + target.bearing_error_rad[0],
            pose.pitch_rad + target.bearing_error_rad[1],
        )
        if observation.source_frame_id != self._last_frame_id:
            self._yaw.observe(
                track_id=target.track_id,
                angle_rad=world_measurement[0],
                sample_ns=pose.capture_midpoint_ns,
            )
            self._pitch.observe(
                track_id=target.track_id,
                angle_rad=world_measurement[1],
                sample_ns=pose.capture_midpoint_ns,
            )
            self._last_frame_id = observation.source_frame_id
        yaw = self._yaw.estimate(
            decision_ns=observation.created_monotonic_ns, track_id=target.track_id,
        )
        pitch = self._pitch.estimate(
            decision_ns=observation.created_monotonic_ns, track_id=target.track_id,
        )
        if not yaw.valid or not pitch.valid:
            return VideoFeedforwardEstimate(
                False, yaw.reason if not yaw.valid else pitch.reason,
                capture_midpoint_ns=pose.capture_midpoint_ns,
                clock_width_ns=pose.timing_width_ns,
                capture_camera_pose_rad=camera_pose,
                measured_target_world_rad=world_measurement,
            )
        prediction = self._predict(
            predict, pose.capture_midpoint_ns, observation.created_monotonic_ns,
            camera_pose, (yaw.position_rad, pitch.position_rad),
            (yaw.rate_rad_s, pitch.rate_rad_s),
        )
        return VideoFeedforwardEstimate(
            True, "ready", yaw.rate_rad_s, pitch.rate_rad_s,
            pose.capture_midpoint_ns, pose.timing_width_ns,
            camera_pose, world_measurement, *prediction, pose_source=self.active_source,
        )

    def _predict(
        self, predict: float, capture_ns: int, decision_ns: int,
        capture_pose: tuple[float, float],
        target_at_decision: tuple[float, float],
        rate: tuple[float, float],
    ) -> tuple[int | None, tuple[float, float] | None, tuple[float, float] | None]:
        """Target and camera at capture + predict * age (constant velocity)."""
        if predict <= 0.0 or decision_ns < capture_ns:
            return None, None, None
        eval_ns = capture_ns + round(predict * (decision_ns - capture_ns))
        back_s = (decision_ns - eval_ns) / 1e9
        target = (target_at_decision[0] - rate[0] * back_s,
                  target_at_decision[1] - rate[1] * back_s)
        # Camera angle at eval time from measured samples; beyond the newest
        # sample the newest measured pose is held (no extrapolation).
        camera = self.pose_history.pose_at_or_latest(eval_ns) or capture_pose
        bearing = (target[0] - camera[0], target[1] - camera[1])
        return eval_ns, target, bearing

