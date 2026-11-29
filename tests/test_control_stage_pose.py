"""Feedforward camera pose from the stage IMU (2026-11-29): the stage gyro, not the motor encoders, must cancel
the image motion of a static target; the encoders stay the fallback and the signs are checked online."""
from __future__ import annotations

import pytest

from common.schemas import (
    CamState, ControlGimbalObservation, ControlObservation,
    ControlSafetyObservation, ControlTargetObservation,
    ControlTransportObservation,
)
from jetson.control.resident import ResidentControlProfile
from jetson.control.stage_pose import ImuStagePose, StagePoseConfig
from jetson.control.timing import ClockBounds
from jetson.control.video_feedforward import VideoTargetRateEstimator

LEVEL = (0.0, 0.0, 1.0)          # accelerometer at rest, stage level
BIAS = (0.01, -0.02, 0.005)       # gyro bias (rad/s)


def _gyro_for(yaw_rate: float) -> tuple[float, float, float]:
    """Raw gyro that the default mount maps to this controller yaw rate (yaw_sign -1, gz at level)."""
    return (BIAS[0], BIAS[1], BIAS[2] - yaw_rate)


def _cam(t_ns: int, yaw: float, pitch: float = 0.0) -> CamState:
    return CamState(frame_id=t_ns // 1_000_000, src_ts_ms=0, state_monotonic_ns=t_ns,
                    pan_sample_monotonic_ns=t_ns, tilt_sample_monotonic_ns=t_ns, pan=yaw, tilt=pitch)


def _obs(frame_id: int, capture_ns: int, bearing_yaw: float) -> ControlObservation:
    return ControlObservation(
        sequence=frame_id, created_monotonic_ns=capture_ns + 60_000_000,
        source_frame_id=frame_id, source_time_ns=capture_ns,
        source_clock_domain="pc_monotonic", source_identity_verified=True,
        target=ControlTargetObservation(
            valid=True, track_id=1, target_center_px=(640.0, 360.0),
            aim_reference_px=(640.0, 360.0), pixel_error=(0.0, 0.0),
            bearing_error_rad=(bearing_yaw, 0.0),
        ),
        gimbal=ControlGimbalObservation(valid=False),
        transport=ControlTransportObservation(),
        safety=ControlSafetyObservation(valid=False, auto_allowed=False, manual_active=False,
                                        emergency_active=False),
    )


def _run(source: str, *, imu_until_s: float = 9.0, ratio: float = 1 / 0.72):
    """Stage still 1.2 s, then a 0.2 rad/s yaw ramp. The encoder reads ``ratio`` x the stage angle (pitch-rework
    style transmission error); the static target sits at world yaw 0.1. Returns (estimator, estimates)."""
    est = VideoTargetRateEstimator(pose_source=source)
    start, ramp_at = 1_000_000_000, 2_200_000_000
    results, frame = [], 0
    for step in range(0, 260):                      # 10 ms steps to 3.6 s
        t = start + step * 10_000_000
        moving = t >= ramp_at
        stage = 0.2 * (t - ramp_at) / 1e9 if moving else 0.0
        if t <= start + imu_until_s * 1e9:
            est.observe_imu(t, LEVEL, _gyro_for(0.2 if moving else 0.0))
        if step % 2 == 0:
            est.observe_cam_state(_cam(t, stage * ratio))
        capture = t - 60_000_000                      # decide on the frame captured 60 ms ago
        if step % 2 == 0 and capture >= ramp_at + 100_000_000:
            frame += 1
            stage_at_capture = 0.2 * (capture - ramp_at) / 1e9
            obs = _obs(frame, capture, 0.1 - stage_at_capture)
            results.append(est.estimate(obs, ClockBounds(0, 0, obs.created_monotonic_ns, 0.0)))
    return est, results


def test_stage_pose_waits_for_bias_then_integrates_in_controller_convention() -> None:
    pose = ImuStagePose()
    t = 1_000_000_000
    for step in range(100):                          # 1 s still: bias learned after 0.4 s window + 0.5 s
        if step % 2 == 0:
            pose.observe_encoder(t + step * 10_000_000, 0.3, 0.0)
        out = pose.observe_imu(t + step * 10_000_000, LEVEL, BIAS)
        if step < 85:
            assert out is None
    assert pose.bias_ready
    t1 = t + 100 * 10_000_000
    for step in range(50):                           # 0.5 s at +0.2 rad/s
        sample = pose.observe_imu(t1 + step * 10_000_000, LEVEL, _gyro_for(0.2))
    assert sample is not None
    assert sample[1] == pytest.approx(0.3 + 0.2 * 0.49, abs=0.003)   # anchored at the encoder yaw
    assert sample[2] == pytest.approx(0.0, abs=1e-6)
    assert pose.generation == 1 and pose.sign_fault is None


def test_imu_gap_restarts_integration_as_a_new_generation() -> None:
    pose = ImuStagePose()
    t = 1_000_000_000
    for step in range(100):
        if step % 2 == 0:
            pose.observe_encoder(t + step * 10_000_000, 0.0, 0.0)
        pose.observe_imu(t + step * 10_000_000, LEVEL, BIAS)
    g = pose.generation
    pose.observe_imu(t + 100 * 10_000_000 + 80_000_000, LEVEL, BIAS)   # 90 ms gap
    assert pose.generation == g + 1


def test_imu_rate_opposing_the_encoder_disables_the_stage_pose() -> None:
    pose = ImuStagePose(StagePoseConfig(yaw_sign=1.0))                 # wrong sign on purpose
    t = 1_000_000_000
    for step in range(120):
        if step % 2 == 0:
            pose.observe_encoder(t + step * 10_000_000, 0.0, 0.0)
        pose.observe_imu(t + step * 10_000_000, LEVEL, BIAS)
    t1 = t + 120 * 10_000_000
    out = None
    for step in range(150):                          # encoder +0.2 rad/s, IMU maps to -0.2 rad/s
        tt = t1 + step * 10_000_000
        if step % 2 == 0:
            pose.observe_encoder(tt, 0.2 * step * 0.01, 0.0)
        out = pose.observe_imu(tt, LEVEL, _gyro_for(0.2))
    assert pose.sign_fault is not None and 'yaw' in pose.sign_fault
    assert out is None


def test_imu_pose_removes_false_target_rate_that_the_encoder_pose_creates() -> None:
    est, imu_results = _run('imu')
    assert est.active_source == 'imu'
    tail = [r for r in imu_results[-10:] if r.valid]
    assert tail and all(r.pose_source == 'imu' for r in tail)
    assert max(abs(r.yaw_rate_rad_s) for r in tail) < 0.01
    _, enc_results = _run('encoder')
    tail = [r for r in enc_results[-10:] if r.valid]
    assert tail and all(r.pose_source == 'encoder' for r in tail)
    # world = 1.39*stage + 0.1 - stage -> the static target "moves" at 0.39 x 0.2 rad/s
    assert min(abs(r.yaw_rate_rad_s) for r in tail) > 0.05


def test_stale_imu_falls_back_to_the_encoder_and_restarts_the_filter() -> None:
    est, results = _run('imu', imu_until_s=1.8)      # IMU stops 0.4 s into the ramp
    assert est.active_source == 'encoder'
    assert results[-1].pose_source == 'encoder'
    sources = [r.pose_source for r in results if r.valid]
    assert 'imu' in sources and sources[-1] == 'encoder'


def test_camera_profile_reads_the_pose_source_and_sim_keeps_the_encoders() -> None:
    controller = dict(yaw_kp=2.0, pitch_kp=2.0, rate_limit_rad_s=0.8, max_travel_rad=3.0,
                      camera=dict(feedforward_pose_source='imu'))
    camera = ResidentControlProfile.camera_from_config(dict(controller=controller, gimbal={}))
    assert camera.feedforward_pose_source == 'imu'
    assert camera.core(active=False).feedforward.stage is not None
    sim = ResidentControlProfile.real_from_config(dict(controller=controller, gimbal={}),
                                                  source_clock='pc_monotonic')
    assert sim.feedforward_pose_source == 'encoder'
    assert sim.core(active=False).feedforward.stage is None
    with pytest.raises(ValueError):
        ResidentControlProfile(feedforward_pose_source='gyro')
