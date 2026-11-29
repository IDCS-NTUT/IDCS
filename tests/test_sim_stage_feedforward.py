"""SIM feedforward camera pose = the rendered stage (pose source 'stage', 2026-11-29).

Since the SIM stage model (jetson.motion.stage_plant) the SIM image shows the stage, not the motor; with the motor
pose the feedforward would read the stage's lag/gain as target motion -- the camera's encoder-feedforward fault,
reintroduced in SIM. The bridge's render stream carries the exact drawn pose: the SIM counterpart of the stage IMU.
"""
from __future__ import annotations

from pathlib import Path

from jetson.control.resident import ResidentControlProfile
from jetson.control.timing import ClockBounds
from jetson.control.video_feedforward import VideoTargetRateEstimator
from tests.test_control_stage_pose import _cam, _obs


def _run(source: str, *, stage_until_s: float = 9.0, ratio: float = 0.85):
    """Motor still 1.2 s, then a 0.2 rad/s yaw ramp; the drawn stage turns ``ratio`` x the motor (SIM stage model);
    a static target at world yaw 0.1. The bearing is measured from the stage (the image)."""
    est = VideoTargetRateEstimator(pose_source=source)
    start, ramp_at = 1_000_000_000, 2_200_000_000
    results, frame = [], 0
    for step in range(0, 260):
        t = start + step * 10_000_000
        motor = 0.2 * (t - ramp_at) / 1e9 if t >= ramp_at else 0.0
        if step % 2 == 0:
            est.observe_cam_state(_cam(t, motor))                      # encoder / motor pose
        if t <= start + stage_until_s * 1e9:
            est.observe_stage_pose(t, ratio * motor, 0.0)              # render stream: the drawn stage
        capture = t - 60_000_000
        if step % 2 == 0 and capture >= ramp_at + 100_000_000:
            frame += 1
            stage_at_capture = ratio * 0.2 * (capture - ramp_at) / 1e9
            obs = _obs(frame, capture, 0.1 - stage_at_capture)
            results.append(est.estimate(obs, ClockBounds(0, 0, obs.created_monotonic_ns, 0.0)))
    return est, results


def test_stage_pose_removes_the_false_target_rate_the_motor_pose_creates_in_sim():
    est, res = _run('stage')
    tail = [r for r in res[-10:] if r.valid]
    assert est.active_source == 'stage' and tail and all(r.pose_source == 'stage' for r in tail)
    assert max(abs(r.yaw_rate_rad_s) for r in tail) < 0.01
    _, enc = _run('encoder')
    tail = [r for r in enc[-10:] if r.valid]
    assert tail and min(abs(r.yaw_rate_rad_s) for r in tail) > 0.02     # 0.15 x 0.2 rad/s read as target motion


def test_stale_stage_stream_falls_back_to_the_encoders():
    est, res = _run('stage', stage_until_s=1.8)
    assert est.active_source == 'encoder' and res[-1].pose_source == 'encoder'


def test_only_the_stage_source_takes_stage_poses():
    assert VideoTargetRateEstimator(pose_source='imu').observe_stage_pose(1, 0.0, 0.0) is False
    assert VideoTargetRateEstimator(pose_source='encoder').observe_stage_pose(1, 0.0, 0.0) is False


def test_base_config_sim_and_sim_hil_use_the_stage_and_the_camera_keeps_the_imu():
    from common.config import load_config_bundle, resolve_config_paths
    data = load_config_bundle(resolve_config_paths('configs/base')).data
    sim = ResidentControlProfile.from_config(dict(controller=data['controller']['sim']), source_clock='pc_monotonic')
    hil = ResidentControlProfile.sim_hil_from_config(data)
    cam = ResidentControlProfile.camera_from_config(data)
    assert (sim.feedforward_pose_source, hil.feedforward_pose_source, cam.feedforward_pose_source) == \
        ('stage', 'stage', 'imu')
    assert hil.yaw_kp == ResidentControlProfile.real_from_config(data, source_clock='pc_monotonic').yaw_kp
    assert sim.core(active=False).feedforward._stage_stream and not cam.core(active=False).feedforward._stage_stream


def test_controller_runtime_and_operator_wiring():
    rt = Path('jetson/control/resident_runtime.py').read_text()
    assert "default='tcp://127.0.0.1:5577'" in rt and "owner.session.stage_pose(MotionPose" in rt
    op = Path('jetson/resident_operator.py').read_text()
    assert op.count('ResidentControlProfile.sim_hil_from_config(') == 2
    assert '--render-pose-export tcp://0.0.0.0:5577' in Path('deploy/resident-systemd/jetson/idcs-bridge.service').read_text()
