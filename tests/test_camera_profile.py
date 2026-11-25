"""controller.camera overrides gains for the camera source only (bench 2026-11-25)."""
from pathlib import Path

import pytest

from common.config import ConfigError, load_config_bundle, resolve_config_paths
from common.config_schema import validate_fields
from jetson.control.resident import ResidentControlProfile


def _base():
    return load_config_bundle(resolve_config_paths("configs/base")).mutable_copy()


def test_without_camera_section_camera_profile_equals_shared_real_profile():
    data = _base()
    assert 'camera' not in data['controller']
    camera = ResidentControlProfile.camera_from_config(data)
    shared = ResidentControlProfile.real_from_config(data, source_clock='jetson_monotonic')
    assert camera == shared
    # the real-motor speed limit applies to camera real / SIM HIL only (user 2026-11-25: 0.5 rad/s)
    assert camera.rate_limit == data['controller']['hil_rate_limit_rad_s'] == 0.5
    assert ResidentControlProfile.from_config(data, source_clock='pc_monotonic').rate_limit == data['controller']['rate_limit_rad_s']


def test_camera_section_changes_camera_profile_only():
    data = _base()
    data['controller']['camera'] = dict(pitch_kp=3.0, feedforward_scale=0.5)
    camera = ResidentControlProfile.camera_from_config(data)
    hardware_sim = ResidentControlProfile.from_config(data, source_clock='pc_monotonic')
    assert (camera.pitch_kp, camera.feedforward_scale) == (3.0, 0.5)
    assert camera.yaw_kp == hardware_sim.yaw_kp == data['controller']['yaw_kp']
    assert (hardware_sim.pitch_kp, hardware_sim.feedforward_scale) == (
        data['controller']['pitch_kp'], data['controller']['feedforward_scale'])
    assert camera.source_clock == 'jetson_monotonic' and camera.digest != hardware_sim.digest
    assert 'camera' in data['controller']  # the caller's configuration is not mutated


def test_camera_keys_are_registered_and_range_checked():
    validate_fields({'controller': {'camera': {'pitch_kp': 3.0, 'feedforward_scale': 0.5, 'predict': 0.5,
                                               'yaw_kp': 1.2, 'feedforward_accel_sigma_rad_s2': 8.0}}}, overlay=True)
    with pytest.raises(ConfigError):
        validate_fields({'controller': {'camera': {'feedforward_scale': 1.5}}}, overlay=True)
    with pytest.raises(ConfigError):
        validate_fields({'controller': {'camera': {'rate_limit_rad_s': 0.5}}}, overlay=True)


def test_per_axis_acceleration_defaults_to_shared_and_reaches_each_axis_pid(monkeypatch):
    # Bench 2026-11-25: yaw stalls above ~1 rad/s^2, pitch at 1 rad/s^2 limit-cycles: separate limits per axis.
    from dataclasses import asdict
    import jetson.control.resident as resident
    seen = []
    real = resident.BasicPID
    monkeypatch.setattr(resident, 'BasicPID', lambda yaw, pitch: seen.append((yaw, pitch)) or real(yaw, pitch))
    data = _base()
    for key in ('yaw_accel_limit_rad_s2', 'pitch_accel_limit_rad_s2'):  # base sets them since 2026-11-25
        data['controller'].pop(key, None)
    shared = ResidentControlProfile.from_config(data, source_clock='jetson_monotonic')
    assert shared.yaw_acceleration_limit is None and shared.pitch_acceleration_limit is None
    shared.core(active=False)
    assert [a.acceleration_limit_rad_s2 for a in seen[-1]] == [shared.acceleration_limit] * 2
    data['controller'].update(yaw_accel_limit_rad_s2=1.0, pitch_accel_limit_rad_s2=2.0)
    split = ResidentControlProfile.from_config(data, source_clock='jetson_monotonic')
    split.core(active=False)
    assert [a.acceleration_limit_rad_s2 for a in seen[-1]] == [1.0, 2.0]
    assert split.digest != shared.digest
    assert ResidentControlProfile(**asdict(split)) == split  # the controller rebuilds it from the dict form
    with pytest.raises(ValueError):
        ResidentControlProfile(pitch_acceleration_limit=0.0)
    validate_fields({'controller': {'yaw_accel_limit_rad_s2': 1.0, 'pitch_accel_limit_rad_s2': 2.0,
                                    'camera': {'pitch_accel_limit_rad_s2': 2.5}}}, overlay=True)


def test_soft_deadband_holds_inside_and_grows_from_zero_outside(monkeypatch):
    # Bench 2026-11-25: real drives step on tiny sub-RPM commands; detector noise ~10 mrad.
    from jetson.control.pid import AxisPIDConfig, BasicPID
    cfg = AxisPIDConfig(5.0, 1.0, 0.0, 1.0, 1.0, 100.0, deadband_rad=0.01)
    pid = BasicPID(cfg, cfg)
    inside = pid._axis(0, 0.008, 0.0, 0.0, 0.02)
    assert inside.proportional_rad_s == 0.0 and inside.integral_rad_s == 0.0
    outside = pid._axis(1, -0.03, 0.0, 0.0, 0.02)
    assert outside.proportional_rad_s == pytest.approx(5.0 * -0.02)  # Kp x (|e| - deadband), sign kept
    with pytest.raises(ValueError):
        AxisPIDConfig(5.0, 0.0, 0.0, 0.0, 1.0, 1.0, deadband_rad=-0.01)
    import jetson.control.resident as resident
    seen = []
    real = resident.BasicPID
    monkeypatch.setattr(resident, 'BasicPID', lambda yaw, pitch: seen.append((yaw, pitch)) or real(yaw, pitch))
    data = _base(); data['controller'].update(yaw_deadband_rad=0.01, pitch_deadband_rad=0.015)
    ResidentControlProfile.from_config(data, source_clock='jetson_monotonic').core(active=False)
    assert [a.deadband_rad for a in seen[-1]] == [0.01, 0.015]
    validate_fields({'controller': {'yaw_deadband_rad': 0.01, 'camera': {'pitch_deadband_rad': 0.01}}}, overlay=True)


def test_resident_operator_builds_the_camera_profile_from_the_camera_section():
    source = Path('jetson/resident_operator.py').read_text()
    assert 'camera_profile=ResidentControlProfile.camera_from_config(' in source
