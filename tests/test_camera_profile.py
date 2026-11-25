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
    shared = ResidentControlProfile.from_config(data, source_clock='jetson_monotonic')
    assert camera == shared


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


def test_resident_operator_builds_the_camera_profile_from_the_camera_section():
    source = Path('jetson/resident_operator.py').read_text()
    assert 'camera_profile=ResidentControlProfile.camera_from_config(' in source
