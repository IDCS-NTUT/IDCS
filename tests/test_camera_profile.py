"""controller.camera overrides gains for the camera source only (bench 2026-11-25)."""
from pathlib import Path

import pytest

from common.config import ConfigError, load_config_bundle, resolve_config_paths
from common.config_schema import validate_fields
from jetson.control.resident import ResidentControlProfile


def _base():
    return load_config_bundle(resolve_config_paths("configs/base")).mutable_copy()


def test_base_camera_gains_are_camera_only():
    # User 2026-11-26: "lower it to yaw 1 pitch 2 ... in camera mode only"; SIM HIL keeps 1.2 / 5.0.
    data = _base()
    camera = ResidentControlProfile.camera_from_config(data)
    sim_hil = ResidentControlProfile.real_from_config(data, source_clock='pc_monotonic')
    assert (camera.yaw_kp, camera.pitch_kp) == (4.0, 3.0)   # 2026-11-30 (camera ROI steps after the timing fix)
    assert (sim_hil.yaw_kp, sim_hil.pitch_kp) == (1.2, 5.0)


def test_without_camera_section_camera_profile_equals_shared_real_profile():
    data = _base()
    data['controller'].pop('camera', None)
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


def test_gain_keys_are_applied_by_the_agent_at_the_next_enable_not_by_a_restart():
    # Settings > Gains (user 2026-11-26): hot for the resident agent, not consumed by the controller unit.
    from common.live_config import RESIDENT_PROFILE_KEYS, supports_hot, uses_key
    for key in ('controller.camera.pitch_kp', 'controller.camera.yaw_kp', 'controller.pitch_kp',
                'controller.feedforward_scale', 'controller.hil_rate_limit_rad_s'):
        assert supports_hot('jetson.resident_operator', key, topology='resident'), key
        assert uses_key('jetson.resident_operator', key), key
        assert not uses_key('jetson.control.resident_runtime', key), key
    assert not supports_hot('jetson.resident_operator', 'controller.coast_s', topology='resident')
    assert 'controller.camera' in RESIDENT_PROFILE_KEYS


def test_agent_rebuilds_profiles_for_the_next_transition():
    import threading
    from types import SimpleNamespace as NS
    from jetson.resident_operator import ResidentOperatorAgent
    data = _base()
    runtime = NS(lock=threading.Lock(), camera_profile=None,
                 hardware_sim_profile=ResidentControlProfile.real_from_config(data, source_clock='pc_monotonic'))
    agent = ResidentOperatorAgent.__new__(ResidentOperatorAgent); agent.runtime = runtime
    data['controller']['camera'] = dict(yaw_kp=1.5, pitch_kp=3.0); data['controller']['pitch_kp'] = 4.0
    agent.apply_profile_config(data)
    assert (runtime.camera_profile.yaw_kp, runtime.camera_profile.pitch_kp) == (1.5, 3.0)
    assert runtime.hardware_sim_profile.pitch_kp == 4.0 and runtime.hardware_sim_profile.yaw_kp == 1.2
    runtime.hardware_sim_profile = None            # HIL capability off: only the camera profile exists
    agent.apply_profile_config(data)
    assert runtime.hardware_sim_profile is None


def test_menu_gains_group():
    import sys, types
    sys.modules.setdefault('smbus', types.SimpleNamespace(SMBus=object))
    from rpi.display import config_menu as cm
    assert cm.GROUPS[5] == 'Gains'
    for key in cm.GAIN_KEYS:
        assert cm.band_key(key) == key
    assert list(cm.EDIT_BANDS)[:4][0] == 'controller.rate_limit_rad_s'  # positional groups unchanged
    assert cm.EDIT_BANDS['controller.camera.pitch_kp'][1] >= 1          # schema minimum for Kp


def test_resident_agent_registers_the_gain_keys_as_hot():
    source = Path('jetson/operator_agent.py').read_text()
    assert 'hot = ("operator.lock_lost_s", *RESIDENT_PROFILE_KEYS)' in source
    assert 'agent.apply_profile_config(prepared[1])' in source



def test_camera_fov_and_gains_are_in_base_and_sim_sessions_use_the_sim_camera():
    # 2026-11-29: real camera 77.3 x 48.5 (1.25 mrad/px), SIM renderer 135 x 73; gains moved from overlays to base.
    import yaml
    from jetson.control.resident_runtime import sim_control_config
    from common.control import ControlConfig
    data = _base()
    assert data['camera']['intrinsics']['fov_deg'] == {'h': 77.3, 'v': 48.5}
    assert {k: data['controller']['camera'][k] for k in ('yaw_kp', 'pitch_kp', 'feedforward_scale', 'predict')} == \
        {'yaw_kp': 4.0, 'pitch_kp': 3.0, 'feedforward_scale': 0.5, 'predict': 1.0}
    scene = yaml.safe_load(Path('configs/sim/v2_scene.yaml').read_text())['sim']['camera']
    assert (data['sim']['camera']['fov_x_deg'], data['sim']['camera']['fov_y_deg']) == (scene['fov_x_deg'], scene['fov_y_deg'])
    real = ControlConfig.from_raw_config(data, (1280, 720)); sim = sim_control_config(data)
    assert abs(1000 / real.fy_px - 1.25) < 0.1          # ~1.25 mrad/px at the centre
    assert sim.fy_px < real.fy_px and sim.fx_px < real.fx_px   # the SIM camera is wider


def test_controller_owner_picks_the_sim_camera_for_sim_sessions():
    source = Path('jetson/control/resident_runtime.py').read_text()
    assert "self.control_sim if command.selection.source=='sim' else self.control" in source
    assert 'control_sim=control_sim' in source
