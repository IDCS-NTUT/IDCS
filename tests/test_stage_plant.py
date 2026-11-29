"""SIM stage truth (jetson.motion.stage_plant; sysid 2026-11-29): the SIM image shows the camera stage, not the motor."""
import math
from pathlib import Path

import pytest

from jetson.motion.stage_plant import StagePlant


def run(plant, motor, dt_ms=5):
    return [plant.update(int(i * dt_ms * 1e6), y, p) for i, (y, p) in enumerate(motor)]


def test_off_is_the_motor():
    s = StagePlant()
    assert not s.enabled and s.update(0, 0.3, -0.1) == (0.3, -0.1, 0.0, 0.0)


def test_yaw_play_stands_still_inside_the_gap_then_follows():
    s = StagePlant(yaw_play_rad=0.07)
    out = run(s, [(0.001 * i, 0.0) for i in range(100)])              # motor 0 -> 0.099 rad
    yaw = [o[0] for o in out]
    assert yaw[30] == pytest.approx(0.0)                              # inside the half gap (35 mrad): still
    assert yaw[-1] == pytest.approx(0.099 - 0.035, abs=1e-9)          # then motor - half gap
    # reverse (clock continues): a full 70 mrad of dead travel before the stage moves back
    back = [s.update(int((100 + i) * 5e6), 0.099 - 0.001 * i, 0.0) for i in range(100)]
    assert back[60][0] == pytest.approx(0.064, abs=1e-9)              # motor 0.039: still inside the gap
    assert back[-1][0] == pytest.approx(0.0 + 0.035, abs=1e-9)        # motor 0.000: stage = motor + half gap


def test_pitch_gain_delay_and_lag():
    s = StagePlant(pitch_gain=0.9, pitch_delay_s=0.015, pitch_lag_s=0.04)
    out = run(s, [(0.0, 0.0)] * 10 + [(0.0, 0.1)] * 200)
    assert out[11][1] == pytest.approx(0.0)                           # still delayed 15 ms after the step
    assert out[-1][1] == pytest.approx(0.09, abs=1e-4)                # settles at gain x motor
    assert 0.0 < out[25][1] < 0.09


def test_base_config_turns_it_on_with_the_measured_values():
    from common.config import load_config_bundle, resolve_config_paths
    from jetson.motion.plant import SimulatedMountConfig
    cfg = load_config_bundle(resolve_config_paths('configs/base')).data
    tun = cfg['resident_hil']['tuning']
    assert (tun['sim_stage_yaw_play_mrad'], tun['sim_stage_pitch_gain']) == (70.0, 0.9)
    mount = SimulatedMountConfig.from_config(cfg)
    assert dict(mount.stage)['yaw_play_rad'] == pytest.approx(0.07)
    backend = mount.build('.')
    assert backend.stage is not None and backend.stage.enabled
    assert backend.render_pose(0) is None                             # no session yet: renderer keeps the pose


def test_software_sim_renders_the_stage_and_the_controller_keeps_the_motor():
    from jetson.motion.plant import IdentifiedPlantBackend
    b = IdentifiedPlantBackend.__new__(IdentifiedPlantBackend)
    b.stage = StagePlant(yaw_play_rad=0.07); b.token = object(); b.position = [0.02, 0.1]
    yaw, pitch, *_ = b.render_pose(0)
    assert (yaw, pitch) == (0.02, 0.1)                                # first sample: centred in the gap
    b.position = [0.08, 0.1]
    yaw, *_ = b.render_pose(5_000_000)
    assert yaw == pytest.approx(0.08 - 0.035)
    src = Path('jetson/motion/bridge.py').read_text()
    assert "self.backend.kind not in ('real', 'simulated')" in src and "'modelled': self.backend.kind == 'real'" in src


def test_sim_hil_render_predicts_the_motor_then_maps_it_to_the_stage():
    src = Path('jetson/motion/hil_backend.py').read_text()
    assert 'self.stage_plant=StagePlant.from_tuning(tun)' in src
    assert "model.observe('yaw',stamps[yaw.address],motor_yaw,motor_yaw_rate,commanded[0])" in src
    assert 'return truth.update(now_ns,pose[0],pose[1])' in src


def test_truth_scorer_maps_sim_pixels_with_the_sim_camera():
    # candidate67/68 SIM checks read 3.0x (yaw) / 1.6x (pitch) too small: the scorer used the real camera's fov.
    src = Path('tools/score_pointing_truth.py').read_text()
    assert 'camera_intrinsics=intrinsics_for_source(config, size, sim=True)' in src
