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


# --- backlash-with-inertia stage (sysid 2026-12-03) -------------------------------------------------------------

YAW_CONTACT = dict(gain=1.0, width_rad=0.092, wn_rad_s=11.9, zeta=0.0, viscous_per_s=6.0, coulomb_rad_s2=1.2)
PITCH_CONTACT = dict(gain=0.94, width_rad=0.107, wn_rad_s=7.08, zeta=0.92, coulomb_rad_s2=0.78, a_load_rad_s2=0.87)


def _motor(t):
    import numpy as np
    return 0.2 * np.sin(2 * np.pi * 0.4 * t) + 0.05 * np.sign(np.sin(2 * np.pi * 0.13 * t)) * np.minimum(t, 1.0)


@pytest.mark.parametrize("params", [YAW_CONTACT, PITCH_CONTACT])
@pytest.mark.parametrize("update_ms", [1, 5])
def test_contact_stream_matches_the_offline_integrator(params, update_ms):
    """The SIM stage reproduces tools.stage_backlash_inertia exactly (1 ms grid, motor linear between updates)."""
    import numpy as np
    from jetson.motion.stage_plant import ContactAxis
    from tools import stage_backlash_inertia as offline
    t = np.arange(0, 8.0 + 1e-9, 0.001)
    coarse = t[::update_ms]
    motor = np.interp(t, coarse, _motor(coarse))       # what the stream sees: linear between update calls
    reference, _ = offline._integrate_python(list(params.get("gain", 1.0) * motor), 0.001, params["width_rad"],
                                             params["wn_rad_s"], params["zeta"], params.get("viscous_per_s", 0.),
                                             params.get("coulomb_rad_s2", 0.), 1., 0., params.get("a_load_rad_s2", 0.),
                                             resets=((0,), (ContactAxis(**params).rest_rad,), (0.,)))
    axis = ContactAxis(**params)
    reference = reference - axis.rest_rad
    out = [axis.update(0.0 if i == 0 else update_ms / 1000, m)[0] for i, m in enumerate(_motor(coarse))]
    assert np.max(np.abs(np.asarray(out) - reference[::update_ms])) < 1e-12


def test_contact_load_rests_on_one_flank_and_renders_there_as_zero():
    from jetson.motion.stage_plant import ContactAxis
    axis = ContactAxis(**PITCH_CONTACT)
    assert axis.rest_rad == pytest.approx(PITCH_CONTACT["width_rad"] / 2 + 0.87 / 7.08 ** 2, rel=1e-3)
    out = [axis.update(0.001, 0.0)[0] for _ in range(3000)]          # at rest under load: stays at zero
    assert max(map(abs, out)) < 1e-6
    for i in range(1, 1001):                                          # +0.1 rad in 1 s, then hold 3 s
        axis.update(0.001, 1e-4 * i)
    for _ in range(3000):
        pos, _ = axis.update(0.001, 0.1)
    stiction = PITCH_CONTACT["coulomb_rad_s2"] / PITCH_CONTACT["wn_rad_s"] ** 2 + 0.002   # Coulomb holds within +-coulomb/k of the rest point
    assert pos == pytest.approx(PITCH_CONTACT["gain"] * 0.1, abs=stiction)
    for i in range(1, 1001):                                          # and back: the load re-seats it at zero
        axis.update(0.001, 0.1 - 1e-4 * i)
    for _ in range(3000):
        pos, _ = axis.update(0.001, 0.0)
    assert pos == pytest.approx(0.0, abs=stiction)
    assert ContactAxis(**YAW_CONTACT).rest_rad == 0.0


def test_contact_axis_replaces_only_its_axis():
    legacy = StagePlant(yaw_play_rad=0.07, pitch_gain=0.9)
    mixed = StagePlant(yaw_play_rad=0.07, pitch_gain=0.9, pitch_contact=tuple(PITCH_CONTACT.items()))
    motor = [(0.001 * i, 0.002 * i) for i in range(100)]
    a, b = run(legacy, motor), run(mixed, motor)
    assert [o[0] for o in a] == [o[0] for o in b]       # yaw unchanged
    assert [o[1] for o in a] != [o[1] for o in b]       # pitch now from the contact model
    with pytest.raises(ValueError):
        StagePlant(yaw_contact=(("width", 0.1),))


def test_contact_keys_reach_the_sim_backend():
    from jetson.motion.plant import _stage_items
    items = dict(_stage_items({"resident_hil": {"tuning": {"sim_stage_yaw_contact": YAW_CONTACT}}}))
    assert dict(items["yaw_contact"]) == pytest.approx(YAW_CONTACT)
    assert "pitch_contact" not in items
    assert StagePlant(**items).yaw_contact is not None


def test_export_overlay_round_trips_into_the_hil_tuning(tmp_path):
    import yaml
    from common import hil_timing
    from tools.export_sim_stage_params import overlay
    summary = {"axes": {"yaw": {"selection": {"selected": {"model": "m", "values": dict(YAW_CONTACT, contact=True,
                                                                                         initial_fractions={})}}},
                        "pitch": {"selection": {"selected": {"model": "m", "values": dict(
                            PITCH_CONTACT, contact=True, gap_offset_rad=0.08)}}}}}
    config = yaml.safe_load(overlay(summary, ["yaw", "pitch"], "test"))
    _, tun = hil_timing.from_config(config)
    plant = StagePlant.from_tuning(tun)
    assert plant.yaw_contact.params["width_rad"] == pytest.approx(YAW_CONTACT["width_rad"])
    assert plant.pitch_contact.params["a_load_rad_s2"] == pytest.approx(PITCH_CONTACT["a_load_rad_s2"])


def test_exported_overlay_validates_against_the_config_registry():
    import yaml
    from common.config_schema import validate_fields
    validate_fields(yaml.safe_load(Path("configs/sim/stage_contact.yaml").read_text()))
