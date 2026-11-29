"""The software SIM mount follows the identified plant and the measured F6 steps."""
import json
import shutil
from pathlib import Path

import pytest

from common.config import resolve_config_paths
from common.gimbal.f6_speed import min_f6_speed_rad_s
from common.live_config import runtime_bundle, uses_key
from jetson.control.resident import ResidentControlProfile
from jetson.motion.backends import SimulatedBackend
from jetson.motion.plant import IdentifiedPlantBackend, SimulatedMountConfig
from tests.test_resident_motion import command, token

ROOT = Path(__file__).resolve().parents[1]
FIT = ROOT / "artifacts/gimbal_fit/controller_sysid_pid_range_wire_20260914"
S = 1_000_000_000


def base_config():
    return runtime_bundle(resolve_config_paths(ROOT / "configs/base")).mutable_copy()


def shipped_mount():
    return SimulatedMountConfig.from_config(base_config()).build(ROOT)


def drive(backend, yaw, pitch, *, seconds=1.0, start=S):
    """Re-send the same request every 20 ms like the controller, then sample."""
    tok = token()
    backend.prepare(tok, start)
    now = start
    for sequence in range(1, int(seconds / .02) + 1):
        backend.apply(command(tok, now=now, sequence=sequence, yaw_rate_rad_s=yaw, pitch_rate_rad_s=pitch), now)
        now += 20_000_000
    return backend.sample(now), now


def test_the_shipped_config_builds_the_identified_mount_from_the_qualified_fit():
    backend = shipped_mount()
    assert isinstance(backend, IdentifiedPlantBackend)
    assert backend.description == dict(plant="identified", fit_report=str(
        "artifacts/gimbal_fit/controller_sysid_pid_range_wire_20260914/fit_report.json"), f6_quantization=True,
        # SIM stage truth (sysid 2026-11-29): the renderer draws the stage
        stage=dict(yaw_play_rad=0.07, yaw_lag_s=0.02, pitch_gain=0.9, pitch_delay_s=0.015, pitch_lag_s=0.04))
    assert backend.rate_limit == 1.0 and backend.f6_quantization


def test_requests_run_at_the_measured_f6_speeds_and_small_ones_do_not_move():
    slowest = min_f6_speed_rad_s()
    pose, _ = drive(shipped_mount(), .05, .12)
    assert pose.yaw == 0.0  # below half the slowest F6 speed: the motor is told 0
    # 0.12 rad/s runs at level 1, 0.224 rad/s, times the fitted pitch gain (0.986)
    assert pose.pitch_rate == pytest.approx(slowest, rel=.03)
    pose, _ = drive(shipped_mount(), .3, -.5, seconds=.3)  # inside the -0.2 rad pitch travel
    assert pose.yaw_rate == pytest.approx(.322, abs=.01)
    assert pose.pitch_rate == pytest.approx(-.548, abs=.02)


def test_the_rate_cap_holds_on_actual_speed():
    pose, _ = drive(shipped_mount(), 5.0, 5.0)
    assert .9 < pose.yaw_rate <= 1.0 and .9 < pose.pitch_rate <= 1.0


def test_a_zero_command_holds_without_the_fitted_drift():
    backend = shipped_mount()
    assert backend.plants[1].disturbance != 0.0  # the fit carries a pitch bias
    _, now = drive(backend, .3, .3, seconds=.4)
    stopped = backend.sample(now + S)  # lease expired long ago: the motor is told 0
    held = backend.sample(now + 20 * S)
    assert stopped.pitch > .1 and (held.yaw, held.pitch) == pytest.approx((stopped.yaw, stopped.pitch), abs=1e-9)


def test_poll_rate_does_not_change_the_motion():
    a, b = shipped_mount(), shipped_mount()
    tok = token()
    for backend in (a, b):
        backend.prepare(tok, S)
        backend.apply(command(tok, now=S, yaw_rate_rad_s=.3, pitch_rate_rad_s=.3), S)
    for now in range(S + 1_000_000, S + 200_000_001, 1_000_000):
        a.sample(now)
    expected = b.sample(S + 200_000_000)
    assert a.position == pytest.approx((expected.yaw, expected.pitch), abs=1e-9)


def test_ideal_is_still_available():
    config = base_config()
    config["controller"]["simulated_mount"]["plant"] = "ideal"
    backend = SimulatedMountConfig.from_config(config).build(ROOT)
    assert type(backend) is SimulatedBackend
    pose, _ = drive(backend, .05, .0)
    assert pose.yaw > .04  # no F6 steps in the ideal substitute


def test_an_unqualified_or_unknown_plant_refuses(tmp_path):
    shutil.copy(FIT / "fit_report.json", tmp_path / "fit_report.json")
    validation = json.loads((FIT / "independent_validation_report.json").read_text())
    validation["qualification"]["qualified"] = False
    validation["fit_report"] = str(tmp_path / "fit_report.json")
    (tmp_path / "validation.json").write_text(json.dumps(validation))
    config = base_config()
    config["controller"]["simulated_mount"].update(fit_report=str(tmp_path / "fit_report.json"),
                                                   validation_report=str(tmp_path / "validation.json"))
    with pytest.raises(ValueError, match="not qualified"):
        SimulatedMountConfig.from_config(config).build(ROOT)
    config["controller"]["simulated_mount"]["plant"] = "fitted"
    with pytest.raises(ValueError, match="must be one of"):
        SimulatedMountConfig.from_config(config)


def test_motion_runtime_check_reports_the_mount(capsys, monkeypatch):
    from jetson.motion.runtime import main
    monkeypatch.chdir(ROOT)
    assert main(["--check"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["simulated_mount"] == "identified" and report["f6_quantization"] is True
    assert report["real_capable"] is False and report["device_access"] is False


def test_motion_runtime_restarts_for_mount_keys_only():
    assert uses_key("jetson.motion.runtime", "controller.simulated_mount.plant")
    assert uses_key("jetson.motion.runtime", "gimbal.yaw_gear_ratio")
    assert not uses_key("jetson.motion.runtime", "controller.sim.yaw_kp")
    assert not uses_key("jetson.motion.runtime", "gimbal.port")


def test_simulator_controller_profile_comes_from_config():
    config = base_config()
    sim = ResidentControlProfile.from_config(dict(controller=config["controller"]["sim"]),
                                             source_clock="pc_monotonic")
    camera = ResidentControlProfile.from_config(config, source_clock="jetson_monotonic")
    assert (sim.yaw_kp, sim.pitch_kp, sim.feedforward_scale, sim.predict) == (5.9, 5.9, .5, .5)
    assert (sim.coast_s, sim.idle_return_s, sim.max_travel_rad) == (.5, 1.0, 3.0)
    assert camera.max_travel_rad == .15  # the bench profile stays separate
