"""F5 target-follower plant: model math, fit -> validate -> qualified plant -> simulators."""
import csv
import json
import math

import numpy as np
import pytest

from common.gimbal.f5_follower import MODEL_NAME, F5FollowerParams
from common.gimbal.gray_box import AxisSimulator, F5FollowerPlant, load_qualified_plants
from tools import fit_gimbal_response as fit
from tools import validate_gimbal_fit as validate

TRUE = {"yaw": F5FollowerParams(tau_s=0.10, speed_scale=1.2, lead_s=0.1),
        "pitch": F5FollowerParams(tau_s=0.05, speed_scale=1.15, lead_s=0.1)}
FIELDS = ["axis", "accel_byte", "profile", "setting_id", "trial", "direction", "elapsed_s", "cmd_rate_rad_s",
          "cmd_rate_applied_rad_s", "cmd_rate_encoded_rad_s", "angle_rad", "omega_rad_s", "encoder_dt_s",
          "valid_encoder", "omega_valid", "send_dropped", "missing_reply", "limit_blocked",
          "pending_query_count", "reply_latency_ms"]


def test_holds_still_at_zero_rate():
    p = TRUE["pitch"]; x, ref = 0.3, p.reference_at_rest(0.3)
    for _ in range(100):
        x, ref, v = p.step(x, ref, 0.0, 0.02)
    assert x == pytest.approx(0.3) and v == pytest.approx(0.0)


def test_steady_ramp_tracks_reference_with_lead_minus_lag():
    p = F5FollowerParams(tau_s=0.05, speed_scale=5.0, lead_s=0.1)
    x, ref = 0.0, 0.0
    for _ in range(1000):
        x, ref, v = p.step(x, ref, 0.5, 0.001)
    assert v == pytest.approx(0.5, rel=1e-3)
    assert x - ref == pytest.approx(0.5 * (0.1 - 0.05), abs=1e-3)   # ahead by rate x (lead - tau)


def test_speed_field_caps_velocity():
    p = F5FollowerParams(tau_s=0.005, speed_scale=1.0, lead_s=0.1)
    _x, _ref, v = p.step(0.0, 0.0, 0.3, 0.02)   # 0.3 rad/s -> 3 RPM field
    assert v == pytest.approx(3 * 2 * math.pi / 60)


def _rows(axis, trial, direction, dt=0.02):
    p = TRUE[axis]
    rng = np.random.default_rng(trial * 7 + (direction > 0))
    rates = [0.0] * 10
    for _ in range(6):
        rates += [direction * float(rng.uniform(0.15, 0.9))] * int(rng.integers(10, 25)) + [0.0] * 15
    x, ref = 0.0, p.reference_at_rest(0.0); out = []; prev = x
    for i, u in enumerate(rates):
        out.append(dict(axis=axis, accel_byte=250, profile="step", setting_id=trial, trial=trial,
                        direction=direction, elapsed_s=f"{i * dt:.6f}", cmd_rate_rad_s=f"{u:.9f}",
                        cmd_rate_applied_rad_s=f"{u:.9f}", cmd_rate_encoded_rad_s=f"{u:.9f}",
                        angle_rad=f"{x:.9f}", omega_rad_s=f"{(x - prev) / dt:.9f}",
                        encoder_dt_s="" if i == 0 else f"{dt}", valid_encoder=1, omega_valid=0 if i == 0 else 1,
                        send_dropped=0, missing_reply=0, limit_blocked=0, pending_query_count=0,
                        reply_latency_ms=5))
        prev = x
        x, ref, _v = p.step(x, ref, u, dt)
    return out


def _write(path, trials):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader()
        for axis in TRUE:
            for trial in trials:
                for direction in (-1, 1):
                    w.writerows(_rows(axis, trial, direction))


@pytest.fixture(scope="module")
def qualified(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("f5fit")
    train, valid = tmp / "train.csv", tmp / "valid.csv"
    _write(train, range(4)); _write(valid, range(10, 13))
    samples, counters = fit.load_sweep_samples(train)
    fits = fit.fit_all_axes(samples, delay_values=[0.0], validation_fraction=0.25, refine=False,
                            theta_residual_weight=0.5, load_counters=counters, f5_lead_s=0.1)
    report = fit.build_report(csv_path=train, manifest_path=None, manifest=None, load_counters=counters,
                              delay_values=[0.0], validation_fraction=0.25, refine=False, quality_filters={},
                              fits=fits)
    report_path = tmp / "fit_report.json"; report_path.write_text(json.dumps(report))
    validation = validate.build_validation_report(report, fit_report_path=report_path, validation_csv=valid,
                                                  min_command_abs_rad_s=0.1)
    validation_path = tmp / "validation.json"; validation_path.write_text(json.dumps(validation))
    return report, validation, report_path, validation_path


def test_fit_recovers_parameters_and_selects_the_follower(qualified):
    report, _v, _r, _vp = qualified
    for axis, truth in TRUE.items():
        entry = report["axes"][axis]
        assert entry["selected_model"] == MODEL_NAME
        c = next(x for x in entry["model_comparison"] if x["model"] == MODEL_NAME)["coefficients"]
        assert c["tau_s"] == pytest.approx(truth.tau_s, rel=0.05)
        assert c["speed_scale"] == pytest.approx(truth.speed_scale, rel=0.05)
        assert c["lead_s"] == 0.1


def test_independent_validation_qualifies_and_loads_as_follower(qualified):
    _r, validation, report_path, validation_path = qualified
    assert validation["qualification"]["qualified"], validation["qualification"]
    plants = load_qualified_plants(report_path, validation_path)
    assert all(isinstance(p, F5FollowerPlant) for p in plants.values())
    with pytest.raises(TypeError):
        plants["yaw"].advance(0.0, 0.0, 0.1, 0.02)   # stateful: must go through AxisSimulator


def test_motion_simulator_runs_the_follower_without_f6_steps(qualified):
    from jetson.motion.plant import IdentifiedPlantBackend
    from tests.test_simulated_mount import drive
    _r, _v, report_path, validation_path = qualified
    plants = load_qualified_plants(report_path, validation_path)
    backend = IdentifiedPlantBackend(plants, rate_limit=1.0)
    pose, _now = drive(backend, 0.05, 0.0, seconds=1.0)   # below the slowest F6 speed: F5 still moves
    assert pose.yaw_rate == pytest.approx(0.05, rel=0.1) and backend.wire_rate(0, 0.05) == 0.05
    backend2 = IdentifiedPlantBackend(plants, rate_limit=1.0)
    held, _ = drive(backend2, 0.0, 0.0, seconds=1.0)
    assert held.yaw == pytest.approx(0.0, abs=1e-9) and held.pitch == pytest.approx(0.0, abs=1e-9)


def test_gain_sweep_closes_the_loop_on_the_follower(qualified):
    from tools import latency_gain_sweep as sweep
    _r, _v, report_path, validation_path = qualified
    plant = load_qualified_plants(report_path, validation_path)["yaw"]
    scenario = next(s for s in sweep.search_scenarios() if s.name.startswith("step"))
    result = sweep.simulate(plant, sweep.Gains(6.0), scenario, sweep.LatencySpec(base_s=0.06, jitter_s=0.0),
                            sweep.LoopConfig(rate_limit_rad_s=1.0))
    err = result["error_rad"]
    assert abs(err[-1]) < 0.2 * max(abs(e) for e in err)


def test_axis_simulator_clamps_reference_at_travel_limits():
    plant = F5FollowerPlant(axis="pitch", params=TRUE["pitch"], fit_dt_s=0.02)
    sim = AxisSimulator(plant)
    for _ in range(200):
        sim.step(1.0, 0.02); sim.clamp(-0.2, 0.3)
    assert sim.theta <= 0.3
    sim.step(-0.5, 0.02)
    assert sim.omega < 0   # reversal starts at once: no wound-up reference beyond the limit


def test_smoothed_omega_removes_count_quantization_but_keeps_motion():
    t = np.arange(0, 2, 0.02); true = 0.4 * np.clip(t - 0.5, 0, None)
    counts = np.round(true / (2 * math.pi / 16384)) * (2 * math.pi / 16384)
    raw = np.r_[0, np.diff(counts) / 0.02]
    smooth = validate._smoothed_derivative(t, counts)
    late = t > 0.8
    assert np.sqrt(np.mean((raw[late] - 0.4) ** 2)) > 0.005
    assert np.sqrt(np.mean((smooth[late] - 0.4) ** 2)) < 0.003
    assert smooth[t < 0.3].max() < 0.01


def test_validation_records_the_omega_reference(qualified):
    _r, validation, _rp, _vp = qualified
    assert validation["acceptance"]["omega_reference"] == "smoothed"


def _run_rows(axis, seed, dt=0.02):
    """One continuous run whose steps carry different setting ids, like the real sweeps."""
    p = TRUE[axis]; rng = np.random.default_rng(seed); rows = []; x, ref = 0.0, 0.0; prev = 0.0; i = 0
    for setting in range(12):
        u = float(rng.choice([-1, 1]) * rng.uniform(0.2, 0.9)); n = int(rng.integers(8, 20))
        for k in range(n + 12):
            uu = u if k < n else 0.0
            rows.append(dict(axis=axis, accel_byte=250, profile="step", setting_id=setting, trial=0,
                             direction=1 if u > 0 else -1, elapsed_s=f"{i * dt:.6f}", cmd_rate_rad_s=f"{uu:.9f}",
                             cmd_rate_applied_rad_s=f"{uu:.9f}", cmd_rate_encoded_rad_s=f"{uu:.9f}",
                             angle_rad=f"{x:.9f}", omega_rad_s=f"{(x - prev) / dt:.9f}",
                             encoder_dt_s="" if i == 0 else f"{dt}", valid_encoder=1, omega_valid=0 if i == 0 else 1,
                             send_dropped=0, missing_reply=0, limit_blocked=0, pending_query_count=0,
                             reply_latency_ms=5))
            prev = x; x, ref, _v = p.step(x, ref, uu, dt); i += 1
    return rows


def test_follower_is_simulated_over_whole_runs_not_per_step(tmp_path):
    train, valid = tmp_path / "t.csv", tmp_path / "v.csv"
    for path, seed in ((train, 1), (valid, 2)):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader()
            for axis in TRUE:
                w.writerows(_run_rows(axis, seed))
    samples, counters = fit.load_sweep_samples(train)
    fits = fit.fit_all_axes(samples, delay_values=[0.0], validation_fraction=0.25, refine=False,
                            theta_residual_weight=0.5, load_counters=counters, f5_lead_s=0.1)
    report = fit.build_report(csv_path=train, manifest_path=None, manifest=None, load_counters=counters,
                              delay_values=[0.0], validation_fraction=0.25, refine=False, quality_filters={}, fits=fits)
    for axis, truth in TRUE.items():
        c = next(x for x in report["axes"][axis]["model_comparison"] if x["model"] == MODEL_NAME)["coefficients"]
        assert c["tau_s"] == pytest.approx(truth.tau_s, rel=0.03)
    v = validate.build_validation_report(report, fit_report_path=tmp_path / "r.json", validation_csv=valid,
                                         min_command_abs_rad_s=0.1)
    for axis in TRUE:
        # Exact model; the residue (~0.9 mrad) is the run starting one sample late (the loader drops the
        # first row, which has no velocity yet).
        assert v["axes"][axis]["metrics"]["theta_rmse"] < 2e-3


def test_deviation_loader_needs_a_reason_and_reports_failures(tmp_path, qualified):
    from common.gimbal.gray_box import load_plants_accepting_deviation
    report, validation, report_path, _vp = qualified
    bad = json.loads(json.dumps(validation)); bad["qualification"]["qualified"] = False
    bad["qualification"]["failures"] = ["yaw:theta_rmse"]; bad["axes"]["yaw"]["qualified"] = False
    path = tmp_path / "val.json"; path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        load_qualified_plants(report_path, path)
    with pytest.raises(ValueError):
        load_plants_accepting_deviation(report_path, path, reason=" ")
    plants, failures = load_plants_accepting_deviation(report_path, path, reason="user 2026-11-23")
    assert failures == ["yaw:theta_rmse"] and isinstance(plants["yaw"], F5FollowerPlant)
