"""Deterministic camera-feedback metric and alignment checks."""
import json

import numpy as np
import pytest

from tools import plot_camera_feedback_study as study


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_step_metrics_use_radial_entry_and_axis_specific_signed_overshoot():
    samples = [
        (0.0, 70, -40), (0.5, 18, -10), (0.8, 15, -9), (1.1, -13, 17),
        (2.0, -5, 4), (3.0, 3, -1), (4.0, -3, 1), (5.0, 2, 0), (6.0, 4, 2),
    ]
    score = study.score_target(samples, {"acquired": True, "lost": False}).metrics

    assert score["t20_s"] == 0.8
    assert score["tracked_frames"] == 8
    assert score["peak_overshoot_px"] == {"yaw": 13, "pitch": 17}
    assert score["peak_overshoot_mrad"] == {"yaw": 16.25, "pitch": 21.25}
    assert score["final_steady_residual_px"] == {"yaw": 3, "pitch": 1, "radial": pytest.approx(np.sqrt(10))}
    assert score["final_steady_residual_mrad"]["yaw"] == 3.75


def test_lost_and_unacquired_targets_preserve_censoring():
    samples = [(0.0, -35, 22), (0.7, 7, -9), (4.0, -1, 1)]
    lost = study.score_target(samples, {
        "acquired": True, "lost": True, "t_within_20px_s": 0.700123, "reason": "weak DCF response",
    }).metrics
    assert lost["t20_s"] == 0.700123
    assert lost["reason"] == "weak DCF response"
    assert lost["peak_overshoot_px"] == {"yaw": 7, "pitch": 9}
    assert lost["final_steady_residual_px"] == dict.fromkeys(("yaw", "pitch", "radial"))

    failed = study.score_target([], {"acquired": False, "lost": True, "reason": "seed lacks texture"}).metrics
    assert failed["tracked_frames"] == 0
    assert failed["t20_s"] is None
    assert failed["peak_overshoot_px"] == {"yaw": None, "pitch": None}


def test_run_loads_partial_result_without_summary(tmp_path):
    directory = tmp_path / "session-20261130"
    directory.mkdir()
    path = directory / "D1b-k3-5-bl62.jsonl"
    write_jsonl(path, [
        {"sample": 1, "target": "t2", "t": 0.1, "ex": 30, "ey": -45},
        {"sample": 1, "target": "t2", "t": 0.7, "ex": 8, "ey": 6},
        {"event": "result", "target": "t2", "acquired": True, "lost": True},
    ])
    run = study.load_run(path, tmp_path)
    assert run.metadata["clock_status"] == "pre-fix clock truncation"
    assert run.metadata["pitch_kp"] == 5
    assert run.metadata["yaw_backlash_mrad"] == 62
    assert run.metadata["motor_pose_file"] is None
    assert run.targets["t2"].metrics["t20_s"] == 0.7


def test_oscillation_resolves_irregular_samples_with_drift():
    time = np.linspace(0, 11, 550)
    time += 0.003 * np.sin(5 * time)
    hz, amplitude = 0.47, 108
    pixels = -17 + 1.8 * time + amplitude * np.sin(2 * np.pi * hz * time + 0.8)
    fit = study.oscillation(time, pixels)

    assert fit["frequency_hz"] == pytest.approx(hz, abs=0.0001)
    assert fit["amplitude_px"] == pytest.approx(amplitude, rel=0.001)
    assert fit["amplitude_mrad"] == pytest.approx(135, rel=0.001)
    assert fit["sustained"]
    assert study.oscillation(time, -17 + 1.8 * time) is None
    assert study.oscillation(time[time <= 3], pixels[time <= 3]) is None


def test_margins_select_stage_response_and_extra_delay(tmp_path):
    path = tmp_path / "summary.json"

    def margin(kp, delay, phase):
        return {"kp": kp, "extra_delay_ms": delay, "phase_margin_deg": phase,
                "gain_margin_db": 4, "gain_crossover_hz": 0.7}

    responses = [
        {"source": "stage", "sine_excursion_rad": 0.05, "margins": [margin(7, 70, 50)]},
        {"source": "motor", "sine_excursion_rad": 0.12, "margins": [margin(7, 70, 20)]},
        {"source": "stage", "sine_excursion_rad": 0.12,
         "margins": [margin(3, 70, 71.8), margin(5, 70, 53.4), margin(7, 70, 6.3), margin(7, 0, 33)]},
    ]
    path.write_text(json.dumps({"axes": {"pitch": {"measured_responses": responses}}}), encoding="utf-8")
    assert {kp: m["phase_margin_deg"] for kp, m in study.phase_margins(path).items()} == {
        3: 71.8, 5: 53.4, 7: 6.3,
    }


def test_three_sensor_alignment_recovers_scale_gain_and_timestamp_lags(tmp_path):
    origin = 9_870_000_000_000
    wall_origin = 1_795_900_000

    def ns(time):
        return origin + round(time * 1e9)

    def stage(time):
        time = np.maximum(0, time - 0.75)
        return 0.065 * (1 - np.cos(2.6 * time)) + 0.034 * (1 - np.cos(4.1 * time))

    def gyro(time):
        time = np.maximum(0, time - 0.75)
        return 0.065 * 2.6 * np.sin(2.6 * time) + 0.034 * 4.1 * np.sin(4.1 * time) + 0.015

    camera_time = np.arange(0, 9.8, 0.015)
    camera = [{"event": "seed", "clock": "jetson_monotonic"}]
    camera.extend(
        {"sample": 1, "src_ns": ns(t), "ey": np.tan(stage(t - 0.035) + 0.020) * 1000 / study.SCALE}
        for t in camera_time
    )
    write_jsonl(tmp_path / "cal-pitch-tight.jsonl", camera)
    motor_time = np.arange(-0.8, 10.8, 0.02)
    pose = [[ns(t), 0.0, stage(t + 0.080) / 0.82 + 0.08, None] for t in motor_time]
    (tmp_path / "cal-pitch-tight-pose.json").write_text(json.dumps(pose), encoding="utf-8")
    write_jsonl(tmp_path / "imu-tight.jsonl", (
        {"t_ns": ns(t), "gyro": [0.0, gyro(t), 0.0], "wall": wall_origin + t}
        for t in np.arange(-1.0, 11.0, 0.01)
    ))

    alignment = study.align_sensors(tmp_path, "cal-pitch-tight", "imu-tight", "pitch")
    metrics = alignment.metrics
    assert metrics["imu_lead_vs_optical_ms"] == pytest.approx(35, abs=1)
    assert metrics["motor_lead_vs_imu_sweep_fit_ms"] == pytest.approx(80, abs=1)
    assert metrics["stage_per_motor_sweep_fit"] == pytest.approx(0.82, abs=0.001)
    assert metrics["optical_center_scale_fit_mrad_per_px"] == pytest.approx(study.SCALE, abs=0.001)
    assert metrics["optical_imu_residual_rmse_px"] < 0.03
