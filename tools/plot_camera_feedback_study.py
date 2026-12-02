#!/usr/bin/env python3
"""Build the November 2026 camera-gimbal figures from recorded bench data.

Run with RAW_DIR --output-dir OUTPUT_DIR --sysid-summary SUMMARY_JSON.
RAW_DIR contains session-20261130, tuning-20261125 and cal-20261129.
The analysis uses NumPy, SciPy and Matplotlib and reads files only.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize_scalar

matplotlib.use("Agg")
from matplotlib import pyplot as plt

SCALE = 1.25  # mrad/px at 1280x720
PITCH_FIGURE = "camera_pitch_kp_oscillation_and_overshoot.png"
YAW_FIGURE = "camera_yaw_gain_and_backlash_ab.png"
SENSOR_FIGURE = "three_sensor_encoder_imu_camera.png"
STEP_SESSIONS = ("session-20261130", "tuning-20261125")
STEP_RUN = re.compile(r"^(?:[A-M][0-9]*[a-z]?|[TP][0-9]+|roi)-")
BAD_CLOCK = {"D1b", "E", "F"}
POST_FIX = {"G", "H", "I", "J", "K", "L", "M", "M2"}
COLORS = ("#0072B2", "#D55E00", "#00846A")
INK = "#162939"
MUTED = "#556775"


@dataclass
class Target:
    time: np.ndarray
    errors_px: np.ndarray
    metrics: dict


@dataclass
class Run:
    metadata: dict
    targets: dict[str, Target]


@dataclass
class Alignment:
    time: np.ndarray
    motor_mrad: np.ndarray
    stage_mrad: np.ndarray
    optical_mrad: np.ndarray
    residual_px: np.ndarray
    metrics: dict


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc


def oscillation(time, values, start_s=2.0):
    """Fit a fundamental plus linear trend on the measured samples."""
    window = (time >= start_s) & np.isfinite(values)
    t, y = time[window], values[window]
    if len(t) < 20 or np.ptp(t) < 1.5:
        return None
    elapsed = t - t.mean()
    trend = np.column_stack((elapsed, np.ones(len(t))))
    baseline = y - trend @ np.linalg.lstsq(trend, y, rcond=None)[0]
    total = baseline @ baseline
    if total <= 1e-10:
        return None

    def fit(hz):
        phase = 2 * np.pi * hz * elapsed
        design = np.column_stack((np.sin(phase), np.cos(phase), trend))
        coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
        residual = y - design @ coefficients
        return residual @ residual, np.hypot(*coefficients[:2])

    grid = np.arange(0.25, 2.005, 0.005)
    hz = min(grid, key=lambda f: fit(f)[0])
    lo, hi = max(grid[0], hz - 0.005), min(grid[-1], hz + 0.005)
    hz = minimize_scalar(lambda f: fit(f)[0], bounds=(lo, hi), method="bounded").x
    error, amplitude = fit(hz)
    cycles = np.ptp(t) * hz
    r_squared = 1 - error / total
    if amplitude < 2 or r_squared < 0.70 or cycles < 1:
        return None
    return {
        "frequency_hz": float(hz), "amplitude_px": float(amplitude),
        "amplitude_mrad": float(amplitude * SCALE),
        "observed_peak_to_peak_px": float(np.ptp(y)),
        "observed_peak_to_peak_mrad": float(np.ptp(y) * SCALE),
        "fit_r_squared": float(r_squared), "cycles_in_fit_window": float(cycles),
        "fit_window_s": [float(t[0]), float(t[-1])],
        "sustained": bool(cycles >= 2),
    }


def score_target(samples, result, measure_oscillation=False):
    """Apply the collector's arming clock, and suppress tails on lost locks."""
    time, ex, ey = np.asarray(samples, dtype=float).reshape(-1, 3).T
    armed = time > 0
    t = time[armed]
    error = np.column_stack((ex, ey))
    moved = error[armed]
    metrics = {
        "acquired": result.get("acquired"), "lost": result.get("lost"),
        "reason": result.get("reason", result.get("error")),
        "tracked_frames": len(t),
        "t20_s": result.get("t_within_20px_s"),
        "peak_overshoot_px": dict.fromkeys(("yaw", "pitch")),
        "final_steady_residual_px": dict.fromkeys(("yaw", "pitch", "radial")),
        "pitch_oscillation": None,
    }
    if len(t):
        radius = np.linalg.norm(moved, axis=1)
        hits = t[radius <= 20]
        if "t_within_20px_s" not in result and len(hits):
            metrics["t20_s"] = float(hits[0])
        for name, signal, initial in zip(("yaw", "pitch"), moved.T, error[0]):
            if initial != 0:
                metrics["peak_overshoot_px"][name] = float(max(0, np.max(-np.sign(initial) * signal)))
        if result.get("acquired") and result.get("lost") is False and t[-1] >= 3:
            tail = t >= t[-1] - 3
            for name, signal in zip(("yaw", "pitch", "radial"), (*moved.T, radius)):
                metrics["final_steady_residual_px"][name] = float(np.median(np.abs(signal[tail])))
        if measure_oscillation:
            metrics["pitch_oscillation"] = oscillation(t, moved[:, 1])
            if metrics["pitch_oscillation"] and result.get("lost"):
                metrics["pitch_oscillation"]["sustained"] = False
    for field in ("peak_overshoot", "final_steady_residual"):
        metrics[field + "_mrad"] = {
            axis: None if value is None else value * SCALE
            for axis, value in metrics[field + "_px"].items()
        }
    return Target(time, error, metrics)


def load_run(path, root):
    name = path.stem
    run_id = name if name.startswith("roi-") else name.split("-")[0]
    pair = re.search(r"(?:^|-)k(\d+)-(\d+)(?:-|$)", name)
    kp = re.search(r"(?:^|-)kp(\d+)(?:-|$)", name)
    ff = re.search(r"(?:^|-)ff(\d+)(?:-|$)", name)
    backlash = re.search(r"(?:^|-)bl(\d+)(?:-|$)", name)
    accel = re.search(r"(?:^|-)acc(\d+)(?:-|$)", name)
    yaw_kp = int(pair[1]) if pair else (2 if name.endswith("-yaw2") else None)
    pitch_kp = int(pair[2]) if pair else (int(kp[1]) if kp else None)
    november_30 = path.parent.name == STEP_SESSIONS[0]
    if run_id in BAD_CLOCK:
        status = "pre-fix clock truncation"
    elif run_id in POST_FIX:
        status = "post-fix"
    else:
        status = None
    pose = path.with_name(name + "-pose.json")
    metadata = {
        "run": run_id, "file": path.relative_to(root).as_posix(),
        "motor_pose_file": pose.relative_to(root).as_posix() if pose.is_file() else None,
        "yaw_kp": yaw_kp, "pitch_kp": pitch_kp,
        "feedforward_scale": int(ff[1]) if ff else None,
        "yaw_backlash_mrad": int(backlash[1]) if backlash else None,
        "microsteps": 128 if november_30 else None,
        "acc": 230 if run_id in POST_FIX - {"G"} else (int(accel[1]) if accel else None),
        "clock_status": status,
    }
    samples = defaultdict(list)
    results = {}
    for row in read_jsonl(path):
        if row.get("sample"):
            samples[row["target"]].append((row["t"], row["ex"], row["ey"]))
        elif row.get("event") == "result":
            results[row["target"]] = row
        elif row.get("event") == "summary":
            for result in row["results"]:
                results.setdefault(result["target"], result)
    if not results and not samples:
        raise ValueError(f"{path}: no camera lock results or samples")
    targets = {
        target: score_target(samples[target], results.get(target, {}), not november_30)
        for target in dict.fromkeys((*results, *samples))
    }
    return Run(metadata, targets)


def phase_margins(path):
    summary = read_json(path)
    response = next(
        r for r in summary["axes"]["pitch"]["measured_responses"]
        if r["source"] == "stage" and r.get("sine_excursion_rad") == 0.12
    )
    return {
        row["kp"]: {key: row[key] for key in ("phase_margin_deg", "gain_crossover_hz", "gain_margin_db")}
        for row in response["margins"] if row["extra_delay_ms"] == 70 and row["kp"] in (3, 5, 7)
    }


def sorted_series(time, values):
    unique, index = np.unique(time, return_index=True)
    return unique, np.asarray(values)[index]


def relative_time(ns, origin):
    return (np.asarray(ns, dtype=np.int64) - origin) * 1e-9


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def bearing_mrad(pixels, scale=SCALE):
    return 1000 * np.arctan(pixels * scale / 1000)


def lag_search(time, source_time, limit_s, score):
    """Use the same support for every lag and positive lag for source lead."""
    support = (time >= source_time[0] + limit_s) & (time <= source_time[-1] - limit_s)
    if np.count_nonzero(support) < 20:
        raise ValueError("Insufficient camera and pose timestamp overlap")
    steps = round(limit_s * 1000)
    lag = min(range(-steps, steps + 1), key=lambda ms: score(ms / 1000, support))
    return lag / 1000, support


def stroke_lags(phases, time, motor, imu, optical):
    # Compare the times to depart the preceding stop by 3 mrad for at least 35 ms.
    grid = np.arange(time[0], time[-1], 0.005)
    traces = [np.interp(grid, time, trace) for trace in (motor, imu, optical)]
    strokes = []
    for phase, duration, joystick in phases:
        if not joystick:
            continue
        baseline = (grid >= phase - 0.2) & (grid < phase)
        motion = (grid >= phase) & (grid < phase + duration)
        if not np.any(baseline) or np.count_nonzero(motion) < 7:
            continue
        starts = []
        for trace in traces:
            hit = np.abs(trace[motion] - np.median(trace[baseline])) >= 3
            indices = np.flatnonzero(np.convolve(hit.astype(int), np.ones(7), mode="valid") == 7)
            starts.append(float(grid[motion][indices[0]]) if len(indices) else None)
        if all(start is not None for start in starts):
            motor_start, imu_start, optical_start = starts
            strokes.append({
                "phase_start_s": phase, "joystick": joystick,
                "motor_lead_vs_imu_ms": (imu_start - motor_start) * 1000,
                "motor_lead_vs_optical_ms": (optical_start - motor_start) * 1000,
            })
    return strokes


def align_sensors(directory, camera_file, imu_file, axis):
    camera_path = directory / f"{camera_file}.jsonl"
    pose_path = directory / f"{camera_file}-pose.json"
    imu_path = directory / f"{imu_file}.jsonl"
    rows = list(read_jsonl(camera_path))
    samples = [row for row in rows if row.get("sample")]
    if len(samples) < 20:
        raise ValueError(f"{camera_path}: insufficient optical samples")
    if {row.get("clock") for row in rows if row.get("event") == "seed"} != {"jetson_monotonic"}:
        raise ValueError(f"{camera_path}: expected Jetson-monotonic frame timestamps")
    origin = samples[0]["src_ns"]
    yaw = axis == "yaw"
    time, pixels = sorted_series(
        relative_time([r["src_ns"] for r in samples], origin),
        [-r["ex"] if yaw else r["ey"] for r in samples],
    )
    pose = read_json(pose_path)
    motor_time, motor = sorted_series(
        relative_time([row[0] for row in pose], origin), [row[1 if yaw else 2] for row in pose],
    )
    motor = 1000 * np.unwrap(motor)
    imu = list(read_jsonl(imu_path))
    imu_time = relative_time([row["t_ns"] for row in imu], origin)
    wall_offset = np.median(np.asarray([row["wall"] for row in imu]) - imu_time)
    phases = [(float(r["wall"] - wall_offset), r["dur"], r["j"])
              for r in rows if r.get("event") == "phase"]
    nearby = (imu_time >= time[0] - 1) & (imu_time <= time[-1] + 1)
    imu_time, gyro = sorted_series(imu_time[nearby], np.asarray([row["gyro"] for row in imu])[nearby])
    quiet = (imu_time >= -0.8) & (imu_time < 0)
    for start, duration, joystick in phases:
        if joystick == 0:
            quiet |= (imu_time >= start + 0.9) & (imu_time < start + duration)
    if np.count_nonzero(quiet) < 20:
        raise ValueError(f"{imu_path}: insufficient stationary samples for gyro bias")
    if yaw:
        ax, ay, az = np.asarray([row["acc"] for row in imu])[nearby].T
        tilt = -np.median(np.arctan2(ax, np.hypot(ay, az))) / 0.94
        rate = -(gyro[:, 2] * np.cos(tilt) - gyro[:, 0] * np.sin(tilt))
    else:
        rate = gyro[:, 1]
    bias = float(np.mean(rate[quiet]))
    stage = 1000 * cumulative_trapezoid(rate - bias, imu_time, initial=0)
    optical = bearing_mrad(pixels)

    def optical_fit(lag, mask):
        relative = np.interp(time[mask] - lag, imu_time, stage) - optical[mask]
        drift = np.polyfit(time[mask], relative, 1)
        return rms(relative - np.polyval(drift, time[mask])), drift

    camera_lag, camera_mask = lag_search(
        time, imu_time, 0.12, lambda lag, mask: optical_fit(lag, mask)[0],
    )
    fit_rms, drift = optical_fit(camera_lag, camera_mask)
    anchor = time >= max(imu_time[0], imu_time[0] + camera_lag, motor_time[0])
    anchor &= time <= min(imu_time[-1], imu_time[-1] + camera_lag, motor_time[-1])
    time, pixels, optical = time[anchor], pixels[anchor], optical[anchor]
    corrected = np.interp(time - camera_lag, imu_time, stage) - np.polyval(drift, time)
    stage_on_clock = np.interp(time, imu_time, stage) - np.polyval(drift, time + camera_lag)

    def scale_error(scale):
        residual = corrected - bearing_mrad(pixels, scale)
        return rms(residual - np.polyval(np.polyfit(time, residual, 1), time))

    scale_fit = minimize_scalar(scale_error, bounds=(0.5, 2.5), method="bounded").x

    def motor_fit(lag, mask):
        shaft = np.interp(time[mask] - lag, motor_time, motor)
        gain, offset = np.polyfit(shaft, stage_on_clock[mask], 1)
        return rms(stage_on_clock[mask] - gain * shaft - offset), gain

    motor_lag, motor_mask = lag_search(time, motor_time, 0.45, lambda lag, mask: motor_fit(lag, mask)[0])
    motor_fit_rms, stage_per_motor = motor_fit(motor_lag, motor_mask)
    shaft = np.interp(time, motor_time, motor)
    initial = time <= time[0] + 0.5
    optical_zero = np.median(optical[initial])
    motor_zero = np.median(shaft[initial])
    # Convert the angle residual back through the same pinhole model.
    residual_px = pixels - np.tan(corrected / 1000) * 1000 / SCALE
    strokes = stroke_lags(phases, time, shaft, stage_on_clock, optical)
    metrics = {
        "camera_file": camera_path.name, "motor_pose_file": pose_path.name, "imu_file": imu_path.name,
        "optical_sample_count": len(time), "gyro_bias_rad_s": bias,
        "fit_gyro_linear_drift_mrad_s": float(drift[0]),
        "imu_lead_vs_optical_ms": camera_lag * 1000,
        "optical_center_scale_fit_mrad_per_px": float(scale_fit),
        "fixed_scale_fit_residual_rmse_mrad": fit_rms,
        "optical_imu_residual_rmse_px": rms(residual_px),
        "optical_imu_residual_p95_abs_px": float(np.quantile(np.abs(residual_px), 0.95)),
        "unshifted_unit_gain_motor_residual_rmse_mrad": rms((shaft - motor_zero) - (optical - optical_zero)),
        "motor_lead_vs_imu_sweep_fit_ms": motor_lag * 1000,
        "stage_per_motor_sweep_fit": float(stage_per_motor),
        "motor_stage_fit_residual_rmse_mrad": motor_fit_rms,
        "motor_lead_vs_imu_onset_median_ms": float(np.median(
            [stroke["motor_lead_vs_imu_ms"] for stroke in strokes])) if strokes else None,
        "onset_lags": strokes,
    }
    return Alignment(time, shaft - motor_zero, stage_on_clock - optical_zero, optical - optical_zero,
                     residual_px, metrics)


def plot_style():
    return {
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
        "axes.labelcolor": INK, "axes.edgecolor": "#C4CFD6", "axes.spines.top": False,
        "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
        "grid.color": "#DFE6EB", "grid.linewidth": 0.65, "lines.linewidth": 1.45,
        "legend.frameon": False, "legend.labelcolor": INK, "figure.dpi": 120,
        "savefig.dpi": 300, "savefig.facecolor": "white", "text.color": INK,
    }


def save_figure(figure, output, filename):
    figure.savefig(output / filename, metadata={"Software": "IDCS camera-feedback study"})
    plt.close(figure)


def mrad_axis(axis):
    secondary = axis.secondary_yaxis("right", functions=(lambda px: px * SCALE, lambda x: x / SCALE))
    secondary.set_ylabel("Pitch error (mrad)")


def pitch_figure(runs, margins, output):
    figure, axes = plt.subplots(3, 1, figsize=(8.0, 7.5), layout="constrained")
    figure.suptitle("Camera feedback · Pitch gain and centering", x=0.01, ha="left", fontsize=15, weight="bold")
    titles = ("(a)  Sustained oscillation · Kp = 7", "(b)  Step response · Kp = 5",
              "(c)  Step response · Kp = 3")
    for ax, title, kp in zip(axes, titles, (7, 5, 3)):
        ax.set_title(title, loc="left", pad=9)
        ax.set_title(f"Gyro phase margin at 70 ms  {margins[kp]['phase_margin_deg']:.1f}°", loc="right",
                     fontsize=9, color=MUTED, pad=9)
        ax.set(ylabel="Pitch error (px)", xlabel="Time since ROI armed (s)")
        ax.axhline(0, color="#8799A5", linewidth=0.8)
        ax.grid(axis="y")
        mrad_axis(ax)
    sustained = runs["T2"].targets["A2_poster"]
    fit = sustained.metrics["pitch_oscillation"]
    short = runs["T1"].targets["B_left"]
    axes[0].plot(sustained.time, sustained.errors_px[:, 1], color=COLORS[0],
                 label=f"T2 · A2_poster · {fit['frequency_hz']:.2f} Hz")
    axes[0].plot(short.time, short.errors_px[:, 1], color=MUTED, linestyle="--",
                 label="T1 · B_left · tracking lost")
    axes[0].set(xlim=(0, 10.1), ylim=(-215, 155))
    axes[0].legend(loc="upper right", ncols=2, fontsize=8.5)

    for ax, run_id in zip(axes[1:], ("M2", "L")):
        for color, target in zip(COLORS, ("t2", "t5", "t6")):
            trace = runs[run_id].targets[target]
            ax.plot(trace.time, trace.errors_px[:, 1], color=color, label=target)
        ax.set(xlim=(0, 4.5), ylim=(-91, 126))
        ax.legend(loc="upper right", title=f"Run {run_id} · acc = 230", ncols=3, fontsize=8.5)
    for target, color, shift in zip(("t2", "t5"), COLORS, ((28, -5), (26, 8))):
        trace = runs["M2"].targets[target]
        pitch_error = trace.errors_px[:, 1]
        peak = np.argmin(np.sign(pitch_error[0]) * pitch_error)
        axes[1].annotate(f"{abs(pitch_error[peak]):.1f} px",
                         (trace.time[peak], pitch_error[peak]), xytext=shift, textcoords="offset points",
                         color=color, fontsize=8.5, arrowprops={"arrowstyle": "-", "color": color})
    save_figure(figure, output, PITCH_FIGURE)


def yaw_comparison(runs):
    target_ids = [
        target for target, trace in runs["J"].targets.items()
        if trace.metrics["final_steady_residual_px"]["yaw"] is not None
        and target in runs["K"].targets
        and runs["K"].targets[target].metrics["final_steady_residual_px"]["yaw"] is not None
    ]
    by_run = {
        run_id: {target: runs[run_id].targets[target].metrics["final_steady_residual_px"]["yaw"]
                 for target in target_ids}
        for run_id in ("J", "K")
    }
    means = {run_id: float(np.mean(list(values.values()))) for run_id, values in by_run.items()}
    return {
        "targets": target_ids, "steady_yaw_residual_px_by_run": by_run, "mean_px_by_run": means,
        "relative_reduction_with_62_mrad": 1 - means["J"] / means["K"],
    }


def yaw_figure(runs, comparison, output):
    figure, ((gain, centering), (ab, residual)) = plt.subplots(2, 2, figsize=(10.2, 6.1), layout="constrained")
    figure.suptitle("Camera feedback · Yaw gain and backlash", x=0.01, ha="left", fontsize=15, weight="bold")
    for ax, title in zip((gain, centering, ab, residual),
                         ("(a)  Yaw gain sweep · t5", "(b)  First entry into 20 px",
                          "(c)  Backlash A/B · t2", "(d)  Paired steady yaw residual")):
        ax.set_title(title, loc="left", pad=8)
        ax.grid(axis="y")
    for ax in (gain, ab):
        ax.set(xlabel="Time since ROI armed (s)", ylabel="Yaw error (px)")
        ax.axhspan(-20, 20, color="#E9EFF3", zorder=0)
        ax.axhline(0, color="#8799A5", linewidth=0.8)
    target_ids = comparison["targets"]
    for color, run_id in zip(COLORS, ("H", "I", "J")):
        trace = runs[run_id].targets["t5"]
        gain.plot(trace.time, trace.errors_px[:, 0], color=color,
                  label=f"{run_id} · Kp = {runs[run_id].metadata['yaw_kp']}")
    for color, target in zip(COLORS, target_ids):
        times = [runs[run_id].targets[target].metrics["t20_s"] for run_id in ("H", "I", "J")]
        centering.plot((2, 3, 4), times, color=color, marker="o", markersize=4, label=target)
    gain.set(xlim=(0, 3.0), ylim=(-34, 220))
    gain.legend(loc="upper right")
    centering.set(xlabel="Yaw Kp", ylabel="Radial t20 (s)", xticks=(2, 3, 4), ylim=(0.63, 1.95))
    centering.legend(loc="upper right", ncols=3)
    for color, run_id, dx in zip((COLORS[0], COLORS[1]), ("J", "K"), (-0.17, 0.17)):
        trace = runs[run_id].targets["t2"]
        label = f"{run_id} · {runs[run_id].metadata['yaw_backlash_mrad']} mrad"
        ab.plot(trace.time, trace.errors_px[:, 0], color=color, label=label)
        by_target = comparison["steady_yaw_residual_px_by_run"][run_id]
        vals = [by_target[target] for target in target_ids] + [comparison["mean_px_by_run"][run_id]]
        bars = residual.bar(np.arange(len(vals)) + dx, vals, width=0.31, color=color, label=label)
        residual.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ab.set(xlim=(1.5, 10), ylim=(-50, 66))
    ab.legend(loc="upper right")
    residual.set(ylabel="Median absolute yaw error (px)", ylim=(0, 23),
                 xticks=np.arange(len(target_ids) + 1), xticklabels=[*target_ids, "Mean"])
    residual.legend(loc="upper right", ncols=2, fontsize=8.5)
    save_figure(figure, output, YAW_FIGURE)


def sensor_figure(alignments, output):
    figure, axes = plt.subplots(2, 2, figsize=(11.0, 5.7), layout="constrained",
                               sharex="col", height_ratios=(2.5, 1))
    figure.suptitle("Motion of the motor shaft and camera stage", x=0.01, ha="left", fontsize=15, weight="bold")
    for index, (title, study) in enumerate(alignments.items()):
        time = study.time
        top, bottom = axes[:, index]
        letter = chr(ord("a") + 2 * index)
        top.set_title(f"({letter})  {title} · {study.metrics['camera_file'].removesuffix('.jsonl')}", loc="left", pad=8)
        top.set_ylabel("Angular displacement (mrad)")
        top.plot(time, study.motor_mrad, color=COLORS[1], label="Motor-side pose")
        top.plot(time, study.optical_mrad, color=COLORS[0], linewidth=2.3, label="Optical bearing")
        top.plot(time, study.stage_mrad, color=COLORS[2], linestyle="--", label="Stage gyro, integrated")
        bottom.set_title(f"({chr(ord(letter) + 1)})  Optical − IMU", loc="left")
        rmse = study.metrics["optical_imu_residual_rmse_px"]
        bottom.set_title(f"RMSE {rmse:.1f} px", loc="right", fontsize=9, color=MUTED)
        bottom.plot(time, study.residual_px, color=COLORS[0])
        bottom.axhline(0, color="#8799A5", linewidth=0.8)
        bottom.set(xlabel="Time since first optical frame (s)", ylabel="Residual (px)",
                   xlim=(0, np.ceil(time[-1])), ylim=(-11, 11))
        for ax in (top, bottom):
            ax.grid(axis="y")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=8.5)
    save_figure(figure, output, SENSOR_FIGURE)


def target_row(run_id, target_id, result):
    def format_value(value, digits=1):
        return "—" if value is None else f"{value:.{digits}f}"

    def in_both_units(name, axis):
        return " / ".join(format_value(result[f"{name}_{unit}"][axis]) for unit in ("px", "mrad"))

    status = result["reason"] or ("lock retained" if result["acquired"] and result["lost"] is False else "incomplete")
    return [
        run_id, target_id, status.replace("|", "\\|"), format_value(result["t20_s"], 3),
        *(in_both_units("peak_overshoot", axis) for axis in ("yaw", "pitch")),
        *(in_both_units("final_steady_residual", axis) for axis in ("yaw", "pitch", "radial")),
    ]


def markdown_table(headers, rows):
    return ["| " + " | ".join(values) + " |" for values in (headers, ["---"] * len(headers), *rows)]


def write_report(summary, output):
    margins = summary["pitch_gyro_nyquist"]["margins_by_kp"]
    comparison = summary["yaw_backlash_ab"]
    means = comparison["mean_px_by_run"]
    runs = {run["run"]: run for run in summary["step_runs"]}
    m2 = runs["M2"]["targets"]
    lower = runs["L"]["targets"]
    t2_fit = runs["T2"]["targets"]["A2_poster"]["pitch_oscillation"]
    reduction = comparison["relative_reduction_with_62_mrad"]
    lines = [
        "# Camera feedback and three-sensor alignment",
        "",
        "Stationary ROI bench recordings, 25, 29 and 30 November 2026. "
        "The 30 November trials used 128 microsteps. The main step comparisons use the "
        "post-clock-fix acc=230 runs.",
        "",
        "## Pitch gain and centering",
        "",
        f"[Pitch oscillation and overshoot]({PITCH_FIGURE})",
        "",
        f"- At Kp 7, T2 / A2_poster sustained {t2_fit['frequency_hz']:.3f} Hz with a fitted "
        f"amplitude of {t2_fit['amplitude_px']:.1f} px ({t2_fit['amplitude_mrad']:.1f} mrad). "
        "T1 / B_left shows a shorter oscillation before tracking loss. The other T1 lock stayed "
        "near its initial error. The FF=1 run1b speaker oscillated, while the FF=0 T2 run also "
        "oscillated on a different ROI. These recordings use different targets.",
        "- The November 25 FF=1 baseline and FF=0 run2 have only failed seeds. The project "
        "journal identifies osc-capture-c61.json as a November 26 SIM HIL capture at pitch Kp 5.",
        f"- M2 at Kp 5 overshot by {m2['t2']['peak_overshoot_px']['pitch']:.1f} px on t2 and "
        f"{m2['t5']['peak_overshoot_px']['pitch']:.1f} px on t5. L at Kp 3 peaked at "
        f"{max(lower[t]['peak_overshoot_px']['pitch'] for t in ('t2', 't5', 't6')):.1f} px "
        "across the three retained locks. The older Kp 5 runs include sustained oscillations "
        "under their November 25 test conditions.",
        "- Phase margins below come from the independently measured 2 December gyro stage "
        "response at 0.12 rad sine excursion with 70 ms added delay. "
        "The low Kp 7 margin is consistent with the optical oscillation. The gain crossover "
        "describes the measured frequency response, and the optical frequency describes the observed cycle.",
        "",
        *markdown_table(("Pitch Kp", "Gyro phase margin (deg)", "Gain crossover (Hz)", "Gain margin (dB)"),
                        ([str(kp), f"{margin['phase_margin_deg']:.2f}", f"{margin['gain_crossover_hz']:.3f}",
                          f"{margin['gain_margin_db']:.2f}"] for kp, margin in sorted(margins.items()))),
        "",
        "## Yaw gain sweep and backlash A/B",
        "",
        f"[Yaw gain sweep and backlash A/B]({YAW_FIGURE})",
        "",
        "- H, I and J sweep yaw Kp 2, 3 and 4 at pitch Kp 3 and 62 mrad backlash compensation. "
        "The plotted t20 uses the radial error. t0 failed to hold in these runs.",
        f"- With the same gains and acceleration, the 62 mrad run J averaged {means['J']:.2f} px "
        f"and the 0 mrad run K averaged {means['K']:.2f} px on t2, t5 and t6 "
        f"({reduction:.0%} lower with 62 mrad). The improvement is on t2 and t6. "
        "On t5 the 0 mrad setting had the smaller residual.",
        "",
        "## Simultaneous optical, stage and motor alignment",
        "",
        f"[Three-sensor alignment]({SENSOR_FIGURE})",
        "",
        "The camera bearing uses a pinhole projection with a 1.25 mrad/px center scale. "
        "Pixel offsets are signed to match physical stage axes. The yaw gyro is projected "
        "using the median stage tilt and the bench mount convention. The pitch rate is the IMU y axis. "
        "After stationary bias subtraction, the gyro rate is trapezoid-integrated. "
        "An offset and linear drift are fitted against the fixed-scale optical trace. "
        "The residual measures this in-record alignment. The scale column allows the center scale "
        "to vary with drift refitted.",
        "",
        "Frame source, motor-pose estimate and IMU samples use Jetson monotonic timestamps. "
        "Phase event wall times only locate stationary windows and stroke boundaries. "
        "The displayed motor angle is the recorded control pose (driver step count on pitch), "
        "zeroed over the initial 0.5 s. It keeps its native timing and gain. "
        "The displacement panels preserve source timing. The sweep fit estimates shift and gain "
        "across matched samples. Positive lead means "
        "the named source moved first. Stroke onset lead is "
        "the median delay between motor-side and stage departures of 3 mrad for at least 35 ms. "
        "The 29 November bench note reports 40 ms pitch and 115 ms yaw from its own alignment method.",
        "",
    ]
    calibration_rows = []
    for metrics in summary["three_sensor_alignment"].values():
        calibration_rows.append([
            metrics["camera_file"], metrics["imu_file"],
            f"{metrics['optical_center_scale_fit_mrad_per_px']:.3f}",
            f"{metrics['imu_lead_vs_optical_ms']:.0f}",
            f"{metrics['optical_imu_residual_rmse_px']:.2f} / {metrics['optical_imu_residual_p95_abs_px']:.2f}",
            f"{metrics['unshifted_unit_gain_motor_residual_rmse_mrad']:.1f}",
            f"{metrics['stage_per_motor_sweep_fit']:.3f}",
            f"{metrics['motor_lead_vs_imu_sweep_fit_ms']:.0f}",
            f"{metrics['motor_lead_vs_imu_onset_median_ms']:.0f}",
        ])
    lines.extend(markdown_table(
        ("Sweep", "IMU recording", "Center scale (mrad/px)", "IMU lead (ms)",
         "Optical–IMU RMSE / p95 (px)", "Motor–optical RMSE (mrad)", "Stage / motor gain",
         "Motor sweep lead (ms)", "Motor onset lead (ms)"),
        calibration_rows,
    ))
    lines.extend([
        "",
        "After re-tightening, the pitch stage excursion remains smaller than the motor-side "
        "excursion. The yaw stage lags the motor near reversals. The lag estimates describe "
        "different parts of each response. Optical and integrated gyro "
        "trace agreement supports using a stage gyro to identify the camera line-of-sight response.",
        "",
        "## Per-target step metrics",
        "",
        "t20 is the first radial error at or below 20 px after arming. Logged values retain "
        "full timing precision. Peak overshoot is the largest signed crossing of center on each axis "
        "during the observed lock.",
        "The final residual is the median absolute error during the last 3 s of retained locks, "
        "including the median of the radial norm. Paired entries read px / mrad and use a linear "
        "1.25 mrad/px conversion. A dash indicates that the metric is unavailable.",
        "",
        "D1b, E and F had the pre-eeff4f9b clock truncation bug. The table includes them as "
        "historical evidence. M ended after a weak DCF response and has no pose sidecar.",
    ])
    headers = ("Run", "Target", "Outcome", "t20 (s)", "Yaw peak", "Pitch peak",
               "Yaw residual", "Pitch residual", "Radial residual")
    for session, title in zip(STEP_SESSIONS, ("30 November 2026", "25 November 2026")):
        rows = [target_row(run["run"], target, metrics) for run in summary["step_runs"]
                if run["file"].startswith(session + "/") for target, metrics in run["targets"].items()]
        lines.extend(["", f"### {title}", "", *markdown_table(headers, rows)])
    oscillations = []
    for run in summary["step_runs"]:
        for target, metrics in run["targets"].items():
            fit = metrics["pitch_oscillation"]
            if fit:
                oscillations.append([
                    run["run"], target, str(run["pitch_kp"]), str(run["feedforward_scale"])
                    if run["feedforward_scale"] is not None else "—", f"{fit['frequency_hz']:.3f}",
                    f"{fit['amplitude_px']:.1f} / {fit['amplitude_mrad']:.1f}",
                    f"{fit['fit_r_squared']:.2f}", f"{fit['cycles_in_fit_window']:.1f}",
                    "sustained" if fit["sustained"] else "short or lost",
                ])
    lines.extend([
        "", "### November 25 pitch oscillation fits", "",
        "A sinusoid and linear trend are fitted from 2 s after arming. A reported fit "
        "explains at least 70% of detrended variation, spans at least one cycle and has "
        "at least 2 px amplitude. Sustained fits have at least two cycles and a retained lock. "
        "Amplitude is the fitted fundamental's half peak-to-peak.",
        "",
        *markdown_table(("Run", "Target", "Pitch Kp", "FF", "Hz", "Amplitude (px / mrad)",
                         "R²", "Cycles", "Window"), oscillations),
        "", "See [camera_loop_summary.json](camera_loop_summary.json) for source paths, "
        "unrounded measurements, fit windows and individual stroke lags.", "",
    ])
    (output / "CAMERA_FEEDBACK_REPORT.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def build_study(raw, output, sysid_summary):
    runs = [
        load_run(path, raw) for session in STEP_SESSIONS
        for path in sorted((raw / session).glob("*.jsonl")) if STEP_RUN.match(path.name)
    ]
    by_id = {run.metadata["run"]: run for run in runs}
    margins = phase_margins(sysid_summary)
    comparison = yaw_comparison(by_id)
    cal = raw / "cal-20261129"
    alignments = {
        "Pitch": align_sensors(cal, "cal-pitch-tight", "imu-tight", "pitch"),
        "Yaw": align_sensors(cal, "cal-yaw", "imu-cal", "yaw"),
    }
    pre_tight = align_sensors(cal, "cal-pitch", "imu-cal", "pitch")
    sim_path = raw / STEP_SESSIONS[1] / "osc-capture-c61.json"
    summary = {
        "format": "idcs.camera_feedback_study", "version": 1,
        "camera_scale_mrad_per_px": SCALE,
        "pitch_gyro_nyquist": {
            "source": sysid_summary.name, "study_date": "2026-12-02",
            "sine_excursion_rad": 0.12, "extra_delay_ms": 70, "margins_by_kp": margins,
        },
        "pitch_oscillation_figure_source": {"run": "T2", "target": "A2_poster"},
        "sim_hil_context": {
            "file": sim_path.relative_to(raw).as_posix(), "sample_count": len(read_json(sim_path)),
            "date": "2026-11-26", "pitch_kp": 5, "feedforward_scale": 0.5,
            "provenance": "Project journal, 2026-11-26 ~11:50 desktop session",
        },
        "yaw_backlash_ab": comparison,
        "three_sensor_alignment": {**{name: study.metrics for name, study in alignments.items()},
                                   "Pitch before tightening": pre_tight.metrics},
        "step_runs": [
            {**run.metadata, "targets": {name: trace.metrics for name, trace in run.targets.items()}}
            for run in runs
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(plot_style()):
        pitch_figure(by_id, margins, output)
        yaw_figure(by_id, comparison, output)
        sensor_figure(alignments, output)
    (output / "camera_loop_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )
    write_report(summary, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sysid-summary", type=Path,
                        help="default: adjacent sysid-20261202/analysis/summary.json study")
    args = parser.parse_args(argv)
    raw = args.raw_dir.resolve()
    sysid = args.sysid_summary or raw.parent.parent / "sysid-20261202" / "analysis" / "summary.json"
    build_study(raw, args.output_dir, sysid)


if __name__ == "__main__":
    main()
