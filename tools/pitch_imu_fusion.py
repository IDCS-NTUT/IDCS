"""Offline, forward-only pitch estimation on the synchronized IMU clock."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares

GRAVITY = 9.80665


@dataclass(frozen=True)
class Calibration:
    tau_s: float = 1.
    gyro_scale: float = 1.
    bias_rad_s: float = 0.
    lever_x_m: float = 0.
    lever_z_m: float = 0.


def tilt_angle(acceleration):
    """Angle in the sensor's positive gyro-Y convention. Acceleration is in g."""
    return np.unwrap(np.arctan2(-acceleration[:, 0], acceleration[:, 1]))


def angular_acceleration(time, gyro):
    # A backward difference with a short causal low pass limits gyro noise
    # without borrowing accelerometer or gyro samples from after a reset.
    derivative = np.zeros_like(gyro)
    for i, dt in enumerate(np.diff(time), 1):
        weight = -np.expm1(-dt / .04)
        derivative[i] = derivative[i - 1] + weight * (
            (gyro[i] - gyro[i - 1]) / dt - derivative[i - 1])
    return derivative


def acceleration_basis(rate, derivative):
    """Map sensor-frame lever coordinates (x, z) to linear acceleration in g."""
    square = rate**2
    return np.stack((np.stack((-square, derivative), axis=-1),
                     np.stack((-derivative, -square), axis=-1)), axis=1) / GRAVITY


def estimate(time, gyro, acceleration, calibration):
    """Return absolute angle and bias-corrected gyro rate, using past samples only."""
    if len(time) < 2 or np.any(np.diff(time) <= 0):
        raise ValueError('pitch fusion requires strictly increasing IMU times')
    tau = calibration.tau_s
    if tau <= 0:
        raise ValueError('pitch fusion time constant must be positive')
    lever = np.array([calibration.lever_x_m, calibration.lever_z_m])
    nominal_rate = (gyro - calibration.bias_rad_s) * calibration.gyro_scale
    derivative = angular_acceleration(time, nominal_rate)
    gravity = acceleration - acceleration_basis(nominal_rate, derivative) @ lever
    tilt = tilt_angle(gravity)
    # Tangential acceleration can change tilt without changing |g| much.
    # Downweight large angular acceleration even after lever compensation.
    trust = 1 / (1 + (derivative / 2.)**2 + ((np.linalg.norm(gravity, axis=1) - 1.) / .05)**2)
    angle, rate = np.empty_like(tilt), np.empty_like(tilt)
    angle[0], rate[0] = tilt[0], nominal_rate[0]
    bias = 0.
    for i, dt in enumerate(np.diff(time), 1):
        prediction = angle[i - 1] + .5 * dt * (rate[i - 1] + nominal_rate[i] - bias)
        error = (tilt[i] - prediction + np.pi) % (2 * np.pi) - np.pi
        weight = -np.expm1(-dt / tau) * trust[i]
        # Integral correction tracks slow gyro bias. Keep this pole slower
        # than the angle correction to avoid following motion-induced tilt.
        bias -= weight * error / (4 * tau)
        angle[i] = prediction + weight * error
        rate[i] = nominal_rate[i] - bias
    return angle, rate


def rest_windows(run):
    """Late-settle windows for steps/ramps, or contiguous late rests for other runs."""
    if run.steps:
        windows = [np.flatnonzero((run.time >= end - .1) & (run.time <= end) & run.pitch_rest)
                   for _, end, _ in run.steps]
    else:
        idx = np.flatnonzero(run.pitch_rest)
        windows = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return [window for window in windows if len(window) >= 2]


def rest_values(run, values):
    return np.array([np.median(values[window]) for window in rest_windows(run)])


def accuracy(run, angle, rate, sign):
    tilt = sign * tilt_angle(run.pitch_acceleration)
    actual, fused = (rest_values(run, values) for values in (tilt, angle))
    raw = rest_values(run, cumulative_trapezoid(run.axis_gyro, run.time, initial=0.))
    fused_gyro = rest_values(run, cumulative_trapezoid(rate, run.time, initial=0.))

    def rms(error):
        return float(np.sqrt(np.mean(error**2))) if len(error) else None

    stroke = np.diff(actual)
    return dict(rests=len(actual), strokes=len(stroke), rest_rmse_rad=rms(fused - actual),
                stroke_rmse_rad=rms(np.diff(fused) - stroke),
                gyro_stroke_rmse_rad=rms(np.diff(raw) - stroke),
                corrected_gyro_stroke_rmse_rad=rms(np.diff(fused_gyro) - stroke),
                tilt_change_rad=stroke.tolist(), gyro_change_rad=np.diff(raw).tolist(),
                fused_change_rad=np.diff(fused).tolist())


def _stroke_pairs(run):
    windows = rest_windows(run)
    for before, after in zip(windows, windows[1:]):
        yield before, after, slice(before[-1] + 1, after[0])


def _gyro_scale(runs, sign):
    increments = []
    for run in runs:
        tilt = sign * tilt_angle(run.pitch_acceleration)
        gyro = cumulative_trapezoid(run.axis_gyro, run.time, initial=0.)
        for before, after, _ in _stroke_pairs(run):
            increments.append([np.median(values[after]) - np.median(values[before])
                               for values in (gyro, tilt)])
    gyro, tilt = np.array(increments).T
    return float(gyro @ tilt / (gyro @ gyro))


def _lever_evidence(run, scale, sign):
    gyro = sign * run.axis_gyro * scale
    rotation = cumulative_trapezoid(gyro, run.time, initial=0.)
    tilt = tilt_angle(run.pitch_acceleration)
    basis = acceleration_basis(gyro, angular_acceleration(run.time, gyro))
    x, residual = [], []
    for before, _, motion in _stroke_pairs(run):
        # Short gyro-only rotation anchored at the preceding rest. Remove
        # its local acceleration offset before attributing residuals to a lever.
        angle = rotation[motion] + np.median(tilt[before] - rotation[before])
        acceleration = np.stack((-np.sin(angle), np.cos(angle)), axis=1)
        error = run.pitch_acceleration[motion] - acceleration
        x.append(basis[motion] - np.median(basis[before], axis=0))
        residual.append(error - np.median(run.pitch_acceleration[before] -
                                         np.stack((-np.sin(tilt[before]), np.cos(tilt[before])), axis=1), axis=0))
    return np.concatenate(x).reshape(-1, 2), np.concatenate(residual).ravel()


def _lever_fit(evidence):
    design, target = map(np.concatenate, zip(*evidence))
    return least_squares(lambda lever: design @ lever - target, [0., 0.],
                         loss='soft_l1', f_scale=.03).x


def calibrate(runs, sign):
    """Freeze sensor calibration using the step/ramp fit runs and no holdout data."""
    runs = [run for run in runs if run.steps]
    bias = float(np.median([run.rest_bias[1] for run in runs]))
    scale = _gyro_scale(runs, sign)
    evidence = [_lever_evidence(run, scale, sign) for run in runs]
    lever = _lever_fit(evidence)
    # Require a detectable motion improvement on excluded training recordings.
    # Estimate scale within each calibration fold as well.
    before, after = [], []
    for i, run in enumerate(runs):
        others = [other for j, other in enumerate(runs) if i != j]
        fold_scale = _gyro_scale(others, sign)
        fold_lever = _lever_fit([_lever_evidence(other, fold_scale, sign) for other in others])
        design, target = _lever_evidence(run, fold_scale, sign)
        before.append(np.mean(target**2))
        after.append(np.mean((target - design @ fold_lever)**2))
    raw_rms, corrected_rms = np.sqrt([np.mean(before), np.mean(after)])
    apply_lever = bool(corrected_rms <= .95 * raw_rms)
    base = Calibration(gyro_scale=scale, bias_rad_s=bias,
                       lever_x_m=float(lever[0]) if apply_lever else 0.,
                       lever_z_m=float(lever[1]) if apply_lever else 0.)
    trials = []
    for tau in (.125, .25, .5, 1., 2., 4.):
        scores = []
        for run in runs:
            angle, rate = estimate(run.time, run.pitch_gyro, run.pitch_acceleration, replace(base, tau_s=tau))
            report = accuracy(run, sign * angle, sign * rate, sign)
            scores.append([report['rest_rmse_rad'], report['stroke_rmse_rad'],
                           report['corrected_gyro_stroke_rmse_rad']])
        trials.append(dict(tau_s=tau, calibration_rmse_rad=float(np.sqrt(np.mean(np.square(scores))))))
    best = min(trials, key=lambda trial: trial['calibration_rmse_rad'])
    return replace(base, tau_s=best['tau_s']), dict(
        tau_trials=trials, estimated_lever_xz_m=lever.tolist(), lever_applied=apply_lever,
        excluded_run_acceleration_rms_g=float(raw_rms),
        excluded_run_corrected_acceleration_rms_g=float(corrected_rms))
