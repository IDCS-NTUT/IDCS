#!/usr/bin/env python3
"""Fit and validate camera-stage models using recorded 2026-12-02 sweeps."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy import integrate, interpolate, optimize, signal

from common.gimbal.slip_monitor import ImuMount, imu_yaw_rate
from tools import analyze_sysid_nyquist as nyquist
from tools import run_sysid_study_analysis as study
from tools.fit_gimbal_response import (
    F5_LIMIT_MODEL, _axis_samples, _load_manifest, _simulate_discrete_sequence,
    load_sweep_samples, with_f5_limit_geometry,
)
from tools.validate_gimbal_fit import build_validation_report

TRAIN = {
    'pitch': ('pitch-steps-train', 'pitch-chirp-0p12'),
    'yaw': ('yaw-steps-train', 'yaw-ramp'),
}
HOLDOUT = {
    'pitch': ('pitch-steps-valid', 'pitch-sine-0p05', 'pitch-sine-0p12'),
    'yaw': ('yaw-steps-valid', 'yaw-sine-0p25', 'yaw-chirp-0p12'),
}
UNRESOLVED = ('yaw-sine-0p05', 'yaw-sine-0p12')
GAINS = {'pitch': (3, 4, 5, 7), 'yaw': (1.5, 2, 3)}
DELAYS = (50, 70, 90)
COHERENCE = .6
N_PER_SEGMENT = 256
DISCARD_CYCLES = 1
DT = .005
FOLDS = 5
BOOTSTRAPS = 120
MAX_FIT_HZ = 4.
GRID = np.geomspace(.1, 8., 400)


@dataclass(frozen=True)
class Run:
    name: str
    motor: nyquist.Sweep
    imu: nyquist.Sweep
    time: np.ndarray
    angle: np.ndarray
    rate: np.ndarray
    grid: np.ndarray
    drive: np.ndarray
    turns: np.ndarray
    steps: tuple[tuple[float, float, float], ...]
    blocks: np.ndarray
    rest_bias: np.ndarray
    rest_count: int
    noise: float
    chirp_band: tuple[float, float] | None
    legacy_ramp: study.Ramp | None


@dataclass(frozen=True)
class Structure:
    order: int
    delay: bool = False
    play: bool = False
    snap: bool = False

    @property
    def names(self):
        return ('gain',) + ((), ('tau_s',), ('wn_rad_s', 'zeta'))[self.order] + (
            ('delay_s',) if self.delay else ()) + (('width_rad',) if self.play else ()) + (
            ('snap_rad',) if self.snap else ())

    @property
    def label(self):
        return ' + '.join(('gain',) + ((), ('lag',), ('second order',))[self.order] +
                          (('delay',) if self.delay else ()) + (('play',) if self.play else ()) +
                          (('stick-slip',) if self.snap else ()))


PARAMETERS = {
    'gain': (.8, .1, 1.6),
    'tau_s': (.06, .002, .5),
    'wn_rad_s': (16., 3., 2 * np.pi * 15),
    'zeta': (.85, .2, 3.),
    'delay_s': (.025, 0., .25),
    'width_rad': (.12, .002, .40),
    'snap_rad': (.02, .001, .10),
}


def training_imu_mapping(raw, axis):
    """Determine signs from synchronized encoder-rate versus gyro correlations."""
    records = {}
    blocks = []
    for name in TRAIN[axis]:
        path = raw / (name + '.csv')
        motor_rate = nyquist.read_sweep(path, study.COMMAND, study.OMEGA)
        rows = [row for row in study.csv_rows(path)
                if row.get('imu_t_ns') and row.get('encoder_sample_monotonic_ns')
                and row.get('omega_valid') != '0' and row.get('valid_encoder') != '0'
                and row.get('send_ok') != '0']
        imu = np.array([[study.elapsed_on_sensor_clock(row, float(row['elapsed_s']), 'imu_t_ns'),
                         *(study.number(row.get('gyro_' + channel)) for channel in 'xyz')]
                        for row in rows])
        imu = imu[np.all(np.isfinite(imu), axis=1)]
        measured = np.interp(imu[:, 0], motor_rate.t_output, motor_rate.y)
        x = np.column_stack((measured, imu[:, 1:]))
        records[name] = np.corrcoef(x.T)[0, 1:].tolist()
        blocks.append((x - x.mean(axis=0)) / x.std(axis=0))
    pooled = np.corrcoef(np.concatenate(blocks).T)[0, 1:]
    channel = int(np.argmax(abs(pooled)))
    sign = int(np.sign(pooled[channel]))
    expected = {'pitch': 1, 'yaw': 2}[axis]
    if channel != expected:
        raise ValueError(f'{axis}: dominant gyro channel differs from the calibrated mount axis')
    return dict(channel='xyz'[channel], sign=sign, pooled=pooled.tolist(), runs=records)


def grid_for(t, angle):
    if np.max(np.diff(t)) > 3 * np.median(np.diff(t)):
        raise ValueError('encoder gap exceeds three sample periods')
    grid = np.arange(t[0], t[-1] + DT, DT)
    drive = interpolate.PchipInterpolator(t, angle, extrapolate=False)(np.minimum(grid, t[-1]))
    return grid, drive


def turning_points(drive):
    slope = np.diff(drive, prepend=drive[0]) >= 0
    return np.r_[0, np.flatnonzero(slope[1:] != slope[:-1]) + 1, len(drive)]


def play_position(drive, width, turns=None, snap=0., initial=None):
    """Apply play of full width W. Optional breakaway gives a slip of snap rad."""
    if width == 0 and snap == 0:
        return drive.copy()
    b = width / 2
    state = drive[0] if initial is None else float(np.clip(initial, drive[0] - b, drive[0] + b))
    if not snap:
        # A composition of clips is another clip. Scan the cumulative
        # constraints in parallel, then apply them to the initial play state.
        lower, upper = drive - b, drive + b
        span = 1
        while span < len(drive):
            lo = np.clip(lower[:-span], lower[span:], upper[span:])
            hi = np.clip(upper[:-span], lower[span:], upper[span:])
            lower[span:], upper[span:] = lo, hi
            span *= 2
        return np.clip(state, lower, upper)
    turns = turning_points(drive) if turns is None else turns
    out = np.empty_like(drive)
    for lo, hi in zip(turns[:-1], turns[1:]):
        x = drive[lo:hi]
        positive = drive[lo] >= drive[max(0, lo - 1)]
        direction = 1 if positive else -1
        ahead = np.maximum(direction * (x - state) - b, 0.)
        ahead = snap * np.maximum(np.ceil(ahead / snap) - 1, 0)
        out[lo:hi] = state + direction * ahead
        state = out[hi - 1]
    return out


def play_fundamental(amplitude, width):
    """Complex first harmonic of backlash. Amplitude is motor angle, W is full play."""
    amplitude = np.asarray(amplitude, dtype=float)
    ratio = np.divide(width, amplitude, out=np.full_like(amplitude, np.inf), where=amplitude > 0)
    inside = ratio < 2
    q = np.clip(1 - ratio, -1., 1.)
    real = .5 + (np.arcsin(q) + q * np.sqrt(1 - q**2)) / np.pi
    r = np.where(inside, ratio, 0.)
    return np.where(inside, real - 1j * r * (2 - r) / np.pi, 0j)


def load_run(raw, name, mapping):
    path = raw / (name + '.csv')
    manifest = study.read_json(path.with_suffix('.json'))
    metadata = manifest['args']
    motor = nyquist.read_sweep(path, study.COMMAND, study.ENCODER)
    motor_rate = nyquist.read_sweep(path, study.COMMAND, study.OMEGA)
    delay = study.Mpu9255Fifo.DLPF_DELAY_S.get(manifest['imu_bias']['dlpf_config'], 0.)
    sign = mapping['sign']
    stage = study.read_stage(path, motor, sign, sign, delay)
    by_time = {study.number(row['elapsed_s']): row for row in study.csv_rows(path)}
    imu_rows = [by_time[time] for time in motor.t_output
                if by_time[time].get('imu_t_ns') and
                all(math.isfinite(study.number(by_time[time].get(column))) for column in study.IMU_COLUMNS) and
                any(study.number(by_time[time].get(column)) != 0 for column in study.IMU_COLUMNS[:3])]
    if len(imu_rows) != len(stage.rate.y) or not all(
            int(row['imu_t_ns']) > 0 and int(row['encoder_sample_monotonic_ns']) > 0 for row in imu_rows):
        raise ValueError(f'{name}: missing phase labels or acquisition timestamps for stage IMU')
    motor_at_imu = np.interp(stage.rate.t_output, motor_rate.t_output, motor_rate.y)
    rest = np.array([row['phase'] in ('rest', 'settle') and float(row['phase_elapsed_s']) >= .25
                     for row in imu_rows]) & (abs(motor_at_imu) <= .035)
    if np.sum(rest) < 8:
        raise ValueError(f'{name}: insufficient late rest samples for gyro bias')
    xyz = np.array([[float(row['gyro_' + c]) for c in 'xyz'] for row in imu_rows])
    bias = np.median(xyz[rest], axis=0)
    rate_bias = sign * (bias[1] if motor.axis == 'pitch' else
                       imu_yaw_rate(bias[0], bias[2], np.median(stage.tilt), ImuMount()))
    imu = replace(stage.rate, y=stage.rate.y - rate_bias)
    t = imu.t_output
    keep = (t >= motor.t_output[0]) & (t <= motor.t_output[-1])
    if np.max(np.diff(t)) > 3 * np.median(np.diff(t)):
        raise ValueError(f'{name}: unsupported IMU acquisition gap')
    grid, drive = grid_for(motor.t_output, motor.y)
    t, rate = t[keep], imu.y[keep]
    legacy_ramp = None
    steps = ()
    if 'steps' in name or 'ramp' in name:
        legacy_ramp = study.read_ramp(path, motor, stage)
        steps = tuple((legacy_ramp.t[lo], legacy_ramp.t[hi - 1], cmd)
                      for lo, hi, cmd in legacy_ramp.strokes)
        if not steps:
            raise ValueError(f'{name}: no usable step and settle segments')
        starts = [lo for lo, _, _ in steps]
        blocks = np.maximum(0, np.searchsorted(starts, t, side='right') - 1)
    else:
        blocks = ((t - t[0]) / 2.).astype(int)
    chirp_band = tuple(map(float, metadata['chirp'].split(',')[:2])) if metadata.get('chirp') else None
    return Run(name, motor, imu, t, np.interp(t, motor.t_output, motor.y), rate, grid, drive,
               turning_points(drive), steps, blocks, bias, int(rest.sum()),
               manifest['imu_bias']['std_rad_s'], chirp_band, legacy_ramp)


def stage_filter(params, t, position):
    """Apply the continuous rate transfer on a 5 ms grid via the Tustin transform."""
    u = np.gradient(position, DT)
    tau, wn, zeta = (params.get(key) for key in ('tau_s', 'wn_rad_s', 'zeta'))
    if tau or wn:
        den = [tau, 1.] if tau else [1., 2 * zeta * wn, wn**2]
        num = [1.] if tau else [wn**2]
        b, a = signal.bilinear(num, den, fs=1 / DT)
        u, _ = signal.lfilter(b, a, u, zi=signal.lfilter_zi(b, a) * u[0])
    delay = params.get('delay_s', 0.)
    return params['gain'] * np.interp(t - delay, t, u, left=u[0])


def predict_rate(run, params, motor_angle=None, initial=None):
    if motor_angle is None:
        grid, drive, turns = run.grid, run.drive, run.turns
    else:
        grid, drive = grid_for(*motor_angle)
        turns = turning_points(drive)
    pos = play_position(drive, params.get('width_rad', 0.), turns, params.get('snap_rad', 0.), initial)
    return np.interp(run.time, grid, stage_filter(params, grid, pos))


def parameters(model, values):
    return dict(zip(model.names, map(float, values)))


def weights_for(runs, masks):
    return [mask / np.sqrt(max(1., np.sum(mask**2))) for mask in masks]


def fit_model(runs, model, masks, seed=None):
    weights = weights_for(runs, masks)
    guess, low, high = np.array([PARAMETERS[key] for key in model.names]).T

    def residual(values):
        params = parameters(model, values)
        return np.concatenate([(predict_rate(run, params) - run.rate) * weight
                               for run, weight in zip(runs, weights)])

    # A quantized breakaway trajectory is not differentiable in the snap size.
    if model.snap:
        return optimize.minimize(lambda p: np.sum(residual(p)**2), guess if seed is None else seed,
                                 bounds=list(zip(low, high)), method='Powell',
                                 options={'maxiter': 35, 'xtol': 3e-4}).x
    if seed is None:
        seeds = [guess]
        if model.delay and model.order:
            shifted = guess.copy()
            shifted[model.names.index('delay_s')] = .08
            seeds.append(shifted)
    else:
        seeds = [seed]
    fits = [optimize.least_squares(residual, x, bounds=(low, high), x_scale='jac', max_nfev=90,
                                  ftol=1e-6, diff_step=2e-4) for x in seeds]
    return min(fits, key=lambda result: result.cost).x


def validation_error(runs, params, masks):
    return float(np.sqrt(np.mean([np.mean((predict_rate(run, params)[mask] - run.rate[mask])**2)
                                  for run, mask in zip(runs, masks) if np.any(mask)])))


def cv_score(runs, model):
    errors, fits = [], []
    for fold in range(FOLDS):
        valid = [run.blocks % FOLDS == fold for run in runs]
        fit = fit_model(runs, model, [~mask for mask in valid])
        params = parameters(model, fit)
        fits.append(params)
        errors.append(validation_error(runs, params, valid))
    errors = np.asarray(errors)
    return dict(model=model.label, parameters=len(model.names), fold_rmse_rad_s=errors.tolist(),
                fold_parameters=fits,
                mean_rmse_rad_s=float(errors.mean()), se_rmse_rad_s=float(errors.std(ddof=1) / np.sqrt(FOLDS)))


def bootstrap_intervals(runs, model, values, count=BOOTSTRAPS):
    rng = np.random.default_rng(20261203)
    refits = []
    for _ in range(count):
        masks = []
        for run in runs:
            groups = int(run.blocks.max() + 1)
            multiplicities = rng.multinomial(groups, np.full(groups, 1 / groups))
            masks.append(np.sqrt(multiplicities[run.blocks]))
        refits.append(fit_model(runs, model, masks, values))
    draws = np.asarray(refits)
    interval = np.quantile(draws, (.025, .975), axis=0).T
    correlation = None
    if model.delay and model.order:
        i = model.names.index('delay_s')
        name = 'tau_s' if model.order == 1 else 'wn_rad_s'
        correlation = float(np.corrcoef(draws[:, i], draws[:, model.names.index(name)])[0, 1])
    return dict(zip(model.names, interval.tolist())), correlation


def identifiability(intervals, max_hz):
    reason = {}
    for key, (lo, hi) in intervals.items():
        _, minimum, maximum = PARAMETERS[key]
        limits = .015 * (maximum - minimum)
        if lo <= minimum + limits or hi >= maximum - limits:
            reason[key] = '95% interval approaches a search bound'
        elif key == 'tau_s' and 1 / (2 * np.pi * lo) > max_hz:
            reason[key] = f'95% interval allows a pole outside the {max_hz:g} Hz assessment band'
        elif key == 'wn_rad_s' and hi > 2 * np.pi * max_hz:
            reason[key] = f'95% interval allows a natural frequency outside the {max_hz:g} Hz assessment band'
        elif key == 'delay_s' and lo < DT:
            reason[key] = '95% interval includes delays below the 5 ms simulation resolution'
    return reason


def select_model(runs, axis):
    candidates = [Structure(order, delay, axis == 'yaw')
                  for order in (0, 1, 2) for delay in (False, True)]
    if axis == 'yaw':
        candidates.insert(0, Structure(0))
        candidates.append(Structure(1, play=True, snap=True))
    masks = [np.ones(len(run.time), dtype=bool) for run in runs]
    results = [cv_score(runs, model) for model in candidates]
    best = min(results, key=lambda item: item['mean_rmse_rad_s'])
    cutoff = best['mean_rmse_rad_s'] + best['se_rmse_rad_s']
    order = sorted(range(len(candidates)), key=lambda i: (
        results[i]['mean_rmse_rad_s'] > cutoff, results[i]['parameters']
        if results[i]['mean_rmse_rad_s'] <= cutoff else results[i]['mean_rmse_rad_s'],
        results[i]['mean_rmse_rad_s']))
    rejected = []
    for i in order:
        model = candidates[i]
        values = fit_model(runs, model, masks)
        params = parameters(model, values)
        intervals, tradeoff = bootstrap_intervals(runs, model, values)
        weak = identifiability(intervals, MAX_FIT_HZ)
        result = dict(model=model.label, values=params, interval_95=intervals, unsupported=weak,
                      delay_dynamic_correlation=tradeoff)
        if not weak:
            break
        rejected.append(result)
    else:
        raise ValueError(f'{axis}: no identifiable stage model')
    # Diagnose the delay/lag tradeoff even when simplicity selects a smaller model.
    joint = Structure(1, True, axis == 'yaw')
    if joint != model and not any(item['model'] == joint.label for item in rejected):
        trial = fit_model(runs, joint, masks)
        trial_params = parameters(joint, trial)
        trial_intervals, correlation = bootstrap_intervals(runs, joint, trial)
        rejected.append(dict(model=joint.label, values=trial_params, interval_95=trial_intervals,
                             unsupported=identifiability(trial_intervals, MAX_FIT_HZ),
                             delay_dynamic_correlation=correlation))
    return params, dict(candidates=results, one_se_threshold_rad_s=cutoff, selected=result,
                        other_full_train_fits=rejected)


def motor_replay(path, fixed):
    samples, _ = load_sweep_samples(path)
    samples = with_f5_limit_geometry(samples, _load_manifest(path.with_suffix('.json')))
    run = _axis_samples(samples, path.stem.split('-')[0])
    return _simulate_discrete_sequence(run, coeffs=fixed['coefficients'], delay_s=fixed['delay_s'],
                                       model_name=F5_LIMIT_MODEL)


def linear_stage(params, f):
    s = 2j * np.pi * f
    h = params['gain'] * np.exp(-s * params.get('delay_s', 0.))
    if 'tau_s' in params:
        h /= 1 + s * params['tau_s']
    if 'wn_rad_s' in params:
        wn = params['wn_rad_s']
        h *= wn**2 / (s**2 + 2 * params['zeta'] * wn * s + wn**2)
    return h


def stage_response(params, f, amplitude=np.inf):
    width = params.get('width_rad', 0.)
    snap = params.get('snap_rad', 0.)
    amplitude = np.asarray(amplitude, dtype=float)
    if not snap:
        return linear_stage(params, f) * play_fundamental(amplitude, width)
    # The equivalent gain of rate-independent breakaway depends on motor
    # amplitude only. Extract the last cycle after allowing play to settle.
    phase = np.linspace(0, 6 * np.pi, 3 * 2048, endpoint=False)
    unit_sine = np.cos(phase)
    basis = 2 * np.exp(-1j * phase[-2048:]) / 2048

    def fundamental(a):
        if not np.isfinite(a):
            return 1 + 0j
        if a <= 0:
            return 0j
        return np.dot(play_position(a * unit_sine, width, snap=snap)[-2048:], basis) / a

    equivalent = np.array([fundamental(a) for a in amplitude.flat]).reshape(amplitude.shape)
    return linear_stage(params, f) * equivalent


def angle_from_rate(t, rate):
    return integrate.cumulative_trapezoid(rate, t, initial=0.)


def score(actual, predicted):
    valid = np.isfinite(predicted)
    error = predicted[valid] - actual[valid]
    variance = np.var(actual[valid])
    return dict(samples=int(valid.sum()), rmse=float(np.sqrt(np.mean(error**2))),
                vaf_pct=float(100 * (1 - np.var(error) / variance)) if variance else None)


def time_validation(raw, run, params, fixed):
    path = raw / (run.name + '.csv')
    predicted = predict_rate(run, params)
    # Replay the motor once across the whole recording to preserve play history.
    sim = motor_replay(path, fixed)
    motor = sim['t'], sim['theta_pred']
    chained = predict_rate(run, params, motor)
    stage_angle = angle_from_rate(run.time, run.rate)
    stage_model = angle_from_rate(run.time, predicted)
    chain_angle = angle_from_rate(run.time, chained)
    traces = [run.angle, np.interp(run.time, *motor), stage_angle, stage_model, chain_angle]
    angles = np.full((len(traces), len(run.time)), np.nan)
    segments = []
    for start, end, _ in run.steps:
        lo, hi = run.time.searchsorted(start), run.time.searchsorted(end, side='right')
        if hi - lo < 2:
            continue
        for trace, angle in zip(traces, angles):
            angle[lo:hi] = trace[lo:hi] - trace[lo]
        sl = slice(lo, hi)
        segments.append(dict(start_s=float(run.time[lo]), end_s=float(run.time[hi - 1]),
                             stage_angle=score(angles[2, sl], angles[3, sl]),
                             chained_angle=score(angles[2, sl], angles[4, sl])))
    metrics = dict(stage_rate=score(run.rate, predicted), stage_angle=score(angles[2], angles[3]),
                   chained_rate=score(run.rate, chained), chained_angle=score(angles[2], angles[4]),
                   segments=segments)
    phases = [(study.number(row['elapsed_s']) - study.number(row['phase_elapsed_s']),
               study.number(row['elapsed_s'])) for row in study.csv_rows(path) if row['phase'] == 'settle']
    # Coalesce settle rows by their phase origin (serialized clocks differ at machine epsilon).
    settle = {}
    for start, end in phases:
        settle[round(start, 6)] = end
    return metrics, dict(time=run.time, angles=angles, stage_rate=run.rate, predicted_rate=predicted,
                         chained_rate=chained, motor_rate=np.gradient(run.angle, run.time),
                         motor_model_rate=np.interp(run.time, sim['t'], sim['omega_pred']),
                         settle=list(settle.items()))


def chirp_response(run, rate=None, motor_input=False):
    sweep = run.imu
    if rate is not None:
        y = np.interp(sweep.t_output, run.time, rate)
        sweep = replace(sweep, y=y)
    if motor_input:
        x = np.interp(sweep.t_output, run.motor.t_output, run.motor.y)
        sweep = replace(sweep, t_input=sweep.t_output, u=x)
    fr = study.angular_response(nyquist.welch_response([sweep], N_PER_SEGMENT))
    f = fr.frequency_hz
    band = (f >= run.chirp_band[0]) & (f <= run.chirp_band[1])
    return replace(fr, gain=np.where(band, fr.gain, np.nan + 1j*np.nan),
                   coherence=np.where(band, fr.coherence, np.nan))


def complex_dict(x):
    if not np.isfinite(x):
        return None
    return dict(real=float(np.real(x)), imag=float(np.imag(x)))


def complex_error(measured, predicted):
    if not (np.isfinite(measured) and np.isfinite(predicted) and abs(measured) and abs(predicted)):
        return None
    ratio = predicted / measured
    return dict(gain_db=float(20 * np.log10(abs(ratio))), phase_deg=float(np.angle(ratio, deg=True)))


def sine_validation(run, params, fixed):
    points = study.describing_points([(run.motor, run.imu, run.noise)], DISCARD_CYCLES)
    rows = []
    for f, point in points.items():
        if not (np.isfinite(point.gain) and np.isfinite(point.motor_gain)):
            continue
        resolved = (run.name not in UNRESOLVED and point.stage_motion_resolved
                    and point.coherence >= COHERENCE and point.motor_coherence >= COHERENCE)
        model = stage_response(params, f, point.motor_amplitude)
        e2e = study.candidate_response(fixed, f) * model
        measured = point.gain * point.motor_gain
        row = dict(frequency_hz=f, motor_amplitude_rad=point.motor_amplitude, coherence=point.coherence,
                   motor_coherence=point.motor_coherence, cycles=point.cycles, resolved=resolved,
                   measured=complex_dict(measured), measured_motor=complex_dict(point.motor_gain),
                   measured_stage=complex_dict(point.gain))
        if resolved:
            row.update(predicted=complex_dict(e2e), predicted_stage=complex_dict(model),
                       stage_error=complex_error(point.gain, model), chained_error=complex_error(measured, e2e))
            if run.motor.axis == 'yaw':
                linear = linear_stage(params, f)
                row.update(measured_minus_inverse=complex_dict(-1 / point.gain),
                           measured_minus_inverse_play=complex_dict(-linear / point.gain),
                           predicted_minus_inverse=complex_dict(-1 / model) if abs(model) else None,
                           predicted_minus_inverse_play=complex_dict(-linear / model) if abs(model) else None)
        rows.append(row)
    return rows


def chirp_validation(raw, run, params, fixed):
    sim = motor_replay(raw / (run.name + '.csv'), fixed)
    commanded = predict_rate(run, params, (sim['t'], sim['theta_pred']))
    conditioned = predict_rate(run, params)
    measured = chirp_response(run)
    measured_stage = chirp_response(run, motor_input=True)
    predicted = chirp_response(run, rate=commanded)
    predicted_stage = chirp_response(run, rate=conditioned, motor_input=True)
    rows = []
    for i, f in enumerate(measured.frequency_hz):
        if not np.isfinite(measured.gain[i]):
            continue
        resolved = bool(measured.coherence[i] >= COHERENCE)
        stage_resolved = bool(resolved and measured_stage.coherence[i] >= COHERENCE)
        rows.append(dict(frequency_hz=float(f), coherence=float(measured.coherence[i]), resolved=resolved,
                         stage_coherence=float(measured_stage.coherence[i]), stage_resolved=stage_resolved,
                         measured=complex_dict(measured.gain[i]), measured_stage=complex_dict(measured_stage.gain[i]),
                         predicted=complex_dict(predicted.gain[i]),
                         predicted_stage=complex_dict(predicted_stage.gain[i]),
                         stage_error=complex_error(measured_stage.gain[i], predicted_stage.gain[i])
                         if stage_resolved else None,
                         chained_error=complex_error(measured.gain[i], predicted.gain[i]) if resolved else None))
    return rows


def yaw_evidence_band(amplitude, sine_points):
    """Frequency span resolved within 10% of the assumed motor amplitude."""
    if amplitude is None:
        return None
    matched = [row['frequency_hz'] for row in sine_points
               if row['resolved'] and abs(row['motor_amplitude_rad'] / amplitude - 1) <= .10]
    return (min(matched), max(matched)) if len(matched) >= 2 else None


def margin_rows(axis, params, fixed, empirical, yaw_points):
    f = np.geomspace(.005, 8, 6000)
    scenarios = (None,) if axis == 'pitch' else (.12, .25, None)
    results = []
    for amplitude in scenarios:
        stage = stage_response(params, f, np.inf if amplitude is None else amplitude)
        plant = study.candidate_response(fixed, f) * stage
        support = (.15, 4.) if axis == 'pitch' else yaw_evidence_band(amplitude, yaw_points)
        for delay in DELAYS:
            for kp in GAINS[axis]:
                loop = study.loop_response(plant, f, kp, delay)
                result = nyquist.stability_margins(f, loop, np.ones(len(f)), 1)

                def supported(crossover):
                    return bool(support and crossover is not None and support[0] <= crossover <= support[1])

                ref = empirical.get((axis, kp)) if delay == 70 and (
                    axis == 'pitch' or support) else None
                results.append(dict(amplitude_rad=amplitude, kp=kp, delay_ms=delay,
                                    pm_in_band=supported(result['gain_crossover_hz']),
                                    gm_in_band=supported(result['phase_crossover_hz']),
                                    evidence_band_hz=support, empirical_70ms=ref, **result))
    return results


def empirical_margins(raw, path=None):
    path = path if path is not None else raw.parent / 'analysis' / 'summary.json'
    if not path.is_file():
        return {}, None
    summary = study.read_json(path)
    refs = {}
    for axis, label in (('pitch', 'sine 0.12 rad'), ('yaw', 'sine 0.25 rad')):
        measured = next(item for item in summary['axes'][axis]['measured_responses']
                        if item['label'] == label and item['source'] == 'stage')
        for row in measured['margins']:
            if row['extra_delay_ms'] == 70 and row['kp'] in GAINS[axis]:
                refs[axis, row['kp']] = row
    return refs, str(path)


def stuck_metrics(run, params):
    legacy = run.legacy_ramp
    baseline = study.coupling_metrics(legacy, .01, .005)
    t = run.time
    motor = np.interp(t, legacy.t, legacy.motor_rate)
    predicted = predict_rate(run, params)
    low_rate = np.zeros(len(t), dtype=bool)
    for start, end, command in run.steps:
        if math.isclose(abs(command), .05):
            low_rate |= (t >= start) & (t <= end)
    moving = abs(motor) >= .01
    return dict(legacy=baseline, current={
        group: dict(samples=int(mask.sum()),
                    measured_pct=float(100 * np.mean(abs(run.rate[mask]) <= .005)),
                    predicted_pct=float(100 * np.mean(abs(predicted[mask]) <= .005)))
        for group, mask in [('all_ramp', moving), ('0.05_rad_s_strokes', moving & low_rate)]})


def fit_frozen_motor(raw, axis, output):
    """Reproduce the fixed base fitter's parameters from training steps only."""
    path = raw / f'{axis}-steps-train.csv'
    fit_path = output / f'{axis}-motor-fit.json'
    completed = subprocess.run(
        [sys.executable, '-m', 'tools.fit_gimbal_response', str(path),
         '--manifest', str(path.with_suffix('.json')), '--report-json', str(fit_path)],
        check=True, capture_output=True, text=True,
    )
    report = study.read_json(fit_path)
    entry = report['axes'][axis]
    if entry['selected_model'] != F5_LIMIT_MODEL:
        raise ValueError(f'{axis}: base fitter did not select {F5_LIMIT_MODEL}\n{completed.stdout}')
    fixed = next(item for item in entry['model_comparison'] if item['model'] == F5_LIMIT_MODEL)
    return fixed, report, fit_path


def run_study(raw, output, empirical_path=None):
    from tools import render_stage_plant_study as render

    output.mkdir(parents=True, exist_ok=True)
    summary = dict(format='idcs.camera_stage_plant_study', version=1, raw_directory=str(raw),
                   train=TRAIN, held_out=HOLDOUT, unresolved=UNRESOLVED,
                   settings=dict(bootstrap_replicates=BOOTSTRAPS, folds=FOLDS, grid_dt_s=DT,
                                 coherence_min=COHERENCE, nperseg=N_PER_SEGMENT, discard_cycles=DISCARD_CYCLES),
                   axes={})
    fits, overlays = {}, {}
    for axis in TRAIN:
        print(f'{axis}: fitting on training recordings', flush=True)
        mapping = training_imu_mapping(raw, axis)
        runs = [load_run(raw, name, mapping) for name in TRAIN[axis]]
        params, model = select_model(runs, axis)
        fixed, report, fit_path = fit_frozen_motor(raw, axis, output)
        fits[axis] = mapping, runs, params, fixed, report, fit_path
        result = dict(imu_mapping=mapping, selection=model, motor_model=fixed,
                      training_errors={run.name: score(run.rate, predict_rate(run, params)) for run in runs},
                      recordings={}, holdout={})
        summary['axes'][axis] = result
        if axis == 'yaw':
            result['ramp'] = stuck_metrics(runs[1], params)
    # No holdout recording is loaded until both model structures and parameters are frozen.
    empirical, summary['empirical_source'] = empirical_margins(raw, empirical_path)
    for axis, (mapping, training, params, fixed, motor_report, fit_path) in fits.items():
        print(f'{axis}: scoring frozen models on held-out recordings', flush=True)
        result = summary['axes'][axis]
        names = HOLDOUT[axis] + (UNRESOLVED if axis == 'yaw' else ())
        holdouts = [load_run(raw, name, mapping) for name in names]
        for run in training + holdouts:
            result['recordings'][run.name] = dict(imu_samples=len(run.time), rest_samples=run.rest_count,
                                                 residual_gyro_bias_xyz_rad_s=run.rest_bias.tolist())
        for run in holdouts:
            path = raw / (run.name + '.csv')
            is_step = bool(run.steps)
            data = result['holdout'][run.name] = {}
            if run.name not in UNRESOLVED:
                data['motor_validation'] = build_validation_report(
                    motor_report, fit_report_path=fit_path, validation_csv=path, axes_to_score=(axis,),
                    continuous=not is_step)
            if is_step:
                data['time'], overlays[axis] = time_validation(raw, run, params, fixed)
                data['legacy_stroke_gain'] = study.stroke_metrics(run.legacy_ramp)['stage_over_motor']
            elif 'sine' in run.name:
                data['sine'] = sine_validation(run, params, fixed)
            else:
                data['chirp'] = chirp_validation(raw, run, params, fixed)
        if axis == 'pitch':
            run = training[1]
            measured = chirp_response(run)
            result['train_chirp'] = [
                dict(frequency_hz=float(f), measured=complex_dict(g), coherence=float(c), resolved=bool(c >= COHERENCE))
                for f, g, c in zip(measured.frequency_hz, measured.gain, measured.coherence) if np.isfinite(g)]
            gains = [abs(complex(point['measured_stage']['real'], point['measured_stage']['imag']))
                     for item in result['holdout'].values() for point in item.get('sine', []) if point['resolved']]
            result['pitch_median_stage_motor_sine_gain'] = float(np.median(gains))
        else:
            result['legacy_training_stroke_gain'] = study.stroke_metrics(training[0].legacy_ramp)['stage_over_motor']
        yaw_points = result['holdout'].get('yaw-sine-0p25', {}).get('sine', [])
        result['margins'] = margin_rows(axis, params, fixed, empirical, yaw_points)
    summary['data_sufficiency'] = render.data_sufficiency(summary)
    (output / 'summary.json').write_text(
        json.dumps(study.finite_json(summary), indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (output / 'REPORT.md').write_text(render.markdown(summary), encoding='utf-8')
    render.figures(output, summary, overlays)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path, help='directory with the recorded CSV and JSON pairs')
    parser.add_argument('--output-dir', type=Path, default=Path('out/sysid-20261203-stage'))
    parser.add_argument('--empirical-summary', type=Path, help='12-02 empirical summary.json')
    args = parser.parse_args(argv)
    run_study(args.raw, args.output_dir, args.empirical_summary)


if __name__ == '__main__':
    main()
