#!/usr/bin/env python3
"""Fit and validate camera-stage models using recorded 2026-12-02 sweeps."""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import sys
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from itertools import product, repeat
from pathlib import Path

import numpy as np
from scipy import integrate, interpolate, optimize, signal

from common.gimbal.slip_monitor import ImuMount, imu_yaw_rate
from tools import analyze_sysid_nyquist as nyquist
from tools import run_sysid_study_analysis as study
from tools import stage_backlash_inertia as inertia
from tools import pitch_imu_fusion as fusion
from tools.pitch_segment_replay import ANGLE_SCALE_S, segment_sampler
from tools.fit_gimbal_response import (
    F5_LIMIT_MODEL, _axis_samples, _load_manifest, _simulate_discrete_sequence,
    load_sweep_samples, with_f5_limit_geometry,
)
from tools.validate_gimbal_fit import build_validation_report

TRAIN = {
    'pitch': ('pitch-steps-train', 'pitch-chirp-0p12', 'pitch-ramp-c11', 'pitch-ramp-c15a', 'pitch-ramp-c19'),
    'yaw': ('yaw-steps-train', 'yaw-ramp'),
}
HOLDOUT = {
    'pitch': ('pitch-steps-valid', 'pitch-sine-0p05', 'pitch-sine-0p12', 'pitch-ramp-c15b'),
    'yaw': ('yaw-steps-valid', 'yaw-sine-0p25', 'yaw-chirp-0p12'),
}
PITCH_RAMPS = (*TRAIN['pitch'][2:], HOLDOUT['pitch'][-1])
PITCH_REFERENCE_HZ = 2.
UNRESOLVED = ('yaw-sine-0p05', 'yaw-sine-0p12')
GAINS = {'pitch': (3, 4, 5, 7), 'yaw': (1.5, 2, 3)}
DELAYS = (50, 70, 90)
COHERENCE = .6
N_PER_SEGMENT = 256
DISCARD_CYCLES = 1
DT = .005
FOLDS = 5
BOOTSTRAPS = 120
DEFAULT_JOBS = os.cpu_count() or 1
MAX_FIT_HZ = 4.
GRID = np.geomspace(.1, 8., 400)
CONTACT_GRID = np.unique(np.r_[np.geomspace(.005, 8., 145), np.geomspace(.07, 3., 180)])


@dataclass(frozen=True)
class Run:
    name: str
    motor: nyquist.Sweep
    imu: nyquist.Sweep
    time: np.ndarray
    angle: np.ndarray
    rate: np.ndarray
    axis_gyro: np.ndarray
    grid: np.ndarray
    drive: np.ndarray
    inertia_grid: np.ndarray
    inertia_drive: np.ndarray
    turns: np.ndarray
    steps: tuple[tuple[float, float, float], ...]
    blocks: np.ndarray
    rest_bias: np.ndarray
    rest_count: int
    noise: float
    chirp_band: tuple[float, float] | None
    legacy_ramp: study.Ramp | None
    tilt: np.ndarray | None
    pitch_acceleration: np.ndarray | None = None
    pitch_gyro: np.ndarray | None = None
    pitch_rest: np.ndarray | None = None
    encoder_origin: float = 0.
    fused_angle: np.ndarray | None = None
    fused_rate: np.ndarray | None = None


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


@dataclass(frozen=True)
class ContactStructure:
    viscous: bool = False
    coulomb: bool = False
    delay: bool = False
    fixed: tuple[tuple[str, float], ...] = ()
    asymmetric: bool = False
    load: bool = False

    @property
    def names(self):
        names = ('width_rad', 'wn_rad_s', 'zeta', 'gain')
        names += ('viscous_per_s',) if self.viscous else ()
        names += ('coulomb_rad_s2',) if self.coulomb else ()
        names += ('delay_s',) if self.delay else ()
        names += ('log_stiffness_ratio',) if self.asymmetric else ()
        names += ('a_load_rad_s2',) if self.load else ()
        return tuple(name for name in names if name not in dict(self.fixed))

    @property
    def label(self):
        terms = ['backlash + inertia']
        if self.asymmetric:
            terms.append('asymmetric stiffness')
        if self.viscous:
            terms.append('viscous')
        if self.coulomb:
            terms.append('Coulomb')
        if self.load:
            terms.append('constant load')
        if self.delay:
            terms.append('delay')
        terms.extend(f'{name} fixed at {value:.3g}' for name, value in self.fixed)
        return ' + '.join(terms)


PARAMETERS = {
    'gain': (.8, .1, 1.6),
    'tau_s': (.06, .002, .5),
    'wn_rad_s': (16., 3., 2 * np.pi * 15),
    'zeta': (.85, .2, 3.),
    'delay_s': (.025, 0., .25),
    'width_rad': (.12, .002, .40),
    'snap_rad': (.02, .001, .10),
}
CONTACT_PARAMETERS = {
    **PARAMETERS,
    'gain': (.9, .45, 1.5),
    'width_rad': (.10, 0., .45),
    'wn_rad_s': (14., 3., 2 * np.pi * 12),
    'zeta': (.25, 0., 1.5),
    'viscous_per_s': (3., 0., 35.),
    'coulomb_rad_s2': (1., 0., 16.),
    'delay_s': (.025, 0., .15),
    'log_stiffness_ratio': (0., -np.log(9.), np.log(9.)),
    'a_load_rad_s2': (1.5, -16., 16.),
}
BASELINE = {'pitch': Structure(1), 'yaw': Structure(1, play=True)}


def recording_path(raw, name, pitch_ramps=None):
    directory = pitch_ramps if pitch_ramps is not None and name in PITCH_RAMPS else raw
    return directory / (name + '.csv')


def training_imu_mapping(raw, axis, pitch_ramps=None):
    """Determine signs from synchronized encoder-rate versus gyro correlations."""
    records = {}
    blocks = []
    for name in TRAIN[axis]:
        path = recording_path(raw, name, pitch_ramps)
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


def grid_for(t, angle, dt=DT):
    if np.max(np.diff(t)) > 3 * np.median(np.diff(t)):
        raise ValueError('encoder gap exceeds three sample periods')
    grid = np.arange(t[0], t[-1] + dt, dt)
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


def load_run(raw, name, mapping, pitch_ramps=None):
    path = recording_path(raw, name, pitch_ramps)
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
    high_grid, high_drive = grid_for(motor.t_output, motor.y, inertia.INTERNAL_DT)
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
    channel = 'xyz'.index(mapping['channel'])
    axis_gyro = sign * (xyz[keep, channel] - bias[channel])
    # Gravity projection in the +gyro Y angle convention, independent of
    # the gyro integration and the legacy complementary-filtered ramp trace.
    tilt = None
    pitch = {}
    if motor.axis == 'pitch':
        acceleration = np.array([(float(row['acc_x']), float(row['acc_z'])) for row in imu_rows])[keep]
        tilt = sign * fusion.tilt_angle(acceleration) if name in PITCH_RAMPS else None
        pitch = dict(pitch_acceleration=acceleration, pitch_gyro=xyz[keep, 1], pitch_rest=rest[keep],
                     encoder_origin=manifest['sign'] * manifest['start_counts'][0] * manifest['rad_per_count'])
    return Run(name, motor, imu, t, np.interp(t, motor.t_output, motor.y), rate, axis_gyro,
               grid, drive, high_grid, high_drive,
               turning_points(drive), steps, blocks, bias, int(rest.sum()),
               manifest['imu_bias']['std_rad_s'], chirp_band, legacy_ramp, tilt, **pitch)


def fuse_pitch(run, calibration, sign):
    angle, rate = fusion.estimate(run.time, run.pitch_gyro, run.pitch_acceleration, calibration)
    return replace(run, fused_angle=sign * angle, fused_rate=sign * rate, tilt=sign * fusion.tilt_angle(run.pitch_acceleration))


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


def contact_inputs(run, params, motor_angle, initial):
    if motor_angle is None:
        grid, drive = run.inertia_grid, run.inertia_drive
    else:
        grid, drive = grid_for(*motor_angle, dt=inertia.INTERNAL_DT)
    if initial is None:
        initial = params.get('initial_fractions', {}).get(run.name, 0.)
    return grid, drive, initial


def predict_rate(run, params, motor_angle=None, initial=None):
    if params.get('contact'):
        grid, drive, initial = contact_inputs(run, params, motor_angle, initial)
        return inertia.sample_rate(params, grid, drive, run.time, initial)
    if motor_angle is None:
        grid, drive, turns = run.grid, run.drive, run.turns
    else:
        grid, drive = grid_for(*motor_angle)
        turns = turning_points(drive)
    pos = play_position(drive, params.get('width_rad', 0.), turns, params.get('snap_rad', 0.), initial)
    return np.interp(run.time, grid, stage_filter(params, grid, pos))


def parameters(model, values, runs=()):
    result = dict(zip(model.names, map(float, values)))
    if isinstance(model, ContactStructure):
        result.update(model.fixed)
        result.update(contact=True, initial_fractions={
            run.name: float(value) for run, value in zip(runs, values[len(model.names):])})
    return result


def weights_for(runs, masks):
    return [mask / np.sqrt(max(1., np.sum(mask**2))) for mask in masks]


def fit_model(runs, model, masks, seed=None):
    weights = weights_for(runs, masks)
    if isinstance(model, ContactStructure):
        return fit_contact(runs, model, weights, seed)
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


def fit_contact(runs, model, weights, seed):
    bounds = [CONTACT_PARAMETERS[key] for key in model.names] + [(0., -1., 1.)] * len(runs)
    guess, low, high = np.array(bounds).T
    span = high - low
    samplers = [inertia.rate_sampler(run.inertia_grid, run.inertia_drive, run.time) for run in runs]

    def run_residual(index, params):
        run = runs[index]
        initial = params['initial_fractions'][run.name]
        return (samplers[index](params, initial) - run.rate) * weights[index]

    def unpack(normalized):
        return parameters(model, low + normalized * span, runs)

    def residual(normalized):
        params = unpack(normalized)
        return np.concatenate([run_residual(i, params) for i in range(len(runs))])

    offsets = np.cumsum([0, *(len(run.rate) for run in runs)])
    structural = len(model.names)

    def jacobian(x):
        # Contact transitions are not differentiable at sample boundaries.
        # Use a bounded, nonzero step even for parameters initialized at zero.
        step = .0015
        directions = np.eye(len(x)) * step
        left, right = np.maximum(x - directions, 0.), np.minimum(x + directions, 1.)
        result = np.zeros((offsets[-1], len(x)))
        for i, (a, b) in enumerate(zip(left, right)):
            divisor = b[i] - a[i]
            if i < structural:
                result[:, i] = (residual(b) - residual(a)) / divisor
            else:
                # This initial clearance affects only its own recording.
                index = i - structural
                part = slice(offsets[index], offsets[index + 1])
                result[part, i] = (run_residual(index, unpack(b)) - run_residual(index, unpack(a))) / divisor
        return result

    if seed is None:
        seeds = [guess]
        alternate = {'width_rad': .19, 'wn_rad_s': 30., 'zeta': .6, 'delay_s': .06}
        if all(run.name.startswith('pitch-') for run in runs):
            # Slow reversals support a narrower initial search seed than yaw.
            guess[model.names.index('width_rad')] = .055
            alternate['width_rad'] = .09
        if model.load:
            # Try both preload directions without using holdout offsets.
            alternate['a_load_rad_s2'] = -guess[model.names.index('a_load_rad_s2')]
        seeds.append(np.array([alternate.get(name, value) for name, value in zip(model.names, guess)]
                              + [0.] * len(runs)))
    else:
        seeds = [seed]
    fits = [optimize.least_squares(residual, np.clip((x - low) / span, 0., 1.), jac=jacobian,
                                  bounds=(0., 1.), max_nfev=45, ftol=5e-5, xtol=5e-5)
            for x in seeds]
    return low + min(fits, key=lambda result: result.cost).x * span


def validation_error(runs, params, masks):
    return float(np.sqrt(np.mean([np.mean((predict_rate(run, params)[mask] - run.rate[mask])**2)
                                  for run, mask in zip(runs, masks) if np.any(mask)])))


_worker_runs = ()


def _initialize_fit_worker(runs):
    global _worker_runs
    _worker_runs = runs


def _fit_pool(runs, jobs):
    if jobs == 1:
        return nullcontext()
    workers = min(61, jobs) if sys.platform == 'win32' else jobs
    return ProcessPoolExecutor(max_workers=workers, initializer=_initialize_fit_worker, initargs=(runs,))


def _cv_fold(runs, task):
    model, fold = task
    valid = [run.blocks % FOLDS == fold for run in runs]
    fit = fit_model(runs, model, [~mask for mask in valid])
    params = parameters(model, fit, runs)
    return validation_error(runs, params, valid), params


def _worker_cv_fold(task):
    return _cv_fold(_worker_runs, task)


def _cv_summary(runs, model, folds):
    errors, fits = zip(*folds)
    errors = np.asarray(errors)
    nuisance = len(runs) if isinstance(model, ContactStructure) else 0
    return dict(model=model.label, parameters=len(model.names), nuisance_parameters=nuisance,
                fold_rmse_rad_s=errors.tolist(),
                fold_parameters=list(fits),
                mean_rmse_rad_s=float(errors.mean()), se_rmse_rad_s=float(errors.std(ddof=1) / np.sqrt(FOLDS)))


def _cv_scores(runs, models, pool):
    tasks = product(models, range(FOLDS))
    folds = ([_cv_fold(runs, task) for task in tasks] if pool is None
             else list(pool.map(_worker_cv_fold, tasks)))
    return [_cv_summary(runs, model, folds[i * FOLDS:(i + 1) * FOLDS])
            for i, model in enumerate(models)]


def cv_score(runs, model, pool=None):
    return _cv_scores(runs, [model], pool)[0]


def _bootstrap_masks(runs, count):
    # Draw in replicate and run order before dispatch, preserving the original
    # RNG stream regardless of how workers are scheduled.
    rng = np.random.default_rng(20261203)
    for _ in range(count):
        masks = []
        for run in runs:
            groups = int(run.blocks.max() + 1)
            multiplicities = rng.multinomial(groups, np.full(groups, 1 / groups))
            masks.append(np.sqrt(multiplicities[run.blocks]))
        yield masks


def _worker_bootstrap_fit(model, masks, values):
    return fit_model(_worker_runs, model, masks, values)


def bootstrap_intervals(runs, model, values, count=BOOTSTRAPS, pool=None):
    masks = _bootstrap_masks(runs, count)
    refits = ([fit_model(runs, model, mask, values) for mask in masks] if pool is None
              else list(pool.map(_worker_bootstrap_fit, repeat(model), masks, repeat(values))))
    draws = np.asarray(refits)
    interval = np.quantile(draws, (.025, .975), axis=0).T
    correlation = None
    if model.delay and isinstance(model, Structure) and model.order:
        i = model.names.index('delay_s')
        name = 'tau_s' if model.order == 1 else 'wn_rad_s'
        correlation = float(np.corrcoef(draws[:, i], draws[:, model.names.index(name)])[0, 1])
    names = model.names
    if isinstance(model, ContactStructure):
        names += tuple(f'initial:{run.name}' for run in runs)
        if model.delay and 'wn_rad_s' in names:
            correlation = float(np.corrcoef(draws[:, names.index('delay_s')], draws[:, names.index('wn_rad_s')])[0, 1])
    return dict(zip(names, interval.tolist())), correlation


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


def select_model(runs, axis, pool=None):
    candidates = [Structure(order, delay, axis == 'yaw')
                  for order in (0, 1, 2) for delay in (False, True)]
    if axis == 'yaw':
        candidates.insert(0, Structure(0))
        candidates.append(Structure(1, play=True, snap=True))
    masks = [np.ones(len(run.time), dtype=bool) for run in runs]
    results = _cv_scores(runs, candidates, pool)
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
        intervals, tradeoff = bootstrap_intervals(runs, model, values, pool=pool)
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
        trial_intervals, correlation = bootstrap_intervals(runs, joint, trial, pool=pool)
        rejected.append(dict(model=joint.label, values=trial_params, interval_95=trial_intervals,
                             unsupported=identifiability(trial_intervals, MAX_FIT_HZ),
                             delay_dynamic_correlation=correlation))
    return params, dict(candidates=results, one_se_threshold_rad_s=cutoff, selected=result,
                        other_full_train_fits=rejected)


def training_band(runs):
    """Contiguous encoder-to-stage coherence support across the training recordings."""
    spectra = []
    for run in runs:
        sweep = run.imu
        motor = np.interp(sweep.t_output, run.motor.t_output, run.motor.y)
        response = nyquist.welch_response([replace(sweep, t_input=sweep.t_output, u=motor)], N_PER_SEGMENT)
        spectra.append(response)
    centres = spectra[0].frequency_hz
    supported = np.logical_or.reduce([np.interp(centres, r.frequency_hz, r.coherence,
                                               left=r.coherence[0], right=np.nan) >= COHERENCE
                                      for r in spectra]) & (centres <= MAX_FIT_HZ)
    indices = np.flatnonzero(supported)
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    main = max(groups, key=len)
    if len(main) < 2:
        raise ValueError('no contiguous training band')
    return float(centres[main[0]]), float(centres[main[-1]])


def contact_identifiability(intervals, band):
    weak = {}
    for name, (lo, hi) in intervals.items():
        if name.startswith('initial:'):
            if lo <= -.95 or hi >= .95:
                weak[name] = 'initial clearance reaches a flank or is unconstrained'
            continue
        _, lower, upper = CONTACT_PARAMETERS[name]
        tolerance = .015 * (upper - lower)
        if name == 'wn_rad_s' and hi > 2 * np.pi * band[1]:
            weak[name] = f'95% interval extends above the {band[1]:.2f} Hz coherent training band'
        elif name == 'log_stiffness_ratio' and lo <= 0 <= hi:
            weak[name] = '95% interval includes equal stiffness'
        elif name == 'a_load_rad_s2' and lo <= 0 <= hi:
            weak[name] = '95% interval includes zero load'
        elif name == 'delay_s' and lo < inertia.INTERNAL_DT:
            weak[name] = '95% interval reaches the 1 ms integration step'
        elif lo <= lower + tolerance or hi >= upper - tolerance:
            weak[name] = '95% interval approaches a search bound'
    return weak


def select_contact_model(runs, axis, pool=None):
    band = training_band(runs)
    masks = [np.ones(len(run.time), dtype=bool) for run in runs]
    baseline = BASELINE[axis]
    old = parameters(baseline, fit_model(runs, baseline, masks))
    candidates = [ContactStructure(viscous, coulomb, delay)
                  for viscous, coulomb in ((False, False), (True, False), (False, True), (True, True))
                  for delay in (False, True)]
    old_cv, *contact_scores = _cv_scores(runs, [baseline, *candidates], pool)
    scores, details = dict(zip(candidates, contact_scores)), {}

    def report_score(model):
        print(f'{axis}: {model.label}, CV {scores[model]["mean_rmse_rad_s"]:.4f}', flush=True)

    for candidate in candidates:
        report_score(candidate)
    best = min(scores.values(), key=lambda row: row['mean_rmse_rad_s'])
    cutoff = best['mean_rmse_rad_s'] + best['se_rmse_rad_s']

    def rank(model):
        row = scores[model]
        error = row['mean_rmse_rad_s']
        return (error > cutoff, len(model.names) if error <= cutoff else error, error)

    # Re-rank after each restricted refit. Delay and friction may drop out
    # independently. Fix a weak natural frequency using the training spectra.
    while len(details) < len(scores):
        model = min((trial for trial in scores if trial not in details), key=rank)
        values = fit_model(runs, model, masks)
        params = parameters(model, values, runs)
        intervals, tradeoff = bootstrap_intervals(runs, model, values, pool=pool)
        weak = contact_identifiability(intervals, band)
        detail = dict(model=model.label, values=params, interval_95=intervals, unsupported=weak,
                      fixed=dict(model.fixed), delay_dynamic_correlation=tradeoff)
        details[model] = detail
        physical_weak = {key for key in weak if not key.startswith('initial:')}
        if not physical_weak:
            break
        fix = dict(model.fixed)
        if 'wn_rad_s' in weak:
            high_hz = intervals['wn_rad_s'][1] / (2 * np.pi)
            if high_hz > band[1]:
                reference_hz = band[1]
            elif axis == 'pitch':
                # Near the centre of the shoulder in the training chirp.
                reference_hz = float(np.clip(2., *band))
            else:
                reference_hz = float(np.clip(high_hz, *band))
            fix['wn_rad_s'] = 2 * np.pi * reference_hz
        if 'zeta' in weak:
            # With identifiable stage drag, let it supply the damping;
            # otherwise use 1/sqrt(2), the flat second-order denominator reference.
            fix['zeta'] = 0. if model.viscous and 'viscous_per_s' not in weak else .7071
        restricted = ContactStructure(model.viscous and 'viscous_per_s' not in weak,
                                      model.coulomb and 'coulomb_rad_s2' not in weak,
                                      model.delay and 'delay_s' not in weak, tuple(sorted(fix.items())))
        if restricted not in scores:
            scores[restricted] = cv_score(runs, restricted, pool)
            report_score(restricted)
    else:
        model = min(details, key=rank)
    selected = details[model]
    overall = min([old_cv, *scores.values()], key=lambda row: row['mean_rmse_rad_s'])
    overall_cutoff = overall['mean_rmse_rad_s'] + overall['se_rmse_rad_s']
    preferred = (old_cv['model'] if old_cv['mean_rmse_rad_s'] <= overall_cutoff
                 or scores[model]['mean_rmse_rad_s'] > overall_cutoff else selected['model'])
    return old, selected['values'], dict(
        baseline=dict(model=baseline.label, values=old), candidates=[old_cv, *scores.values()],
        training_band_hz=band, one_se_threshold_rad_s=cutoff, overall_one_se_threshold_rad_s=overall_cutoff,
        overall_preferred=preferred, selected=selected,
        other_full_train_fits=[detail for trial, detail in details.items() if trial != model])


def _pitch_values(model, values):
    params = parameters(model, values)
    if isinstance(model, ContactStructure):
        params['gap_offset_rad'] = float(values[-1])
    return params


def _pitch_fit(runs, model, masks, reference, seed=None):
    contact = isinstance(model, ContactStructure)
    bounds = [(CONTACT_PARAMETERS if contact else PARAMETERS)[key] for key in model.names]
    if contact:
        center = np.median([np.median((run.fused_angle - .85 * (run.angle + run.encoder_origin))[mask != 0])
                            for run, mask in zip(runs, masks) if np.any(mask)])
        bounds += [(center, center - .5, center + .5)]
    guess, low, high = np.array(bounds).T
    span = high - low
    prepared = [segment_sampler(run) for run in runs]
    weights = weights_for(runs, masks)

    def residual(normalized):
        params = _pitch_values(model, low + normalized * span)
        parts = []
        for run, (sample, target_angle), weight in zip(runs, prepared, weights):
            angle, rate = sample(params, True)
            if reference == 'fused':
                parts.extend(((angle - target_angle) * (weight / ANGLE_SCALE_S), (rate - run.fused_rate) * weight))
            else:
                parts.append((rate - run.rate) * weight)
        return np.concatenate(parts)

    def jacobian(x):
        directions = np.eye(len(x)) * .0015
        left, right = np.maximum(x - directions, 0.), np.minimum(x + directions, 1.)
        return np.column_stack([(residual(b) - residual(a)) / (b[i] - a[i])
                                for i, (a, b) in enumerate(zip(left, right))])

    seeds = [guess] if seed is None else [seed]
    if contact and seed is None:
        alternate = {'width_rad': .09, 'wn_rad_s': 30., 'zeta': .6, 'a_load_rad_s2': -1.5}
        guess[0] = .055
        seeds.append(np.array([alternate.get(name, value) for name, value in zip(model.names, guess)] + [guess[-1]]))
    fits = [optimize.least_squares(residual, np.clip((x - low) / span, 0., 1.), jac=jacobian,
                                  bounds=(0., 1.), max_nfev=45, ftol=5e-5, xtol=5e-5) for x in seeds]
    return low + min(fits, key=lambda fit: fit.cost).x * span


def _pitch_cv_fold(runs, task):
    model, reference, fold = task
    valid = [run.blocks % FOLDS == fold for run in runs]
    values = _pitch_fit(runs, model, [~mask for mask in valid], reference)
    params = _pitch_values(model, values)
    errors = []
    for run, mask in zip(runs, valid):
        if np.any(mask):
            sampler, target = segment_sampler(run)
            angle, rate = sampler(params, True)
            errors.append([np.mean((angle[mask] - target[mask])**2),
                           np.mean((rate[mask] - run.fused_rate[mask])**2)])
    angle_mse, rate_mse = np.mean(errors, axis=0)
    return (float(np.sqrt((angle_mse / ANGLE_SCALE_S**2 + rate_mse) / 2)),
            float(np.sqrt(angle_mse)), float(np.sqrt(rate_mse)), params)


def _worker_pitch_cv_fold(task):
    return _pitch_cv_fold(_worker_runs, task)


def _worker_pitch_bootstrap(model, masks, reference, values):
    return _pitch_fit(_worker_runs, model, masks, reference, values)


def select_pitch_model(runs, pool=None):
    """Select candidate and fit reference on the same fused validation target."""
    band = training_band(runs)
    masks = [np.ones(len(run.time), dtype=bool) for run in runs]
    baseline = BASELINE['pitch']
    legacy_runs = runs[:2]
    old = parameters(baseline, fit_model(legacy_runs, baseline, masks[:2]))
    contact = [
        ContactStructure(coulomb=True, load=load, viscous=viscous, fixed=fixed)
        for load, viscous in ((False, False), (True, False), (True, True))
        for fixed in ((), (('wn_rad_s', 2 * np.pi * PITCH_REFERENCE_HZ),))
    ]
    candidates = [baseline, *contact]
    scores, details = {}, {}

    def assess(models):
        references = ('fused', 'gyro_rate')
        tasks = list(product(models, references, range(FOLDS)))
        folds = ([_pitch_cv_fold(runs, task) for task in tasks] if pool is None else
                 list(pool.map(_worker_pitch_cv_fold, tasks)))
        for i, model in enumerate(models):
            trials = {}
            for j, reference in enumerate(references):
                first = (len(references) * i + j) * FOLDS
                errors, angles, rates, fits = zip(*folds[first:first + FOLDS])
                trials[reference] = dict(mean_rmse_rad_s=float(np.mean(errors)),
                                         se_rmse_rad_s=float(np.std(errors, ddof=1) / np.sqrt(FOLDS)),
                                         fold_rmse_rad_s=list(errors), fold_parameters=list(fits),
                                         mean_angle_rmse_rad=float(np.mean(angles)),
                                         mean_rate_rmse_rad_s=float(np.mean(rates)))
            reference = min(trials, key=lambda key: trials[key]['mean_rmse_rad_s'])
            contact_fit = isinstance(model, ContactStructure)
            scores[model] = dict(model=model.label, parameters=len(model.names),
                                 nuisance_parameters=int(contact_fit), fit_reference=reference,
                                 fits_by_reference=trials, **trials[reference])
            values = _pitch_fit(runs, model, masks, reference)
            bootstrap = _bootstrap_masks(runs, BOOTSTRAPS)
            draws = ([_pitch_fit(runs, model, mask, reference, values) for mask in bootstrap] if pool is None
                     else list(pool.map(_worker_pitch_bootstrap, repeat(model), bootstrap,
                                        repeat(reference), repeat(values))))
            intervals = dict(zip((*model.names, *(['gap_offset_rad'] if contact_fit else [])),
                                 np.quantile(draws, (.025, .975), axis=0).T.tolist()))
            structural = {key: intervals[key] for key in model.names}
            weak = (contact_identifiability(structural, band) if contact_fit else
                    identifiability(structural, MAX_FIT_HZ))
            details[model] = dict(model=model.label, values=_pitch_values(model, values),
                                  interval_95=intervals, unsupported=weak, fit_reference=reference,
                                  fixed=dict(model.fixed) if contact_fit else {},
                                  delay_dynamic_correlation=None)
            print(f'pitch: {model.label}, CV {error(model):.4f}, {reference}, weak {list(weak)}', flush=True)

    def error(model):
        return scores[model]['mean_rmse_rad_s']

    assess(candidates)
    restricted = []
    for model in contact:
        weak = details[model]['unsupported']
        if 'zeta' in weak:
            zeta = 0. if model.viscous and 'viscous_per_s' not in weak else .7071
            restricted.append(replace(model, fixed=(*model.fixed, ('zeta', zeta))))
    assess(restricted)

    eligible = [model for model, fit in details.items() if not fit['unsupported']]
    if not eligible:
        raise ValueError('pitch: no identifiable stage candidate on training recordings')
    best = min(eligible, key=error)
    cutoff = error(best) + scores[best]['se_rmse_rad_s']
    selected = min((model for model in eligible if error(model) <= cutoff),
                   key=lambda model: (len(model.names), error(model)))
    selected_detail = details[selected]
    return old, selected_detail['values'], dict(
        baseline=dict(model=baseline.label, values=old, train=[run.name for run in legacy_runs]),
        candidates=list(scores.values()), training_band_hz=band,
        one_se_threshold_rad_s=cutoff, overall_one_se_threshold_rad_s=cutoff,
        overall_preferred=selected.label, selected=selected_detail,
        validation_angle_scale_s=ANGLE_SCALE_S,
        other_full_train_fits=[detail for trial, detail in details.items() if trial != selected])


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


def late_rest(time, end):
    return (time >= end - .1) & (time <= end)


def pitch_time_validation(raw, run, params, fixed, sim=None, informed=False):
    if sim is None:
        sim = motor_replay(raw / (run.name + '.csv'), fixed)
    motor_time, motor_angle = sim['t'], sim['theta_pred']
    encoder, measured = segment_sampler(run)
    commanded, _ = segment_sampler(run, motor_time, motor_angle)
    stage_angle, stage_rate = encoder(params, informed)
    chain_angle, chain_rate = commanded(params, informed)
    tilt = run.tilt.copy()
    tilt[~run.pitch_rest] = np.nan
    angles = np.array([run.angle, np.interp(run.time, motor_time, motor_angle), measured, stage_angle, chain_angle])
    tilt_points = np.full(len(tilt), np.nan)
    active = np.zeros(len(run.time), dtype=bool)
    segments = []
    for start, end, _ in run.steps:
        lo, hi = run.time.searchsorted(start), run.time.searchsorted(end, side='right')
        if hi - lo < 2:
            continue
        sl = slice(lo, hi)
        active[sl] = True
        angles[:2, sl] -= angles[:2, lo, None]
        tilt_points[sl] = tilt[sl] - run.fused_angle[lo]
        segments.append(dict(start_s=float(run.time[lo]), end_s=float(run.time[hi - 1]),
                             stage_angle=score(measured[sl], stage_angle[sl]),
                             chained_angle=score(measured[sl], chain_angle[sl])))
    angles[:, ~active] = np.nan
    metrics = dict(stage_rate=score(run.fused_rate[active], stage_rate[active]),
                   stage_angle=score(measured[active], stage_angle[active]),
                   chained_rate=score(run.fused_rate[active], chain_rate[active]),
                   chained_angle=score(measured[active], chain_angle[active]), segments=segments)
    # Continuous centre-start replay is retained for the full-recording ramp diagnostics.
    _, continuous = time_validation(raw, run, params, fixed, sim)
    return metrics, dict(continuous, angles=angles, stage_rate=np.where(active, run.fused_rate, np.nan),
                         predicted_rate=np.where(active, stage_rate, np.nan),
                         chained_rate=np.where(active, chain_rate, np.nan), tilt_points=tilt_points)


def time_validation(raw, run, params, fixed, sim=None):
    path = raw / (run.name + '.csv')
    # Replay the motor once across the whole recording to preserve play history.
    if sim is None:
        sim = motor_replay(path, fixed)
    motor = sim['t'], sim['theta_pred']

    def replay(source=None):
        if run.tilt is not None and params.get('contact'):
            grid, drive, initial = contact_inputs(run, params, source, None)
            angle, rate = inertia.simulate(params, grid, drive, initial)
            at_imu = np.interp(run.time, grid, angle)
            return np.interp(run.time, grid, rate), at_imu - at_imu[0]
        rate = predict_rate(run, params, source)
        return rate, angle_from_rate(run.time, rate)

    predicted, stage_model = replay()
    chained, chain_angle = replay(motor)
    stage_angle = angle_from_rate(run.time, run.rate)
    traces = [run.angle, np.interp(run.time, *motor), stage_angle, stage_model, chain_angle]
    angles = np.full((len(traces), len(run.time)), np.nan)
    segments = []
    for index, (start, end, _) in enumerate(run.steps):
        lo, hi = run.time.searchsorted(start), run.time.searchsorted(end, side='right')
        if hi - lo < 2:
            continue
        previous_rest = late_rest(run.time, run.steps[index - 1][1]) if run.tilt is not None and index else None
        sl = slice(lo, hi)
        for trace, angle in zip(traces, angles):
            anchor = trace[lo] if previous_rest is None else np.median(trace[previous_rest])
            angle[sl] = trace[sl] - anchor
        segments.append(dict(start_s=float(run.time[lo]), end_s=float(run.time[hi - 1]),
                             stage_angle=score(angles[2, sl], angles[3, sl]),
                             chained_angle=score(angles[2, sl], angles[4, sl])))
    metrics = dict(stage_rate=score(run.rate, predicted), stage_angle=score(angles[2], angles[3]),
                   chained_rate=score(run.rate, chained), chained_angle=score(angles[2], angles[4]),
                   segments=segments)
    if run.tilt is not None:
        metrics.update(single_origin_stage_angle=score(stage_angle, stage_model),
                       single_origin_chained_angle=score(stage_angle, chain_angle))
    phases = [(study.number(row['elapsed_s']) - study.number(row['phase_elapsed_s']),
               study.number(row['elapsed_s'])) for row in study.csv_rows(path) if row['phase'] == 'settle']
    # Coalesce settle rows by their phase origin (serialized clocks differ at machine epsilon).
    settle = {}
    for start, end in phases:
        settle[round(start, 6)] = end
    return metrics, dict(time=run.time, angles=angles, full_angles=traces, stage_rate=run.rate, predicted_rate=predicted,
                         chained_rate=chained, motor_rate=np.gradient(run.angle, run.time),
                         motor_angle_full=traces[1],
                         motor_model_rate=np.interp(run.time, sim['t'], sim['omega_pred']),
                         settle=list(settle.items()))


def pitch_ramp_validation(run, traces, settle):
    """Compare independently observed rest increments and relative stage offsets."""
    time = run.time
    names = ('encoder', 'f5_motor', 'gyro', 'model_encoder', 'model_f5')
    fused = getattr(run, 'fused_angle', None)
    if fused is not None:
        traces = (*traces, fused)
        names += ('fused',)
    # Each point is the final 100 ms of an observed settle, using a single
    # angular zero across the recording. The first stroke has no pre-rest.
    points = []
    for _, end, command in run.steps:
        window = late_rest(time, end)
        if window.sum() < 2:
            raise ValueError(f'{run.name}: incomplete late-rest window')
        values = dict(zip(names, map(float, np.median(np.asarray(traces)[:, window], axis=1))))
        values.update(time_s=float(np.median(time[window])), tilt=float(np.median(run.tilt[window])),
                      command_rad_s=float(command))
        points.append(values)
    anchor = points[0]
    gravity = np.array([p['tilt'] for p in points])
    rest_scores, single_origin_scores = {}, {}
    increments = {key: np.diff([p[key] for p in points]).tolist() for key in ('tilt', *names)}
    for key in names[2:]:
        relative = np.array([p[key] - anchor[key] for p in points])
        rest_scores[key] = score(np.asarray(increments['tilt']), np.asarray(increments[key]))
        single_origin_scores[key] = score(gravity[1:] - gravity[0], relative[1:])
    offsets = {}
    for stage, motor in (('tilt', 'encoder'), ('gyro', 'encoder'),
                         ('model_encoder', 'encoder'), ('model_f5', 'f5_motor')):
        offsets[stage] = [p[stage] - anchor[stage] - (p[motor] - anchor[motor]) for p in points]

    strokes = []
    for index, point in enumerate(points):
        initial = points[index - 1] if index else dict(zip(names, (float(trace[0]) for trace in traces)))
        command = point['command_rad_s']
        sign = math.copysign(1., command)
        delta = {key: point[key] - initial[key] for key in names}
        tilt_delta = point['tilt'] - initial['tilt'] if index else None
        strokes.append(dict(
            stroke=index + 1, command_rad_s=command,
            reversal=(sign * initial['command_rad_s'] < 0) if index else None,
            encoder_delta_rad=delta['encoder'], f5_motor_delta_rad=delta['f5_motor'],
            gyro_loss_rad=sign * (delta['encoder'] - delta['gyro']),
            tilt_loss_rad=sign * (delta['encoder'] - tilt_delta) if index else None,
            encoder_model_loss_rad=sign * (delta['encoder'] - delta['model_encoder']),
            command_model_loss_rad=sign * (delta['f5_motor'] - delta['model_f5']),
        ))
    if fused is not None:
        offsets['fused'] = [p['fused'] - anchor['fused'] - (p['encoder'] - anchor['encoder']) for p in points]
        for row, point, previous in zip(strokes, points, [dict(fused=fused[0]), *points]):
            row['fused_loss_rad'] = np.sign(row['command_rad_s']) * (
                row['encoder_delta_rad'] - (point['fused'] - previous['fused']))
    motor = np.array([p['encoder'] for p in points])
    result = dict(strokes=strokes, rests=points, rest_angle_scores=rest_scores,
                  single_origin_rest_scores=single_origin_scores, rest_increments_rad=increments,
                  rest_offsets_rad=offsets, tilt_motor_correlation=float(np.corrcoef(gravity, motor)[0, 1]),
                  tilt_motor_offset_span_rad=float(np.ptp(gravity - motor)))
    full = np.asarray(traces) - np.array([anchor[key] for key in names])[:, None]
    overlay = dict(time=time, settle=settle, angles=full, rest_offsets=offsets,
                   rest_time=[point['time_s'] for point in points])
    return result, overlay


def displacement_ratios(run, old_trace, new_trace):
    """Signed step/settle displacement using 100 ms pre/post angle medians."""
    t = run.time
    imu_angle = run.fused_angle if run.fused_angle is not None else angle_from_rate(t, run.axis_gyro)
    traces = [run.angle, new_trace['motor_angle_full'], imu_angle]
    if run.fused_angle is None:
        traces.extend(angle_from_rate(t, overlay[key]) for overlay in (old_trace, new_trace)
                      for key in ('predicted_rate', 'chained_rate'))
    else:
        traces.extend(overlay['full_angles'][index] for overlay in (old_trace, new_trace) for index in (3, 4))
    keys = ('measured', 'old_encoder', 'old_command', 'new_encoder', 'new_command')
    strokes = []
    for start, end, command in run.steps:
        before = (t >= start - .1) & (t < start)
        after = (t >= end - .1) & (t <= end)
        if not np.any(before):
            before[0] = True
        if not np.any(after):
            continue
        d_motor, d_command, *delta = [float(np.median(x[after]) - np.median(x[before])) for x in traces]
        motor_deltas = (d_motor, d_motor, d_command, d_motor, d_command)
        strokes.append(dict(command_rate_rad_s=float(command), encoder_delta_rad=d_motor, command_delta_rad=d_command,
                            **{key: d / motor if abs(motor) > .002 else None
                               for key, d, motor in zip(keys, delta, motor_deltas)}))
    bins = ((0., .3), (.3, .6), (.6, 1.))
    groups = []
    for lo, hi in bins:
        for direction in (-1, 1):
            group = [row for row in strokes if np.sign(row['command_rate_rad_s']) == direction
                     and lo < abs(row['command_rate_rad_s']) <= hi]
            values = {key: [row[key] for row in group if row[key] is not None] for key in keys}
            groups.append(dict(rate_band=[lo, hi], direction=direction,
                               n=len(group), **{key: float(np.mean(vals)) if vals else None
                                               for key, vals in values.items()}))
    return dict(strokes=strokes, groups=groups)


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
    stage = run.imu
    if run.fused_angle is not None:
        stage = replace(stage, y=np.interp(stage.t_output, run.time, run.fused_angle))
    points = study.describing_points([(run.motor, stage, run.noise)], DISCARD_CYCLES,
                                     stage_angle=run.fused_angle is not None)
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


def stage_fundamental(params, frequency, amplitude):
    if params.get('contact'):
        return inertia.harmonic(params, frequency, amplitude)
    return stage_response(params, frequency, amplitude)


def contact_sine_validation(raw, run, params, old, fixed):
    rows = sine_validation(run, old, fixed)
    sim = motor_replay(raw / (run.name + '.csv'), fixed)
    chain_rate = predict_rate(run, params, (sim['t'], sim['theta_pred']))
    encoder_rate = predict_rate(run, params)
    sim_motor = replace(run.motor, y=np.interp(run.motor.t_output, sim['t'], sim['theta_pred']))
    # Preserve the original dwell clocks and estimate every phasor using
    # the same cycles and timestamps as in the measured FRF.
    def replay_points(rate, motor):
        gyro = replace(run.imu, y=np.interp(run.imu.t_output, run.time, rate))
        return study.describing_points([(motor, gyro, run.noise)], DISCARD_CYCLES)

    encoder, chain = replay_points(encoder_rate, run.motor), replay_points(chain_rate, sim_motor)
    for row in rows:
        f, amplitude = row['frequency_hz'], row['motor_amplitude_rad']
        predicted = stage_fundamental(params, f, amplitude)
        point = chain.get(f)
        e2e = point.gain * point.motor_gain if point is not None else complex(np.nan, np.nan)
        measured_stage = row['measured_stage']
        measured = row['measured']
        stage_value = complex(measured_stage['real'], measured_stage['imag'])
        chained_value = complex(measured['real'], measured['imag'])
        if run.motor.axis == 'pitch' and row['resolved'] and abs(stage_value) > 0:
            branch = study.candidate_response(fixed, np.array([f]))[0]
            row['moving_motor_error'] = complex_error(chained_value / stage_value, branch)
        row.update(old_stage_error=row.get('stage_error'), old_chained_error=row.get('chained_error'),
                   predicted_stage=complex_dict(predicted), predicted=complex_dict(e2e),
                   encoder_replay_stage=complex_dict(encoder[f].gain) if f in encoder else None,
                   numeric_minus_inverse=complex_dict(-1 / predicted) if abs(predicted) > 1e-9 else None,
                   stage_error=complex_error(complex(measured_stage['real'], measured_stage['imag']), predicted)
                   if row['resolved'] else None,
                   chained_error=complex_error(complex(measured['real'], measured['imag']), e2e)
                   if row['resolved'] else None)
    return rows


def describing_loci(params, sine_rows):
    amplitudes = np.geomspace(.04, .4, 72)
    loci = []
    for row in sine_rows:
        if not row['resolved']:
            continue
        frequency = row['frequency_hz']
        fundamental = [inertia.harmonic(params, frequency, amplitude) for amplitude in amplitudes]
        loci.append(dict(frequency_hz=frequency, amplitude_rad=amplitudes.tolist(),
                         minus_inverse=[complex_dict(-1 / h) if abs(h) > 1e-9 else None
                                        for h in fundamental]))
    return loci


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


def amplitude_evidence(amplitude, sine_runs):
    if amplitude is None:
        return []
    intervals = []
    for rows in sine_runs:
        supported = [row['resolved'] and abs(row['motor_amplitude_rad'] / amplitude - 1) <= .1 for row in rows]
        for left, right, a, b in zip(rows, rows[1:], supported, supported[1:]):
            if a and b:
                intervals.append((left['frequency_hz'], right['frequency_hz']))
    merged = []
    for left, right in sorted(intervals):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))
    return merged


def nonlinear_margins(axis, params, old, fixed, empirical, holdout):
    sines = {name: run['sine'] for name, run in holdout.items() if 'sine' in run}
    if axis == 'pitch':
        cases = [(None, name) for name in sines] + [(.06, None), (None, None)]
    else:
        cases = [(amplitude, None) for amplitude in (.05, .12, .25, None)]
    f = CONTACT_GRID
    if axis == 'pitch':
        f = np.unique(np.r_[f, [point['frequency_hz'] for points in sines.values() for point in points]])
    motor = study.candidate_response(fixed, f)
    rows, spectra = [], []
    for amplitude, sine_run in cases:
        settings = params
        if sine_run is not None:
            knots = sorted(sines[sine_run], key=lambda point: point['frequency_hz'])
            knots = [point for point in knots if point['motor_amplitude_rad'] > 0]
            frequency = [point['frequency_hz'] for point in knots]
            measured_amplitude = [point['motor_amplitude_rad'] for point in knots]
            drive = (np.interp(np.log(f), np.log(frequency), measured_amplitude, left=np.nan, right=np.nan)
                     if knots else np.full(len(f), np.nan))
            bands = [(a['frequency_hz'], b['frequency_hz']) for a, b in zip(knots, knots[1:])
                     if a['resolved'] and b['resolved']]
        else:
            knots = []
            drive = np.full(len(f), .25 if amplitude is None else amplitude)
            bands = amplitude_evidence(amplitude, sines.values())
            if amplitude is None:
                settings = dict(params, width_rad=0., coulomb_rad_s2=0., a_load_rad_s2=0.)
        stage = np.array([stage_fundamental(settings, freq, a) if np.isfinite(a) else complex(np.nan, np.nan)
                          for freq, a in zip(f, drive)])
        stage[abs(stage) < 1e-9] = 0.
        plant = motor * stage
        baseline_amplitude = np.inf if amplitude is None else amplitude
        baseline = motor * stage_response(old, f, baseline_amplitude)
        mask = np.array([any(lo <= freq <= hi for lo, hi in bands) for freq in f])
        spectra.append(dict(amplitude_rad=amplitude, sine_run=sine_run, evidence_bands_hz=bands,
                            amplitude_knots=[(p['frequency_hz'], p['motor_amplitude_rad']) for p in knots],
                            stage=[complex_dict(x) for x in stage], chained=[complex_dict(x) for x in plant]))

        def supported(crossover):
            return crossover is not None and any(lo <= crossover <= hi for lo, hi in bands)

        key = (axis, sine_run) if sine_run else (axis,) if axis == 'yaw' and amplitude == .12 else None
        coherence = mask if sine_run else np.ones(len(f))
        for delay in DELAYS:
            for kp in GAINS[axis]:
                result, previous = [nyquist.stability_margins(f, study.loop_response(fr, f, kp, delay),
                                                            coherence, 1) for fr in (plant, baseline)]
                reference = empirical.get((*key, kp)) if key and delay == 70 else None
                rows.append(dict(amplitude_rad=amplitude, sine_run=sine_run, kp=kp, delay_ms=delay,
                                 pm_in_band=supported(result['gain_crossover_hz']),
                                 gm_in_band=supported(result['phase_crossover_hz']),
                                 evidence_bands_hz=bands, empirical_70ms=reference, baseline=previous, **result))
    return rows, dict(frequency_hz=f.tolist(), cases=spectra)


def empirical_margins(raw, path=None):
    path = path if path is not None else raw.parent / 'analysis' / 'summary.json'
    if not path.is_file():
        return {}, None
    summary = study.read_json(path)
    refs = {}
    labels = {('pitch', 'pitch-sine-0p05'): 'sine 0.05 rad',
              ('pitch', 'pitch-sine-0p12'): 'sine 0.12 rad',
              ('yaw',): 'sine 0.25 rad'}
    for key, label in labels.items():
        axis = key[0]
        measured = next(item for item in summary['axes'][axis]['measured_responses']
                        if item['label'] == label and item['source'] == 'stage')
        for row in measured['margins']:
            if row['extra_delay_ms'] == 70 and row['kp'] in GAINS[axis]:
                refs[(*key, row['kp'])] = row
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


def run_study(raw, output, empirical_path=None, jobs=DEFAULT_JOBS, pitch_ramps=None):
    from tools import render_stage_plant_study as render

    if jobs < 1:
        raise ValueError('jobs must be at least 1')
    started = perf_counter()
    inertia._native_integrator()
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(format='idcs.camera_stage_plant_study', version=5, raw_directory=str(raw), pitch_ramp_directory=str(pitch_ramps or raw),
                   train=TRAIN, held_out=HOLDOUT, unresolved=UNRESOLVED,
                   settings=dict(bootstrap_replicates=BOOTSTRAPS, folds=FOLDS, baseline_dt_s=DT,
                                 grid_dt_s=inertia.INTERNAL_DT,
                                 coherence_min=COHERENCE, nperseg=N_PER_SEGMENT, discard_cycles=DISCARD_CYCLES),
                   axes={})
    fits, overlays = {}, {}
    calibration = None
    for axis in TRAIN:
        print(f'{axis}: fitting on training recordings', flush=True)
        mapping = training_imu_mapping(raw, axis, pitch_ramps)
        runs = [load_run(raw, name, mapping, pitch_ramps) for name in TRAIN[axis]]
        if axis == 'pitch':
            calibration, sensor_details = fusion.calibrate(runs, mapping['sign'])
            runs = [fuse_pitch(run, calibration, mapping['sign']) for run in runs]
            print(f'pitch: frozen sensor calibration {calibration}', flush=True)
        with _fit_pool(runs, jobs) as pool:
            if axis == 'pitch':
                old, params, model = select_pitch_model(runs, pool)
            else:
                old, params, model = select_contact_model(runs, axis, pool)
        fixed, report, fit_path = fit_frozen_motor(raw, axis, output)
        fits[axis] = mapping, runs, old, params, fixed, report, fit_path
        result = dict(imu_mapping=mapping, selection=model, motor_model=fixed,
                      training_errors={}, recordings={}, holdout={})
        summary['axes'][axis] = result
        if axis == 'yaw':
            result['training_errors'] = {run.name: score(run.rate, predict_rate(run, params)) for run in runs}
            result['ramp'] = stuck_metrics(runs[1], params)
        else:
            result['fusion'] = dict(calibration=asdict(calibration), **sensor_details)
            for run in runs:
                sample, measured_angle = segment_sampler(run)
                angle, rate = sample(params, True)
                result['training_errors'][run.name] = dict(angle=score(measured_angle, angle),
                                                           rate=score(run.fused_rate, rate))
    # No holdout recording is loaded until both model structures and parameters are frozen.
    empirical, summary['empirical_source'] = empirical_margins(raw, empirical_path)
    for axis, (mapping, training, old, params, fixed, motor_report, fit_path) in fits.items():
        print(f'{axis}: scoring frozen models on held-out recordings', flush=True)
        result = summary['axes'][axis]
        names = HOLDOUT[axis] + (UNRESOLVED if axis == 'yaw' else ())
        holdouts = [load_run(raw, name, mapping, pitch_ramps) for name in names]
        if axis == 'pitch':
            holdouts = [fuse_pitch(run, calibration, mapping['sign']) for run in holdouts]
            result['fusion']['accuracy'] = {run.name: fusion.accuracy(
                run, run.fused_angle, run.fused_rate, mapping['sign']) for run in training + holdouts}
        for run in training + holdouts:
            result['recordings'][run.name] = dict(imu_samples=len(run.time), rest_samples=run.rest_count,
                                                 residual_gyro_bias_xyz_rad_s=run.rest_bias.tolist())
        for run in holdouts:
            path = recording_path(raw, run.name, pitch_ramps)
            is_step = bool(run.steps)
            data = result['holdout'][run.name] = {}
            if run.name not in UNRESOLVED:
                data['motor_validation'] = build_validation_report(
                    motor_report, fit_report_path=fit_path, validation_csv=path, axes_to_score=(axis,),
                    continuous=not is_step)
            if is_step:
                sim = motor_replay(path, fixed)
                if axis == 'pitch':
                    data['baseline_time'], baseline_overlay = pitch_time_validation(path.parent, run, old, fixed, sim)
                    data['time'], overlay = pitch_time_validation(path.parent, run, params, fixed, sim)
                    data['state_informed_time'], informed = pitch_time_validation(
                        path.parent, run, params, fixed, sim, informed=True)
                    selection = result['selection']
                    candidates = [selection['selected'], *selection['other_full_train_fits']]
                    data['candidate_time'] = {
                        fit['model']: dict(centre=data['time'], informed=data['state_informed_time'])
                        if fit is selection['selected'] else
                        {key: pitch_time_validation(path.parent, run, fit['values'], fixed, sim,
                                                    informed=measured)[0]
                         for key, measured in (('centre', False), ('informed', True))}
                        for fit in candidates}
                    if run.name in PITCH_RAMPS:
                        data['ramp'], ramp_overlay = pitch_ramp_validation(run, overlay['full_angles'], overlay['settle'])
                        overlays['pitch_ramp'] = dict(ramp_overlay, stroke_angles=overlay['angles'],
                                                      tilt_points=overlay['tilt_points'], informed=informed['angles'])
                    else:
                        overlays[axis] = dict(overlay, baseline=baseline_overlay, informed=informed)
                else:
                    data['baseline_time'], baseline_overlay = time_validation(path.parent, run, old, fixed, sim)
                    data['time'], overlay = time_validation(path.parent, run, params, fixed, sim)
                    overlays[axis] = dict(overlay, baseline=baseline_overlay)
                    alternate = [time_validation(path.parent, run, dict(params, initial_fractions={run.name: fraction}),
                                                 fixed, sim)[0] for fraction in (-1., 1.)]
                    data['initial_flank_sensitivity'] = [{key: row[key] for key in (
                        'stage_rate', 'stage_angle', 'chained_rate', 'chained_angle')} for row in alternate]
                data['displacement_ratios'] = displacement_ratios(run, baseline_overlay, overlay)
                data['legacy_stroke_gain'] = study.stroke_metrics(run.legacy_ramp)['stage_over_motor']
            elif 'sine' in run.name:
                data['sine'] = contact_sine_validation(raw, run, params, old, fixed)
            else:
                data['chirp'] = chirp_validation(raw, run, params, fixed)
        if axis == 'pitch':
            result['training_ramps'] = {}
            for ramp in training[2:]:
                path = recording_path(raw, ramp.name, pitch_ramps)
                _, overlay = time_validation(path.parent, ramp, params, fixed)
                result['training_ramps'][ramp.name], _ = pitch_ramp_validation(
                    ramp, overlay['full_angles'], overlay['settle'])
            run = training[1]
            result['train_chirp'] = chirp_validation(raw, run, params, fixed)
            gains = [abs(complex(point['measured_stage']['real'], point['measured_stage']['imag']))
                     for item in result['holdout'].values() for point in item.get('sine', []) if point['resolved']]
            result['pitch_median_stage_motor_sine_gain'] = float(np.median(gains))
        else:
            result['legacy_training_stroke_gain'] = study.stroke_metrics(training[0].legacy_ramp)['stage_over_motor']
            result['describing_loci'] = describing_loci(params, result['holdout']['yaw-sine-0p25']['sine'])
        run = training[0]
        sim = motor_replay(raw / (run.name + '.csv'), fixed)
        _, old_training = time_validation(raw, run, old, fixed, sim)
        _, new_training = time_validation(raw, run, params, fixed, sim)
        result['train_displacement_ratios'] = displacement_ratios(run, old_training, new_training)
        result['margins'], result['frequency_response'] = nonlinear_margins(
            axis, params, old, fixed, empirical, result['holdout'])
    summary['data_sufficiency'] = render.data_sufficiency(summary)
    render.figures(output, summary, overlays)
    summary['wall_time_s'] = perf_counter() - started
    (output / 'summary.json').write_text(
        json.dumps(study.finite_json(summary), indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (output / 'REPORT.md').write_text(render.markdown(summary), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path, help='directory with the recorded CSV and JSON pairs')
    parser.add_argument('--output-dir', type=Path, default=Path('out/sysid-20261203-stage'))
    parser.add_argument('--pitch-ramp-dir', type=Path, help='directory with the four pitch ramps (defaults to raw)')
    parser.add_argument('--empirical-summary', type=Path, help='12-02 empirical summary.json')
    parser.add_argument('--jobs', type=int, default=DEFAULT_JOBS, help='fit workers (default: CPU count)')
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error('--jobs must be at least 1')
    logging.basicConfig(format='%(message)s')
    inertia.LOG.setLevel(logging.INFO)
    run_study(args.raw, args.output_dir, args.empirical_summary, args.jobs, args.pitch_ramp_dir)


if __name__ == '__main__':
    main()
