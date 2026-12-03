#!/usr/bin/env python3
"""Analyze recorded F5 response sweeps without accessing gimbal hardware.

Usage: python -m tools.run_sysid_study_analysis SWEEP_DIR --output-dir REPORT_DIR

Pair each CSV with its same-stem JSON manifest when available. Put train,
validation (or valid/val), and ramp in the run names or directories, or set
the manifest's role/split. Chirp and stepped-sine runs are identified from
the manifest or CSV profile. Keep the configured sine excursion in
args.sine_pos_amp or in the run name (e.g. pitch-sine-0p12). The configured
excursion labels the run; measured motor fundamental amplitude is used for
the describing-function estimates.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.gimbal.f5_follower import MODEL_NAME as F5_FOLLOWER
from common.gimbal.slip_monitor import ImuMount, imu_pitch_up_rad, imu_yaw_rate
from jetson.motion.imu_sampler import Mpu9255Fifo
from tools import analyze_sysid_nyquist as nyquist

AXES = ('pitch', 'yaw')
KP = (1.5, 2, 3, 4, 5, 7)
DELAYS_MS = (0, 35, 70)
SINE_EXCURSIONS = (0.05, 0.12, 0.25)
CAMERA_PITCH_OBSERVED_HZ = .55  # docs/operations_runbook.md, Camera ROI oscillates
COMMAND = 'cmd_rate_rad_s'
ENCODER = 'angle_rad'
OMEGA = 'omega_rad_s'
IMU_COLUMNS = ('acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z')


@dataclass(frozen=True)
class Recording:
    path: Path
    manifest: Path | None
    axis: str
    kind: str
    excursion: float | None
    chirp_band: tuple[float, float] | None
    metadata: dict


@dataclass
class Stage:
    rate: nyquist.Sweep
    tilt: np.ndarray


@dataclass
class Ramp:
    t: np.ndarray
    motor: np.ndarray
    stage: np.ndarray
    motor_rate: np.ndarray
    stage_rate: np.ndarray
    segments: list[np.ndarray]
    strokes: list[tuple[int, int, float]] | None = None


@dataclass
class DescribingPoint:
    motor_amplitude: float
    motor_gain: complex
    gain: complex
    motor_coherence: float
    coherence: float
    cycles: int
    stage_motion_resolved: bool = True


@dataclass
class Trace:
    label: str
    source: str
    response: nyquist.FrequencyResponse


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def csv_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        yield from csv.DictReader(stream)


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def discover(directory, notes):
    recordings = []
    for path in sorted(directory.rglob('*.csv')):
        name = path.relative_to(directory).with_suffix('').as_posix().lower()
        manifest = path.with_suffix('.json')
        sidecar = manifest if manifest.is_file() else None
        try:
            info = read_json(manifest) if sidecar else {}
            if not isinstance(info, dict):
                raise ValueError('sweep manifest must be an object')
            if info.get('ok') is False:
                notes.append(f'{name}: skipped because the sweep manifest reports an aborted run')
                continue
            args = info.get('args') or {}
            if not isinstance(args, dict):
                raise ValueError('manifest args must be an object')
            rows = list(csv_rows(path))
            axes, profiles = set(), set()
            for row in rows:
                axes.add((row.get('axis') or '').lower().strip())
                profiles.update((row.get('profile'), row.get('phase')))
                if row.get('excitation_freq_hz'):
                    profiles.add('stepped_sine')
            axis = args.get('axis') or info.get('axis')
            if not axis and len(axes) == 1:
                axis = next(iter(axes))
            if axis not in AXES or axes != {axis}:
                raise ValueError('expected rows for one pitch or yaw axis matching the manifest')
            metadata = ' '.join(str(source.get(key, '')).lower()
                                for source in (info, args) for key in ('role', 'split', 'profile'))
            tokens = set(re.findall(r'[a-z]+', f'{name} {metadata}'))
            excursion, band = None, None
            if args.get('stepped_sine') or 'stepped_sine' in profiles or 'sine' in tokens:
                kind = 'stepped_sine'
                excursion = number(args.get('sine_pos_amp', info.get('sine_pos_amp')))
                if not math.isfinite(excursion) or excursion <= 0:
                    # Accept decimal excursion labels and common 50/120/250mrad labels.
                    decimal = re.findall(r'(?<!\d)(?:\d+[.p]\d+|\.\d+)(?!\d)', name)
                    mrad = re.findall(r'(?<!\d)(\d+)\s*[_-]?mrad\b', name)
                    candidates = {float(value.replace('p', '.')) for value in decimal} | {
                        int(value) / 1000 for value in mrad}
                    match = candidates.intersection(SINE_EXCURSIONS)
                    excursion = match.pop() if len(match) == 1 else None
            elif args.get('chirp') or 'chirp' in profiles or 'chirp' in tokens:
                kind = 'chirp'
                if isinstance(args.get('chirp'), str):
                    f0, f1, _ = map(float, args['chirp'].split(','))
                    if 0 < f0 < f1 < math.inf:
                        band = (f0, f1)
            elif 'ramp' in tokens or 'slow_ramp' in profiles:
                kind = 'slow_ramp'
            elif tokens.intersection({'validation', 'valid', 'val'}):
                kind = 'validation'
            elif tokens.intersection({'training', 'train'}):
                kind = 'train'
            else:
                raise ValueError('could not identify the study role')
            metadata = recording_metadata(rows, info, args, kind)
            if metadata['manifest_samples'] not in (None, metadata['samples']):
                notes.append(f'{name}: sample count differs from the manifest')
            if (metadata['encoder_scale_max_error_rad'] or 0) > 1e-9:
                notes.append(f'{name}: CSV angle disagrees with manifest encoder sign, origin or scale')
            recordings.append(Recording(path, sidecar, axis, kind, excursion, band, metadata))
        except (OSError, ValueError) as exc:
            notes.append(f'{name}: {exc}')
    return recordings


def relative(path, directory):
    return path.relative_to(directory).as_posix()


def recording_metadata(rows, info, args, kind):
    def column(name):
        return np.array([number(row.get(name)) for row in rows])

    encoder = column('encoder_sample_monotonic_ns')
    imu = column('imu_t_ns')
    clocked = (encoder > 0) & (imu > 0)
    gyro = info.get('imu_bias') or {}
    dt = np.diff(column('elapsed_s'))
    hz = 1 / np.median(dt) if len(dt) and np.all(dt > 0) else None
    scale, sign = number(info.get('rad_per_count')), number(info.get('sign'))
    origins = info.get('start_counts') or [None]
    angles, counts = column(ENCODER), column('counts')
    error = angles - sign * scale * (counts - number(origins[0]))
    if np.any(np.isfinite(error)):
        scale_error = np.max(abs(error[np.isfinite(error)]))
    else:
        scale_error = None
    return dict(samples=len(rows), manifest_samples=info.get('samples'), measured_hz=hz,
                imu_samples=int(np.sum(np.all(np.isfinite([column(c) for c in IMU_COLUMNS]), axis=0))),
                imu_read_after_encoder_ms=np.median(imu[clocked] - encoder[clocked]) / 1e6 if clocked.any() else None,
                gyro_bias=gyro or None, actuation=info.get('actuation'), seed=args.get('seed'),
                imu_gyro_delay_ms=1000 * Mpu9255Fifo.DLPF_DELAY_S.get(gyro.get('dlpf_config'), 0.),
                encoder_sign=info.get('sign'), encoder_rad_per_count=info.get('rad_per_count'),
                encoder_scale_max_error_rad=scale_error,
                encoder_addresses=sorted({row['encoder_addr'] for row in rows if row.get('encoder_addr')}),
                accel_bytes=sorted({int(a) for a in column('accel_byte') if math.isfinite(a)}),
                microsteps=args.get('microsteps'), pitch_motor=args.get('pitch_motor') if args.get('axis') == 'pitch' else None,
                chirp_position_cap_rad=args.get('chirp_pos_amp') if kind == 'chirp' else None,
                limited_samples=int(np.sum(column('limit_blocked') == 1)), events=info.get('events'))


def read_phase_checks(directory, notes):
    checks = {}
    for path in sorted(directory.rglob('phase0_*.json')):
        try:
            checks[relative(path, directory)] = read_json(path)
        except (OSError, ValueError) as exc:
            notes.append(str(exc))
    return checks


def run_step_fits(recordings, axis, directory, notes):
    train = [run for run in recordings if run.kind == 'train']
    validation = [run for run in recordings if run.kind == 'validation']
    if not train:
        notes.append(f'{axis}: no step training CSV')
    if not validation:
        notes.append(f'{axis}: no independent step validation CSV')
    results = []
    with TemporaryDirectory(prefix='gimbal-study-') as temporary:
        fit_path = Path(temporary) / 'fit.json'
        validation_path = Path(temporary) / 'validation.json'
        for run in train:
            label = relative(run.path, directory)
            result = dict(train_csv=label, fit=None, validation=[])
            results.append(result)
            fit_path.unlink(missing_ok=True)
            command = [str(run.path), '--report-json', str(fit_path)]
            if run.manifest:
                command += ['--manifest', str(run.manifest)]
            outcome = subprocess.run([sys.executable, '-m', 'tools.fit_gimbal_response', *command],
                                     cwd=ROOT, capture_output=True, encoding='utf-8', errors='replace')
            if outcome.returncode:
                notes.append(f'{label}: fitter exited {outcome.returncode}. {outcome.stderr.strip()}'.strip())
                continue
            fit = read_json(fit_path)
            result['fit'] = fit['axes'][axis]
            result['fit_load'] = fit['load']
            for holdout in validation:
                holdout_label = relative(holdout.path, directory)
                validation_path.unlink(missing_ok=True)
                command = [sys.executable, '-m', 'tools.validate_gimbal_fit', '--fit-report', str(fit_path),
                           '--validation-csv', str(holdout.path), '--axes', axis, '--output', str(validation_path)]
                outcome = subprocess.run(command, cwd=ROOT, capture_output=True, encoding='utf-8', errors='replace')
                if outcome.returncode:
                    notes.append(f'{holdout_label}: validator exited {outcome.returncode}. {outcome.stderr.strip()}'.strip())
                    continue
                report = read_json(validation_path)
                result['validation'].append(dict(csv=holdout_label, acceptance=report['acceptance'],
                                                 qualification=report['qualification'],
                                                 quality_filter=report['quality_filter'], **report['axes'][axis]))
    return results


def elapsed_on_sensor_clock(row, elapsed, sensor_column):
    sensor, encoder = row.get(sensor_column), row.get('encoder_sample_monotonic_ns')
    if sensor and encoder and int(sensor) > 0 and int(encoder) > 0:
        return elapsed + (int(sensor) - int(encoder)) * 1e-9
    return elapsed


def read_stage(path, motor, pitch_sign, yaw_sign, gyro_delay_s=0.):
    """Use pre-biased F5 gyro samples and preserve their acquisition clock."""
    index_by_elapsed = {time: i for i, time in enumerate(motor.t_output)}
    samples, times, indices = [], [], []
    for row in csv_rows(path):
        elapsed = number(row.get('elapsed_s'))
        i = index_by_elapsed.get(elapsed)
        if i is None or row.get('valid_encoder') in ('0', 'false', 'False') or row.get('send_ok') in ('0', 'false', 'False'):
            continue
        sample = tuple(number(row.get(column)) for column in IMU_COLUMNS)
        if not all(map(math.isfinite, sample)) or math.hypot(*sample[:3]) == 0:
            continue
        times.append(elapsed_on_sensor_clock(row, elapsed, 'imu_t_ns') - gyro_delay_s)
        indices.append(i)
        samples.append(sample)
    if len(samples) < 2:
        raise ValueError('no usable stage IMU samples')
    times, indices = np.asarray(times), np.asarray(indices)
    if np.any(np.diff(times) <= 0) or np.any(np.diff(indices) <= 0):
        raise ValueError('IMU timestamps must be strictly increasing')
    mount = ImuMount()
    tilt = np.asarray([imu_pitch_up_rad(*sample[:3], mount) for sample in samples])
    gx, gy, gz = np.asarray(samples).T[3:]
    # A yaw sweep holds pitch fixed. Median gravity tilt avoids projecting yaw
    # through the accelerometer's dynamic deflection during a sine or chirp.
    fixed_tilt = float(np.median(tilt))
    rate = (pitch_sign * gy if motor.axis == 'pitch' else
            yaw_sign * np.array([imu_yaw_rate(x, z, fixed_tilt, mount) for x, z in zip(gx, gz)]))
    dwells = []
    for f, start, part in motor.dwells:
        lo, hi = indices.searchsorted((part.start, part.stop))
        if hi > lo:
            dwells.append((f, start, slice(lo, hi)))
    return Stage(replace(motor, t_input=motor.t_input[indices], t_output=times, u=motor.u[indices],
                         y=rate, dwells=dwells), tilt)


def read_ramp(path, motor, stage):
    """Compare relative angles on the IMU clock, with independent zeros after gaps."""
    motor_omega = nyquist.read_sweep(path, COMMAND, OMEGA)
    t = stage.rate.t_output
    cadence = np.median(np.diff(motor.t_output))
    # Interpolate only within a supported encoder bracket.
    def supported(times):
        right = np.clip(times.searchsorted(t), 1, len(times) - 1)
        return ((t >= times[0]) & (t <= times[-1]) & (times[right] - times[right - 1] <= 3 * cadence))

    keep = supported(motor.t_output) & supported(motor_omega.t_output)
    t = t[keep]
    if len(t) < 2:
        raise ValueError('encoder and stage IMU lack common timing support')
    motor_angle = np.interp(t, motor.t_output, motor.y)
    motor_rate = np.interp(t, motor_omega.t_output, motor_omega.y)
    stage_rate, tilt = stage.rate.y[keep], stage.tilt[keep]
    stage_angle = np.empty(len(t))
    segments = np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 3 * cadence) + 1)
    for segment in segments:
        start = segment[0]
        motor_angle[segment] -= motor_angle[start]
        stage_angle[start] = 0
        for previous, current in zip(segment, segment[1:]):
            dt = t[current] - t[previous]
            prediction = stage_angle[previous] + .5 * dt * (stage_rate[current] + stage_rate[previous])
            if motor.axis == 'pitch':
                # Slow-ramp gravity reference corrects long-term gyro drift.
                weight = -math.expm1(-dt / 4)
                prediction += weight * (tilt[current] - tilt[start] - prediction)
            stage_angle[current] = prediction
    strokes = []
    phases = []
    for _, group in groupby(csv_rows(path), key=lambda row: row.get('setting_id')):
        rows = list(group)
        row = rows[0]
        phases.append((row.get('phase'), number(row.get('elapsed_s')) - number(row.get('phase_elapsed_s')),
                       number(rows[-1].get('elapsed_s')),
                       number(row.get('direction')) * number(row.get('rate_setting_rad_s'))))
    for (phase, start, _, rate), (next_phase, _, end, _) in zip(phases, phases[1:]):
        if phase in ('step', 'random_step') and next_phase == 'settle' and math.isfinite(rate) and rate:
            if math.isfinite(start) and math.isfinite(end):
                lo, hi = t.searchsorted((start, end), side='right')
                if hi - lo >= 5 and end <= t[-1] + cadence and np.all(np.diff(t[lo:hi]) <= 3 * cadence):
                    strokes.append((lo, hi, rate))
    return Ramp(t, motor_angle, stage_angle, motor_rate, stage_rate, segments, strokes)


def stroke_metrics(ramp):
    """Signed movement from the start of a stroke through the following hold."""
    rows = []
    for lo, hi, rate in ramp.strokes or ():
        # Use the previous hold to establish the origin. For the first stroke
        # the initial encoder/IMU reads precede transmitted motion.
        start = ramp.t[lo]
        first = slice(np.searchsorted(ramp.t, start - .1), lo) if lo else slice(0, 1)
        last = slice(np.searchsorted(ramp.t, ramp.t[hi - 1] - .1), hi)
        motor, stage = (np.median(x[last]) - np.median(x[first]) for x in (ramp.motor, ramp.stage))
        rows.append(dict(start_s=start, command_rate_rad_s=rate, motor_delta_rad=motor, stage_delta_rad=stage))
    motor_total = sum(abs(row['motor_delta_rad']) for row in rows)
    stage_total = sum(abs(row['stage_delta_rad']) for row in rows)
    return dict(strokes=rows, stage_over_motor=stage_total / motor_total if motor_total > 0 else None)


def commanded_reversal_play(ramp, still_rate):
    # Combining repeated directions across holds lets a reversal remain
    # unresolved until the drive takes up the play, possibly on a later stroke.
    runs = [list(group) for _, group in groupby(ramp.strokes, key=lambda stroke: stroke[2] > 0)]
    play, unresolved = [], 0
    for previous, current in zip(runs, runs[1:]):
        sign = np.sign(current[0][2])
        start, end = current[0][0], current[-1][1]
        if not np.any(np.diff(ramp.t[previous[-1][0]:end]) > 3 * np.median(np.diff(ramp.t))):
            search = previous[-1][0]
            reversal = search + np.argmin(sign * ramp.motor[search:start + 1])
            advances = sign * ramp.stage_rate[start:end] > still_rate
            crossings = np.flatnonzero(advances[:-2] & advances[1:-1] & advances[2:])
            if len(crossings):
                play.append(1000 * max(0., sign * (ramp.motor[start + crossings[0]] - ramp.motor[reversal])))
                continue
        unresolved += 1
    return play, unresolved


def coupling_metrics(ramp, moving_rate, still_rate):
    motor, stage = ramp.motor, ramp.stage
    windup = motor - stage
    moving = abs(ramp.motor_rate) >= moving_rate
    stuck = moving & (abs(ramp.stage_rate) <= still_rate)
    play = []
    unresolved = 0
    if ramp.strokes:
        play, unresolved = commanded_reversal_play(ramp, still_rate)
    for segment in (() if ramp.strokes else ramp.segments):
        active = segment[moving[segment]]
        direction = np.sign(ramp.motor_rate[active])
        changes = np.flatnonzero(direction[1:] != direction[:-1]) + 1
        for i, change in enumerate(changes):
            sign = direction[change]
            previous, current = active[change - 1:change + 1]
            end = active[changes[i + 1]] if i + 1 < len(changes) else segment[-1] + 1
            reversal = previous + np.argmin(sign * motor[previous:current + 1])
            advances = sign * ramp.stage_rate[reversal:end] > still_rate
            starts = np.flatnonzero(advances[:-2] & advances[1:-1] & advances[2:])
            if len(starts):
                play.append(1000 * max(0., sign * (motor[reversal + starts[0]] - motor[reversal])))
            else:
                unresolved += 1
    motor_swing = sum(np.ptp(motor[part]) for part in ramp.segments)
    stage_swing = sum(np.ptp(stage[part]) for part in ramp.segments)
    return dict(samples=len(motor), segments=len(ramp.segments),
                stage_over_motor=stage_swing / motor_swing if motor_swing > 0 else None,
                stroke_travel=stroke_metrics(ramp) if ramp.strokes else None,
                windup_pp_mrad=1000 * max(np.ptp(windup[part]) for part in ramp.segments),
                windup_rms_mrad=1000 * np.sqrt(np.mean(windup ** 2)),
                stuck_pct=100 * stuck.sum() / moving.sum() if moving.any() else None,
                reversal_play_width_mrad=np.median(play) if play else None,
                reversal_play_widths_mrad=play, unresolved_reversals=unresolved)


def angular_response(response):
    return replace(response, gain=response.gain / (2j * np.pi * response.frequency_hz))


def frequency_response(sweeps, kind, args):
    if kind == 'stepped_sine':
        return nyquist.stepped_sine_response(sweeps, args.discard_cycles)
    return nyquist.welch_response(sweeps, args.nperseg)


def candidate_response(candidate, f):
    """Evaluate the fitted motor plant's linear part at positive frequencies."""
    p = candidate['parameters']
    c = candidate.get('coefficients', {})
    s = 2j * np.pi * f
    if 'dt_s' in c:
        dt = c['dt_s']
        delay = np.exp(-s * dt)
        if candidate['model'] == F5_FOLLOWER:
            alpha = math.exp(-dt / c['tau_s'])
            gain = (1 - alpha) * delay * (dt / (1 - delay) + c['lead_s']) / (1 - alpha * delay)
        else:
            b = c.get('c_u', .5 * (c.get('c_u_pos', 0) - c.get('c_u_neg', 0)))
            gain = dt * b * delay / ((1 - c['c_omega'] * delay) * (1 - delay))
        gain = np.where(f < .5 / dt, gain, np.nan + 1j * np.nan)
    else:
        gain = p['a_u'] / (s * (s + p['a_f']))
    return gain * np.exp(-s * p['delay_s'])


def loop_response(gain, frequency, kp, delay_ms):
    return kp * gain * np.exp(-2j * np.pi * frequency * delay_ms / 1000)


def summarize_response(response, min_coherence):
    f, g, coherence = response.frequency_hz, response.gain, response.coherence
    margins = [dict(kp=kp, extra_delay_ms=delay, **nyquist.stability_margins(
        f, loop_response(g, f, kp, delay), coherence, min_coherence))
        for delay in DELAYS_MS for kp in KP]
    return dict(frequency_hz=f.tolist(), gain_real=g.real.tolist(), gain_imag=g.imag.tolist(),
                coherence=coherence.tolist(), averages=response.averages.tolist(), margins=margins)


def describing_points(sweeps, discard_cycles, *, stage_angle=False):
    """Estimate N(A,f) from paired motor-angle and stage-angle fundamentals."""
    paired = defaultdict(list)
    for motor, stage, gyro_noise in sweeps:
        stage_parts = {(f, start): part for f, start, part in stage.dwells}
        clocks = (motor.t_input, motor.t_output, stage.t_output)
        dts = [np.median(np.diff(clock)) for clock in clocks]
        for f, start, motor_part in motor.dwells:
            stage_part = stage_parts.get((f, start))
            if stage_part is None:
                continue
            times = (motor.t_input[motor_part], motor.t_output[motor_part], stage.t_output[stage_part])
            values = (motor.u[motor_part], motor.y[motor_part], stage.y[stage_part])
            cycles = math.floor((min(t[-1] + 1.5 * dt for t, dt in zip(times, dts)) - start) * f)
            for cycle in range(discard_cycles, cycles):
                t0 = start + cycle / f
                u, x, stage_phasor = (nyquist.cycle_phasor(t, y, t0, 1 / f, dt)
                              for t, y, dt in zip(times, values, dts))
                if u is not None and x is not None and stage_phasor is not None:
                    angle = stage_phasor if stage_angle else stage_phasor / (2j * np.pi * f)
                    paired[f].append((u, x, angle, gyro_noise))
    points = {}
    for f, cycles in sorted(paired.items()):
        if len(cycles) < 2:
            continue
        u, x, y, noise = np.asarray(cycles).T
        uu, xx, yy = (float(np.mean(abs(p) ** 2)) for p in (u, x, y))
        if min(uu, xx) <= 1e-16:
            continue
        ux, xy = np.mean(u.conj() * x), np.mean(x.conj() * y)
        amplitude, gain = math.sqrt(xx), xy / xx
        resolved = 2 * np.pi * f * amplitude * abs(gain) > np.max(noise.real)
        points[f] = DescribingPoint(amplitude, ux / uu, gain, min(1., abs(ux) ** 2 / (uu * xx)),
                                    min(1., abs(xy) ** 2 / (xx * yy)) if yy else math.nan, len(cycles), resolved)
    return points


def bilinear(corners, pos):
    """Interpolate the two amplitude rows at a fractional log-frequency and amplitude."""
    freq, amplitude = pos
    low, high = (1 - freq) * corners[:, 0] + freq * corners[:, 1]
    return (1 - amplitude) * low + amplitude * high


def predict_cycles(points, min_coherence):
    """Find same-frequency intersections within measured amplitude/frequency cells."""
    from scipy.optimize import least_squares

    predictions = []
    frequencies = sorted({f for level in points.values() for f in level})
    for a0, a1 in zip(SINE_EXCURSIONS, SINE_EXCURSIONS[1:]):
        lo, hi = points.get(a0, {}), points.get(a1, {})
        for f0, f1 in zip(frequencies, frequencies[1:]):
            corners = [[row.get(f) for f in (f0, f1)] for row in (lo, hi)]
            if any(p is None or not p.stage_motion_resolved or not (min(p.coherence, p.motor_coherence) >= min_coherence)
                   for row in corners for p in row):
                continue
            amplitudes = np.asarray([[p.motor_amplitude for p in row] for row in corners])
            if np.any(amplitudes[0] >= amplitudes[1]):
                continue
            motor = np.asarray([[p.motor_gain for p in row] for row in corners])
            stage_motor = np.asarray([[p.gain for p in row] for row in corners])
            for delay in DELAYS_MS:
                for kp in KP:
                    def terms(pos):
                        f = f0 * (f1 / f0) ** pos[0]
                        return f, loop_response(bilinear(motor, pos), f, kp, delay), bilinear(stage_motor, pos)

                    def residual(pos):
                        _, loop, gain = terms(pos)
                        error = 1 + loop * gain
                        return [error.real, error.imag]

                    solution = least_squares(residual, [.5, .5], bounds=(0, 1),
                                             ftol=1e-10, xtol=1e-10, gtol=1e-12)
                    error = np.linalg.norm(solution.fun)
                    if error > 1e-6 or np.linalg.matrix_rank(solution.jac) < 2:
                        continue
                    f, loop, gain = terms(solution.x)
                    amplitude = bilinear(amplitudes, solution.x)
                    if any(p['kp'] == kp and p['extra_delay_ms'] == delay
                           and math.isclose(p['frequency_hz'], f, rel_tol=1e-5)
                           and math.isclose(p['motor_amplitude_rad'], amplitude, rel_tol=1e-5)
                           for p in predictions):
                        continue
                    predictions.append(dict(kp=kp, extra_delay_ms=delay, frequency_hz=f,
                                            motor_amplitude_rad=amplitude, stage_amplitude_rad=amplitude * abs(gain),
                                            nominal_excursion_bracket_rad=[a0, a1], frequency_bracket_hz=[f0, f1],
                                            loop_real=loop.real, loop_imag=loop.imag, residual=error))
    return sorted(predictions, key=lambda p: (p['extra_delay_ms'], p['kp'], p['frequency_hz']))


def summarize_describing(points, predictions):
    measurements = []
    for excursion, level in points.items():
        for f, p in level.items():
            inverse = -1 / p.gain if p.gain else complex(math.nan, math.nan)
            measurements.append(dict(nominal_excursion_rad=excursion, frequency_hz=f,
                                     motor_amplitude_rad=p.motor_amplitude, stage_amplitude_rad=p.motor_amplitude * abs(p.gain),
                                     N_real=p.gain.real, N_imag=p.gain.imag, N_magnitude=abs(p.gain),
                                     N_phase_deg=np.angle(p.gain, deg=True), negative_inverse_real=inverse.real,
                                     negative_inverse_imag=inverse.imag, coherence=p.coherence,
                                     stage_motion_resolved=p.stage_motion_resolved,
                                     motor_gain_real=p.motor_gain.real, motor_gain_imag=p.motor_gain.imag,
                                     motor_coherence=p.motor_coherence, cycles=p.cycles))
    return dict(measurements=measurements, harmonic_balance_candidates=predictions)


def analyze_axis(recordings, axis, directory, args, notes):
    fits = run_step_fits(recordings, axis, directory, notes)
    sweeps = defaultdict(list)
    ramps, step_coupling = [], []
    for run in recordings:
        if axis == 'pitch' and run.kind in ('train', 'validation'):
            continue
        label = relative(run.path, directory)
        try:
            motor = nyquist.read_sweep(run.path, COMMAND, ENCODER)
        except (OSError, ValueError) as exc:
            notes.append(str(exc))
            continue
        try:
            stage = read_stage(run.path, motor, args.imu_pitch_sign, args.imu_yaw_sign,
                               run.metadata['imu_gyro_delay_ms'] / 1000)
        except (OSError, ValueError) as exc:
            if run.kind not in ('train', 'validation') or run.metadata['imu_samples']:
                notes.append(f'{label}: {exc}')
            stage = None
        if run.kind in ('train', 'validation', 'slow_ramp'):
            if stage is not None:
                try:
                    ramp = read_ramp(run.path, motor, stage)
                    if run.kind == 'slow_ramp':
                        ramps.append((label, ramp))
                    elif ramp.strokes:
                        step_coupling.append(dict(csv=label, **stroke_metrics(ramp)))
                except (OSError, ValueError) as exc:
                    notes.append(f'{label}: {exc}')
        else:
            sweeps[run.kind, run.excursion].append((run, motor, stage))

    traces, measured, points = [], [], {}
    for (kind, excursion), group in sweeps.items():
        label = 'chirp' if kind == 'chirp' else (
            f'sine {excursion:g} rad' if excursion is not None else 'sine, excursion unknown')
        level = {}
        if kind == 'stepped_sine':
            level = describing_points([
                (motor, stage.rate, (run.metadata['gyro_bias'] or {}).get('std_rad_s', 0.))
                for run, motor, stage in group if stage], args.discard_cycles)
            nominal = next((amp for amp in SINE_EXCURSIONS if excursion is not None
                            and math.isclose(amp, excursion)), None)
            if level and nominal is not None:
                points[nominal] = level
        for source, data in (('motor', [(run, motor) for run, motor, _ in group]),
                             ('stage', [(run, stage.rate) for run, _, stage in group if stage is not None])):
            if not data:
                continue
            inputs, samples = zip(*data)
            try:
                response = frequency_response(samples, kind, args)
                if kind == 'chirp' and all(run.chirp_band for run in inputs):
                    f = response.frequency_hz
                    mask = np.logical_or.reduce([(f >= run.chirp_band[0]) & (f <= run.chirp_band[1]) for run in inputs])
                    if not mask.any():
                        raise ValueError('no Welch bins in the swept frequency band')
                    response = replace(response, gain=np.where(mask, response.gain, complex(np.nan, np.nan)),
                                       coherence=np.where(mask, response.coherence, np.nan))
                if source == 'stage':
                    response = angular_response(response)
                    if level:
                        resolved = np.array([f not in level or level[f].stage_motion_resolved
                                             for f in response.frequency_hz])
                        response = replace(response, coherence=np.where(resolved, response.coherence, np.nan))
            except ValueError as exc:
                notes.append(f'{axis} {source} {label}: {exc}')
                continue
            traces.append(Trace(label, source, response))
            measured.append(dict(label=label, source=source, kind=kind, sine_excursion_rad=excursion,
                                 csvs=[relative(run.path, directory) for run in inputs],
                                 **summarize_response(response, args.min_coherence)))

    if not ramps:
        notes.append(f'{axis}: no usable slow-ramp CSV with stage IMU')
    if not any(s['kind'] == 'chirp' for s in measured):
        notes.append(f'{axis}: no usable chirp CSV')
    for amp in SINE_EXCURSIONS:
        if amp not in points:
            notes.append(f'{axis}: no paired motor and stage sine fundamentals at nominal {amp:g} rad')

    bands = [t.response.frequency_hz[np.isfinite(t.response.gain)] for t in traces
             if np.any(np.isfinite(t.response.gain))]
    low = min(f[0] for f in bands) if bands else .1
    high = max(f[-1] for f in bands) if bands else 8.
    f = np.geomspace(low, high, 500) if low < high else np.geomspace(low / 2, high * 2, 500)
    models = []
    for result in fits:
        fit = result['fit']
        if fit is None:
            continue
        for candidate in fit['model_comparison']:
            model = candidate['model']
            label = model if len(fits) == 1 else f"{model} ({Path(result['train_csv']).stem})"
            response = nyquist.FrequencyResponse(f, candidate_response(candidate, f), np.ones(len(f)), np.zeros(len(f)))
            selected = model == fit['selected_model']
            traces.append(Trace(label, 'selected fit' if selected else 'candidate fit', response))
            models.append(dict(model=model, train_csv=result['train_csv'], selected=selected,
                               **summarize_response(response, args.min_coherence)))

    points = dict(sorted(points.items()))
    predictions = predict_cycles(points, args.min_coherence) if len(points) >= 2 else []
    coupling = [dict(csv=label, **coupling_metrics(ramp, args.moving_rate, args.still_rate)) for label, ramp in ramps]
    describing = summarize_describing(points, predictions)
    coherent = [p['N_magnitude'] for p in describing['measurements']
                if p['stage_motion_resolved'] and p['coherence'] >= args.min_coherence
                and p['motor_coherence'] >= args.min_coherence]
    describing['median_resolved_stage_over_motor'] = np.median(coherent) if coherent else None
    report = dict(step_fits=fits, coupling=coupling, step_coupling=step_coupling,
                  measured_responses=measured, fitted_responses=models, describing_function=describing)
    return report, traces, ramps, points, predictions


def figure(figsize):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=figsize, layout='constrained')
    FigureCanvasAgg(fig)
    return fig


def no_data(ax, label):
    ax.text(.5, .5, label, transform=ax.transAxes, ha='center', va='center', color='0.4')


def complex_axes(ax, xlabel, ylabel, zoom=None):
    ax.axhline(0, color='0.65', lw=.7)
    ax.axvline(0, color='0.65', lw=.7)
    ax.set(xlabel=xlabel, ylabel=ylabel, aspect='equal')
    if zoom:
        ax.set(xlim=zoom[0], ylim=zoom[1])
    ax.grid(alpha=.2)


def supported_gain(response, min_coherence):
    return np.where(response.coherence >= min_coherence, response.gain, np.nan + 1j * np.nan)


def nyquist_bands(response, min_coherence, delay_ms=0):
    gain = supported_gain(response, min_coherence)
    mag, phase = nyquist.bode_values(gain)
    f = response.frequency_hz
    phase -= 360 * f * delay_ms / 1000
    points = np.flatnonzero(np.isfinite(mag))
    for part in np.split(points, np.flatnonzero(np.diff(points) > 1) + 1):
        if len(part) < 2:
            continue
        grid = np.geomspace(f[part[0]], f[part[-1]], max(len(part), 100))
        m = np.interp(np.log(grid), np.log(f[part]), mag[part])
        p = np.interp(np.log(grid), np.log(f[part]), phase[part])
        yield grid, 10 ** (m / 20) * np.exp(1j * np.deg2rad(p))


def save_bode_nyquist(path, axis, traces, min_coherence):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle
    from matplotlib.ticker import FixedLocator, FuncFormatter

    fig = figure((13, 10))
    grid = fig.add_gridspec(6, 2)
    mag = fig.add_subplot(grid[:3, 0])
    phase = fig.add_subplot(grid[3:, 0], sharex=mag)
    styles = {'motor': '-', 'stage': '--', 'selected fit': '-.', 'candidate fit': ':'}
    colors = {label: f'C{i % 10}' for i, label in enumerate(dict.fromkeys(t.label for t in traces))}
    for trace in traces:
        gain = supported_gain(trace.response, min_coherence)
        m, p = nyquist.bode_values(gain)
        points = np.flatnonzero(np.isfinite(p))
        if not len(points):
            continue
        for part in np.split(points, np.flatnonzero(np.diff(points) > 1) + 1):
            # Use the branch around the low-frequency integrator so an
            # isolated chirp segment near +180° appears near −180°.
            p[part] -= 360 * math.floor((p[part[0]] + 270) / 360)
        settings = dict(color=colors[trace.label], linestyle=styles[trace.source],
                        marker='.' if trace.source in ('motor', 'stage') else None, markersize=3)
        mag.semilogx(trace.response.frequency_hz, m, label=f'{trace.source} {trace.label}', **settings)
        phase.semilogx(trace.response.frequency_hz, p, **settings)
    mag.set(title='Command rate to angle', ylabel='Magnitude (dB)')
    phase.set(xlabel='Frequency (Hz)', ylabel='Phase (deg)')
    phase.axhline(-180, color='.5', lw=.7)
    phase.xaxis.set_major_locator(FixedLocator([.2, .4, .7, 1, 1.5, 2.2, 3, 4, 8, 16]))
    phase.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
    phase.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ''))
    mag.tick_params(labelbottom=False)
    for ax in (mag, phase):
        ax.grid(which='both', alpha=.25)
    if mag.lines:
        mag.legend(fontsize=7, ncols=2)
    else:
        no_data(mag, 'No usable frequency response or step fit')
    sine_labels = {t.label for t in traces if t.label.startswith('sine')}
    preferred = 'sine 0.12 rad' if axis == 'pitch' else 'sine 0.25 rad'
    reference_sine = preferred if preferred in sine_labels else min(sine_labels, default=None)
    references = [t for t in traces if t.source in ('motor', 'stage') and t.label in ('chirp', reference_sine)]
    for i, delay in enumerate(DELAYS_MS):
        ax = fig.add_subplot(grid[2 * i:2 * i + 2, 1])
        ax.set_title(f'{delay} ms extra delay')
        ax.plot(-1, 0, 'kx', zorder=4)
        ax.add_patch(Circle((0, 0), 1, fill=False, edgecolor='.72', ls=':', lw=.8))
        bands = [list(nyquist_bands(t.response, min_coherence, delay)) for t in references]
        for index, kp in enumerate(KP):
            for trace, segments in zip(references, bands):
                f = trace.response.frequency_hz
                loop = loop_response(supported_gain(trace.response, min_coherence), f, kp, delay)
                is_sine = trace.label == reference_sine
                for _, plant in segments:
                    curve = kp * plant
                    ax.plot(curve.real, curve.imag, styles[trace.source], color=f'C{index}',
                            lw=1.2 if is_sine else .65, alpha=.9 if is_sine else .45)
                if is_sine:
                    ax.plot(loop.real, loop.imag, 'o', color=f'C{index}', mfc='none', ms=3, alpha=.75)
        complex_axes(ax, 'Re L', 'Im L', ((-1.65, .3), (-1.35, .6)))
        if i == 0 and references:
            handles = [Line2D([], [], color=f'C{k}', label=f'Kp {kp:g}') for k, kp in enumerate(KP)]
            handles += [Line2D([], [], color='.25', linestyle=styles[source], label=source.capitalize())
                        for source in ('motor', 'stage')]
            if reference_sine:
                handles.append(Line2D([], [], color='.25', linestyle='none', marker='o', mfc='none', label=reference_sine))
            if any(t.label == 'chirp' for t in references):
                handles.append(Line2D([], [], color='.25', lw=.65, alpha=.45, label='Chirp'))
            ax.legend(handles=handles, fontsize=7, ncols=2, loc='upper left', bbox_to_anchor=(1, 1))
        if not references:
            no_data(ax, 'No usable response')
    fig.suptitle(f'{axis.capitalize()} Bode and Nyquist\nCoherent positive-frequency data near −1', fontsize=11)
    fig.savefig(path, dpi=140)


def save_coupling(path, analysis, min_coherence):
    fig = figure((12, 10))
    plots = fig.subplots(4, 2)
    for column, axis in enumerate(AXES):
        angles, rates, follow, windup = plots[:, column]
        angles.set_title(axis.capitalize())
        ramps = analysis[axis][2]
        points = analysis[axis][0]['describing_function']['measurements']
        if not ramps and points:
            angles.set_title(f'{axis.capitalize()} stepped-sine coupling')
            for excursion in sorted({p['nominal_excursion_rad'] for p in points}):
                level = [p for p in points if p['nominal_excursion_rad'] == excursion]
                f = [p['frequency_hz'] for p in level]
                for ax, field in zip((angles, rates, follow, windup),
                                     ('N_magnitude', 'N_phase_deg', 'motor_amplitude_rad', 'stage_amplitude_rad')):
                    ax.plot(f, [p[field] if p['stage_motion_resolved'] and
                                (p['coherence'] or 0) >= min_coherence else np.nan for p in level],
                            'o-', label=f'{excursion:g} rad')
            angles.legend(title='Configured excursion', fontsize=8)
            for ax, label in zip(plots[:, column],
                                 ('Stage / motor magnitude', 'Stage phase vs motor (deg)', 'Motor peak (rad)', 'Stage peak (rad)')):
                ax.set(xlabel='Frequency (Hz)', ylabel=label)
                ax.grid(alpha=.2)
            continue
        for i, (label, ramp) in enumerate(ramps):
            color = f'C{i % 10}'
            for k, part in enumerate(ramp.segments):
                t = ramp.t[part] - ramp.t[0]
                m, s = ramp.motor[part], ramp.stage[part]
                angles.plot(t, m, color=color, label=label if not k else None)
                angles.plot(t, s, '--', color=color)
                rates.plot(t, ramp.motor_rate[part], color=color)
                rates.plot(t, ramp.stage_rate[part], '--', color=color)
                follow.plot(m, s, color=color)
                windup.plot(t, 1000 * (m - s), color=color)
        if ramps:
            angles.set_title(f'{axis.capitalize()} ramp (motor solid, stage dashed)')
            angles.legend(fontsize=7)
            low, high = follow.get_xlim()
            follow.plot([low, high], [low, high], ':', color='0.5', lw=1)
        else:
            no_data(angles, 'No usable slow-ramp IMU data')
        angles.set(xlabel='Time (s)', ylabel='Relative angle (rad)')
        rates.set(xlabel='Time (s)', ylabel='Rate (rad/s)')
        follow.set(xlabel='Motor angle (rad)', ylabel='Stage angle (rad)')
        windup.set(xlabel='Time (s)', ylabel='Motor − stage (mrad)')
        for ax in plots[:, column]:
            ax.grid(alpha=.2)
    fig.suptitle('Physical stage motion and motor encoder motion')
    fig.savefig(path, dpi=140)


def save_describing_plot(path, analysis, min_coherence):
    from matplotlib.lines import Line2D

    fig = figure((12, 12))
    plots = fig.subplots(len(DELAYS_MS) + 1, 2)
    for column, axis in enumerate(AXES):
        points, predictions = analysis[axis][3:]
        preferred = .12 if axis == 'pitch' else .25
        reference = preferred if preferred in points else next(iter(points), None)
        level = points.get(reference, {})
        f = np.asarray(list(level))
        coherent_motor = {f: p.motor_gain for f, p in level.items() if p.motor_coherence >= min_coherence}
        motor = np.asarray([coherent_motor.get(freq, complex(np.nan, np.nan)) for freq in f])
        measured = np.asarray(sorted({freq for level in points.values() for freq in level}))
        motor_bands = [(np.geomspace(f0, f1, 48), np.linspace(coherent_motor[f0], coherent_motor[f1], 48))
                       for f0, f1 in zip(measured, measured[1:]) if f0 in coherent_motor and f1 in coherent_motor]
        loci = defaultdict(list)
        for i, (excursion, data) in enumerate(points.items()):
            for freq, p in data.items():
                if p.stage_motion_resolved and min(p.coherence, p.motor_coherence) >= min_coherence and abs(p.gain) > 1e-8:
                    loci[freq].append((i, -1 / p.gain))
        for row, delay in enumerate(DELAYS_MS):
            ax = plots[row, column]
            ax.set_title(f'{axis.capitalize()} · {delay} ms extra delay'
                         + (f' · {reference:g} rad motor reference' if reference is not None else ''))
            complex_axes(ax, 'Real', 'Imaginary', ((-2.1, .35), (-2.85, .3)))
            for i, kp in enumerate(KP):
                loop = loop_response(motor, f, kp, delay)
                ax.plot(loop.real, loop.imag, '.', ms=3, color=f'C{i}')
                for grid, plant in motor_bands:
                    loop = loop_response(plant, grid, kp, delay)
                    ax.plot(loop.real, loop.imag, lw=.85, color=f'C{i}')
            for freq, values in loci.items():
                locus = np.asarray([z for _, z in values])
                ax.plot(locus.real, locus.imag, color='.45', lw=.65)
                for j, z in values:
                    ax.plot(z.real, z.imag, ('o', 's', '^')[j], color='.2', ms=4, mfc='white')
                if row == 0 and len(values) == 1:
                    ax.annotate(f'{freq:g} Hz', (z.real, z.imag), xytext=(5, -8),
                                textcoords='offset points', fontsize=8)
            for prediction in predictions:
                if prediction['extra_delay_ms'] == delay:
                    ax.plot(prediction['loop_real'], prediction['loop_imag'], '*', color=f'C{KP.index(prediction["kp"])}',
                            markeredgecolor='black', ms=10)
            if not points:
                no_data(ax, 'No paired stepped-sine IMU data')
            elif row == 0:
                handles = [Line2D([], [], color=f'C{i}', label=f'Kp {kp:g}') for i, kp in enumerate(KP)]
                handles += [Line2D([], [], marker=marker, color='.25', linestyle='none', mfc='white',
                                   label=f'{amp:g} rad') for amp, marker in zip(points, ('o', 's', '^'))]
                ax.legend(handles=handles, fontsize=7, ncols=1, loc='upper left', bbox_to_anchor=(1, 1))
        ax = plots[-1, column]
        for i, (excursion, level) in enumerate(points.items()):
            for freq, p in level.items():
                resolved = p.stage_motion_resolved and p.coherence >= min_coherence
                ax.semilogy(p.motor_amplitude, abs(p.gain), ('o', 's', '^')[i] if resolved else 'x',
                            color=f'C{i + 6}', ms=5)
            ax.plot([], [], ('o', 's', '^')[i], color=f'C{i + 6}', label=f'{excursion:g} rad')
        if points:
            ax.plot([], [], 'x', color='.35', label='Unresolved')
            ax.legend(fontsize=8, ncols=2)
        ax.set(xlabel='Measured motor peak (rad)', ylabel='|N(A,f)|', title=f'{axis.capitalize()} coupling by amplitude')
        ax.grid(alpha=.2)
    fig.suptitle('Motor loop and −1/N(A,f) near the intersection region\n'
                 'Gray lines join resolved amplitudes at fixed frequency. Stars mark candidate cycles.')
    fig.savefig(path, dpi=140)


def finite_json(value):
    if isinstance(value, dict):
        return {key: finite_json(entry) for key, entry in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(entry) for entry in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


def shown(value):
    return '—' if value is None else f'{value:.4g}'


def camera_loop_check(traces, min_coherence):
    reference = next((t.response for t in traces if t.source == 'stage' and t.label == 'sine 0.12 rad'), None)
    if reference is None:
        return None
    f = reference.frequency_hz
    index = np.searchsorted(f, CAMERA_PITCH_OBSERVED_HZ) - 1
    if not 0 <= index < len(f) - 1:
        return None
    section = slice(index, index + 2)
    gain = supported_gain(reference, min_coherence)[section]
    if not np.all(np.isfinite(gain)):
        return None
    mag, phase = nyquist.bode_values(gain)
    log_f = np.log(f[section])
    freq = CAMERA_PITCH_OBSERVED_HZ
    magnitude_db = np.interp(math.log(freq), log_f, mag) + 20 * math.log10(7)
    phase_deg = np.interp(math.log(freq), log_f, phase)
    return dict(reference='stage sine 0.12 rad', frequency_hz=freq, kp=7,
                loop_gain_db=magnitude_db,
                phase_deg_by_extra_delay={str(d): phase_deg - 360 * freq * d / 1000 for d in DELAYS_MS},
                total_extra_delay_s_to_minus_180=(180 + phase_deg) / (360 * freq))


def markdown(summary):
    lines = [
        '# Offline gimbal system identification and Nyquist study', '',
        f"Sweep directory `{summary['input_dir']}`.", '',
        'Measured plant responses map requested rate to physical angle in each feedback frame. '
        'Stage angle FRFs use bias-corrected gyro in rad/s divided by jω. Pitch uses +gyro_y by default. '
        'Yaw uses +[gyro_z cos(pitch) − gyro_x sin(pitch)] at the median calibrated gravity tilt of each run. '
        'The 0.94 scale applies to accelerometer tilt only. '
        'Encoder angles use the sign and radians per count recorded in each manifest. '
        'Encoder and IMU acquisition timestamps share a monotonic clock. '
        'The recorded gyro filter setting supplies a nominal group-delay correction where available.', '',
        'Step-model overlays describe motor motion. The transfer functions linearize the fitted '
        'dynamics with inactive deadbands and speed caps, and treat applied and requested rates as equal. '
        'The asymmetric model uses the mean signed input slope. '
        'The 0, 35 and 70 ms values add transport delay to the delay within the data or fit. '
        'Margins use adjacent coherent bins and describe measured-band crossovers of L = Kp G exp(−jωd) '
        'under negative unity feedback. The table selects the closest-to-zero margin for each crossover type. '
        'A dash means no supported crossover was resolved in-band. Partial Nyquist loci and amplitude-dependent '
        'FRFs do not establish closed-loop stability.', '',
        'Slow-ramp angles share a zero within each timing segment. Pitch uses a 4 s gravity correction, '
        'and yaw uses relative gyro integration subject to drift. The coupling ratio divides summed stage '
        'angle swings by summed motor angle swings. Peak-to-peak windup is the largest segment range. '
        'Stuck percent counts moving-motor samples with stage rate below the still threshold. '
        'Reversal play measures encoder travel from a commanded direction change to three consecutive stage samples moving '
        'in the new direction. The table shows the median of resolved reversals. Stroke-travel coupling sums absolute '
        'motor and stage endpoint changes from before each step to the end of its hold.', '',
        'The describing function N(A,f) is the complex stage-to-motor first-harmonic gain. A is measured '
        'motor peak amplitude, while the 0.05, 0.12 and 0.25 rad labels are the configured excursions. '
        'Candidate limit cycles solve Kp G_motor(jω) exp(−jωd) = −1/N(A,f) at a common frequency '
        'inside coherent measured cells. A stage fundamental at or below the manifest’s stationary gyro RMS '
        'is treated as unresolved. Its reciprocal can be dominated by noise. '
        'Persistence and stability require time-domain evidence. '
        '[Describing function analysis](https://www.cds.caltech.edu/~murray/books/AM08/pdf/fbs-loopanal_24Jul2020.pdf#page=27)', '',
        'The JSON contains all FRF points, qualification thresholds, crossover frequencies and delay/gain combinations.', '',
    ]
    lines.extend(['## Recordings and preflight checks', '',
                  '| CSV | Role | Samples (IMU) | Hz | Encoder address / sign | Microsteps / acc | Gyro delay (ms) |',
                  '|---|---|---:|---:|---|---|---:|'])
    for run in summary['inputs']:
        addresses = ', '.join(run['encoder_addresses']) or '—'
        acc = ', '.join(str(n) for n in run['accel_bytes']) or '—'
        lines.append(f"| {run['csv']} | {run['kind']} | {run['samples']} ({run['imu_samples']}) | "
                     f"{shown(run['measured_hz'])} | {addresses} / {shown(run['encoder_sign'])} | "
                     f"{shown(run['microsteps'])} / {acc} | {shown(run['imu_gyro_delay_ms'])} |")
    lines.append('')
    checks = summary['phase0_checks']
    if checks:
        lines.extend(['Preflight files are archived in JSON under `phase0_checks`. '
                      'These checks describe the capture setup.', ''])
        for name, data in checks.items():
            detail = ''
            if name.endswith('phase0_bus_probe.json') and isinstance(data, dict):
                detail = ', '.join(f"{addr} had {probe['failed']}/{probe['reads']} failed reads"
                                   for addr, probe in data.items() if isinstance(probe, dict) and {'failed', 'reads'} <= probe.keys())
            elif name.endswith('phase0_enable_state.json') and isinstance(data, dict):
                detail = ', '.join(f'{addr} = 0x{state}' for addr, state in data.get('enable_3A_hex', {}).items())
            elif name.endswith('phase0_microsteps.json') and isinstance(data, list):
                detail = ', '.join(f"address {motor['address']} at {motor['microsteps']} microsteps"
                                   for motor in data if isinstance(motor, dict) and {'address', 'microsteps'} <= motor.keys())
            elif name.endswith('phase0_imu_tilt.json') and isinstance(data, dict):
                detail = f"stationary pitch {shown(data.get('imu_pitch_up_deg'))} deg ({shown(data.get('samples'))} samples)"
            elif name.endswith('phase0_yaw_mode.json') and isinstance(data, dict):
                detail = str(data.get('mode_name') or '')
            lines.append(f'- `{name}`' + (f' recorded {detail}.' if detail else '.'))
        lines.append('')
    for axis, data in summary['axes'].items():
        lines.extend([f'## {axis.capitalize()}', '', f'[Bode and Nyquist plot]({axis}_bode_nyquist.png)', ''])
        for result in data['step_fits']:
            fit = result['fit']
            if not fit:
                continue
            lines.extend([f"### Fit from `{result['train_csv']}`", '', f"Selected `{fit['selected_model']}`.", '',
                          '| Model | Parameters | Train RMSE ω / θ | Internal validation RMSE ω / θ |',
                          '|---|---|---|---|'])
            for model in fit['model_comparison']:
                params = {**model['parameters'], **model.get('coefficients', {})}
                formatted = ', '.join(f'{k}={shown(v)}' for k, v in params.items() if v is not None)
                errors = [' / '.join(shown(model[split].get(k)) for k in ('omega_rmse', 'theta_rmse'))
                          for split in ('train_metrics', 'validation_metrics')]
                lines.append(f"| {model['model']} | {formatted} | {' | '.join(errors)} |")
            lines.append('')
            for val in result['validation']:
                qual = val['qualification']
                gates = ', '.join(qual['failures']) or 'all gates passed'
                omega, angle = (shown(val['metrics'].get(k)) for k in ('omega_rmse', 'theta_rmse'))
                lines.extend([f"Holdout `{val['csv']}` · {'Qualified' if qual['qualified'] else 'Failed qualification'} "
                              f"({gates}). RMSE {omega} rad/s and {angle} rad.", ''])
        if data['coupling']:
            lines.extend(['### Slow-ramp coupling', '',
                          '| CSV | Stage/motor | Windup p-p (mrad) | Windup RMS (mrad) | Stuck (%) | Play (mrad) | Unresolved reversals |',
                          '|---|---:|---:|---:|---:|---:|---:|'])
            fields = ('stage_over_motor', 'windup_pp_mrad', 'windup_rms_mrad', 'stuck_pct',
                      'reversal_play_width_mrad', 'unresolved_reversals')
            for ramp in data['coupling']:
                lines.append(f"| {ramp['csv']} | " + ' | '.join(shown(ramp[k]) for k in fields) + ' |')
            lines.append('')
            for ramp in data['coupling']:
                if ramp['stroke_travel']:
                    strokes = ramp['stroke_travel']['strokes']
                    lines.extend(['| Ramp speed (rad/s) | Strokes | Peak motor travel (mrad) | Peak stage travel (mrad) |',
                                  '|---:|---:|---:|---:|'])
                    for speed in sorted({abs(stroke['command_rate_rad_s']) for stroke in strokes}):
                        at_speed = [stroke for stroke in strokes if abs(stroke['command_rate_rad_s']) == speed]
                        travel = [max(abs(s[key]) for s in at_speed) * 1000 for key in ('motor_delta_rad', 'stage_delta_rad')]
                        lines.append(f'| {speed:g} | {len(at_speed)} | {shown(travel[0])} | {shown(travel[1])} |')
                    lines.append('')
        if data['step_coupling']:
            lines.extend(['### Step-and-hold coupling', '',
                          '| CSV | Strokes | Stage / motor total stroke travel |', '|---|---:|---:|'])
            for row in data['step_coupling']:
                lines.append(f"| {row['csv']} | {len(row['strokes'])} | {shown(row['stage_over_motor'])} |")
            lines.append('')
        series = data['measured_responses'] + [dict(label=r['model'], source='fit', **r)
                                              for r in data['fitted_responses'] if r['selected']]
        if series:
            lines.extend(['### Phase margin and gain margin by extra delay', '',
                          'Each cell reports phase margin in degrees and gain margin in dB.',
                          '', '| Response | Kp | 0 ms | 35 ms | 70 ms |', '|---|---:|---:|---:|---:|'])
            for trace in series:
                source = trace.get('train_csv') or trace['source']
                for kp in KP:
                    margins = [f"{shown(row['phase_margin_deg'])} / {shown(row['gain_margin_db'])}"
                               for row in trace['margins'] if row['kp'] == kp]
                    lines.append(f"| {source} {trace['label']} | {kp:g} | " + ' | '.join(margins) + ' |')
            lines.append('')
        describing = data['describing_function']
        if describing['measurements']:
            lines.extend(['### Measured describing function', '',
                          f"Median resolved stage/motor first-harmonic magnitude was "
                          f"**{shown(describing['median_resolved_stage_over_motor'])}** across the sine settings for this axis.", '',
                          '| Configured rad | Hz | Motor peak (mrad) | Stage peak (mrad) | N phase (deg) | Re(−1/N) | Im(−1/N) | Coherence |',
                          '|---:|---:|---:|---:|---:|---:|---:|---:|'])
            for row in describing['measurements']:
                ok = row['stage_motion_resolved'] and all(
                    row[k] is not None and row[k] >= summary['settings']['min_coherence']
                    for k in ('coherence', 'motor_coherence'))
                fields = [row[k] for k in ('N_phase_deg', 'negative_inverse_real', 'negative_inverse_imag')] if ok else [None] * 3
                values = [row['nominal_excursion_rad'], row['frequency_hz'], 1000 * row['motor_amplitude_rad'],
                          1000 * row['stage_amplitude_rad'], *fields, row['coherence']]
                lines.append('| ' + ' | '.join(map(shown, values)) + ' |')
            lines.append('')
        candidates = describing['harmonic_balance_candidates']
        lines.extend(['### Harmonic-balance candidates', ''])
        if candidates:
            lines.extend(['| Kp | Extra delay (ms) | Frequency (Hz) | Motor peak (rad) | Stage peak (rad) |',
                          '|---:|---:|---:|---:|---:|'])
            for row in candidates:
                fields = ('kp', 'extra_delay_ms', 'frequency_hz', 'motor_amplitude_rad', 'stage_amplitude_rad')
                lines.append('| ' + ' | '.join(shown(row[k]) for k in fields) + ' |')
            lines.append('')
        else:
            lines.extend(['No intersection resolved within the available coherent measurement cells.', ''])
    check = summary['pitch_camera_loop']
    if check:
        lines.extend(['## Camera-loop interpretation and tuning', '',
                      f"The operations runbook documents a ±15° camera ROI pitch oscillation near "
                      f"{check['frequency_hz']:g} Hz at Kp 7. These sweeps bypassed the camera and outer controller.", ''])
        pitch = next(r for r in summary['axes']['pitch']['measured_responses']
                     if r['source'] == 'stage' and r['sine_excursion_rad'] == .12)
        at_delay = {m['kp']: m for m in pitch['margins'] if m['extra_delay_ms'] == 70}
        for kp in (3, 4, 5, 7):
            m = at_delay[kp]
            lines.append(f"- Pitch 0.12 rad stage response, Kp {kp:g}, 70 ms extra delay. "
                         f"Phase margin {shown(m['phase_margin_deg'])}° at {shown(m['gain_crossover_hz'])} Hz. "
                         f"Gain margin {shown(m['gain_margin_db'])} dB at {shown(m['phase_crossover_hz'])} Hz.")
        lines.extend(['',
                      f"At the reported {check['frequency_hz']:g} Hz, the Kp 7 pitch stage loop has "
                      f"{shown(check['loop_gain_db'])} dB gain and {shown(check['phase_deg_by_extra_delay']['70'])}° phase "
                      f"with 70 ms added delay. Pure delay would require about "
                      f"{shown(check['total_extra_delay_s_to_minus_180'] * 1000)} ms total added delay to reach −180° "
                      "at that frequency, with the same gain. Thus the measured stage lag explains the loss of margin "
                      "as Kp rises. The observed lower-frequency oscillation needs additional loop dynamics or a "
                      "large-amplitude mechanism. Candidate contributors include capture age and jitter, camera "
                      "pose timestamp error, apparent target rate from uncompensated camera motion, and rate or "
                      "acceleration limiting. The sweeps do not identify their individual contributions.", '',
                      "For scale, ±15° implies a peak proportional request of about 1.83 rad/s at Kp 7. "
                      "The checked-in hardware profile caps automatic requests at 0.5 rad/s. "
                      "An ideal triangular ±15° motion at that slope would take about 2.1 s per cycle. "
                      "This places a rate-limited swing on the observed timescale. Its actual period depends on "
                      "reversal timing, acceleration, and physical stage motion. "
                      "See `docs/operations_runbook.md` and `configs/base/controller.yaml`.", '',
                      "The controller configuration records a prior camera run where Kp 5 held and Kp 7 oscillated. "
                      "A later run with acceleration byte 230 found Kp 5 overshot without centering faster than Kp 3. "
                      "That later run also records stable yaw at Kp 4 with the camera timing fix. "
                      "The margins above apply to the proportional loop from these sweeps, while those runs "
                      "exercised the full camera controller.", '',
                      '- For a stationary camera reference, begin with pitch Kp 3, yaw Kp 1.5–2, '
                      'feedforward scale 0, and prediction 0. Log frame capture age, raw and predicted angle error, '
                      'estimated target rate, requested and applied rate, motor encoder, and stage pose on the same clock.',
                      '- For pitch, evaluate Kp 4 and then 5 in separate stationary-reference runs. Check that the '
                      'response damps after a small displacement, and retain Kp 3 if the stage overshoots repeatedly, '
                      'rate limiting dominates, or delay rises. Keep Kp 7 out of the camera profile pending closed-loop evidence.',
                      '- For yaw, avoid using additional gain or integral action to take up lost motion. Verify '
                      'that the physical stage follows at each reversal before adding any backlash compensation. '
                      'Tune any feedforward separately after verifying the reconstructed rate stays near zero '
                      'for a stationary reference while the camera moves.', ''])
    lines.extend(['[Stage and motor coupling](stage_vs_motor_coupling.png) · '
                  '[Describing-function Nyquist plots](describing_function_nyquist.png)', ''])
    if summary['notes']:
        lines.extend(['## Data availability and quality', '', *[f'- {note}' for note in summary['notes']], ''])
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sweep_dir', type=Path, nargs='?')
    parser.add_argument('--input-dir', type=Path, help='sweep directory (alternative to the positional argument)')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--nperseg', type=int, default=256, help='Welch window length in samples')
    parser.add_argument('--discard-cycles', type=int, default=1, help='initial cycles discarded per sine dwell')
    parser.add_argument('--min-coherence', type=float, default=.6)
    parser.add_argument('--imu-pitch-sign', type=int, default=1, choices=(-1, 1), help='sign of stage gyro_y')
    parser.add_argument('--imu-yaw-sign', type=int, default=1, choices=(-1, 1), help='sign of projected stage yaw rate')
    parser.add_argument('--moving-rate', type=float, default=.01, help='minimum moving motor speed (rad/s)')
    parser.add_argument('--still-rate', type=float, default=.005, help='maximum stuck stage speed (rad/s)')
    args = parser.parse_args(argv)
    if (args.input_dir is None) == (args.sweep_dir is None):
        parser.error('supply exactly one input directory')
    directory = (args.input_dir or args.sweep_dir).resolve()
    if not directory.is_dir():
        parser.error(f'input is not a directory: {directory}')
    if args.nperseg < 8 or args.discard_cycles < 0 or not 0 <= args.min_coherence <= 1:
        parser.error('use nperseg ≥ 8, discard-cycles ≥ 0 and coherence in [0, 1]')
    if not 0 <= args.still_rate < args.moving_rate < math.inf:
        parser.error('use finite rates with 0 ≤ still-rate < moving-rate')
    output = args.output_dir.resolve()
    if output.is_relative_to(directory) and (output / 'summary.csv').is_file() and (output / 'summary.json').exists():
        parser.error('the output summary.json could overwrite the manifest for summary.csv')
    notes = []
    try:
        recordings = discover(directory, notes)
        phase0_checks = read_phase_checks(directory, notes)
        analysis = {axis: analyze_axis([run for run in recordings if run.axis == axis], axis, directory, args, notes)
                    for axis in AXES}
        sources = [dict(csv=relative(run.path, directory), axis=run.axis, kind=run.kind,
                        manifest=relative(run.manifest, directory) if run.manifest else None,
                        sine_excursion_rad=run.excursion, chirp_band_hz=run.chirp_band,
                        **run.metadata) for run in recordings]
        settings = dict(kp=KP, extra_delay_ms=DELAYS_MS, nominal_sine_excursions_rad=SINE_EXCURSIONS,
                        nperseg=args.nperseg, discard_cycles=args.discard_cycles, min_coherence=args.min_coherence,
                        imu_pitch_sign=args.imu_pitch_sign, imu_yaw_sign=args.imu_yaw_sign,
                        motor_moving_rate_rad_s=args.moving_rate, stage_still_rate_rad_s=args.still_rate)
        summary = finite_json(dict(format='idcs.sysid_study_analysis', version=2, input_dir=str(directory),
                                   settings=settings, inputs=sources, notes=notes, phase0_checks=phase0_checks,
                                   pitch_camera_loop=camera_loop_check(analysis['pitch'][1], args.min_coherence),
                                   axes={axis: result[0] for axis, result in analysis.items()}))
        output.mkdir(parents=True, exist_ok=True)
        for axis, result in analysis.items():
            save_bode_nyquist(output / f'{axis}_bode_nyquist.png', axis, result[1], args.min_coherence)
        save_coupling(output / 'stage_vs_motor_coupling.png', analysis, args.min_coherence)
        save_describing_plot(output / 'describing_function_nyquist.png', analysis, args.min_coherence)
        (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        (output / 'REPORT.md').write_text(markdown(summary) + '\n', encoding='utf-8')
    except ImportError as exc:
        parser.error(f'{exc}. Install the analysis dependencies with python -m pip install .[sysid]')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f'Wrote study report to {output.resolve()} ({len(recordings)} recordings, {len(notes)} data notes)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
