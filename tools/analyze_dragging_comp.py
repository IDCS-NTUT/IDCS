"""Replay the 2026-12-02 gimbal sweeps offline and write the compensation report."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import platform
import subprocess

import numpy as np
from scipy import optimize, signal

from jetson.motion.backlash import YawBacklash
from tools import run_sysid_study_analysis as study


CAMERA_S = .070
CONTROLLER_S = .020
RATE_LIMIT = 1.0
ACCEL_LIMIT = 2.5
PITCH_KP = (3, 4, 5, 7)
YAW_KP = (2, 3, 4)
YAW_MODES = ('uncompensated', 'fixed 62 mrad', 'IMU-gated')
YAW_FLOOR = .10
YAW_HOLD = .020


def pitch_response(summary):
    response = next(r for r in summary['axes']['pitch']['measured_responses']
                    if r['source'] == 'stage' and r['label'] == 'sine 0.12 rad')
    f = np.array(response['frequency_hz'])
    plant = np.array(response['gain_real']) + 1j * np.array(response['gain_imag'])
    return f, plant, np.array(response['coherence'])


def pitch_loops(kp, kd, frequency, plant, gyro_s):
    s = 2j * np.pi * frequency
    inner = kd * s * plant * np.exp(-s * gyro_s)
    camera = kp * plant * np.exp(-s * CAMERA_S) / (1 + inner)
    return camera, inner


def fit_pitch_rate(frequency, plant, coherence, threshold):
    """Fit a stable causal rate plant to the coherent complex stage-angle response."""
    keep = coherence >= threshold
    s = 2j * np.pi * frequency[keep]
    target = s * plant[keep]

    def transfer(params):
        gain, natural, damping, lag, zero = params
        numerator = [gain * zero, gain] if zero > 1e-10 else [gain]
        return numerator, np.polymul([lag, 1], [1 / natural**2, 2 * damping / natural, 1])

    def residual(params):
        numerator, denominator = transfer(params)
        predicted = np.polyval(numerator, s) / np.polyval(denominator, s)
        error = (predicted - target) / abs(target)
        return np.r_[error.real, error.imag]

    fit = optimize.least_squares(residual, [.80, 7., .5, .025, .02],
                                 bounds=([.4, 2., .15, .001, 0.], [1.3, 25., 2., .3, .5]))
    return signal.TransferFunction(*transfer(fit.x)), np.sqrt(np.mean(abs(residual(fit.x))**2) * 2)


def delayed(values, index, delay_s, dt):
    offset = delay_s / dt
    whole = int(offset)
    blend = offset - whole
    return values[max(0, index-whole)] * (1-blend) + values[max(0, index-whole-1)] * blend


def pitch_step(kp, kd, plant, gyro_s):
    """Time-domain surrogate with held 50 Hz commands and sign-preserving damping."""
    dt = .001
    interval = round(CONTROLLER_S / dt)
    a, b, c, _, _ = signal.cont2discrete(signal.tf2ss(plant.num, plant.den), dt)
    state = np.zeros(a.shape[0])
    b, c = b.ravel(), c.ravel()
    angle, rate = np.zeros(12001), np.zeros(12001)
    demand = .12
    output = 0.
    for i in range(len(angle)-1):
        if i % interval == 0:
            controller = kp * (demand - delayed(angle, i, CAMERA_S, dt))
            gyro = delayed(rate, i, gyro_s, dt)
            direction = math.copysign(1., controller)
            output = direction * np.clip(direction * (controller-kd*gyro), 0., RATE_LIMIT) if controller else 0.
        state = a @ state + b * output
        rate[i+1] = c @ state
        angle[i+1] = angle[i] + (rate[i]+rate[i+1]) * dt / 2
    return max(0., 100 * (np.max(angle) / demand - 1))


@dataclass
class YawPlant:
    play: float
    breakaway: float
    slope: float
    motor: float = 0.
    motor_rate: float = 0.
    stage: float = 0.
    spring_target: float = 0.
    direction: int = 0
    loaded_direction: int = 0
    loaded_motor: float = 0.
    stage_lag_s: float = .025

    def step(self, rate, dt, motor_tau_s):
        self.motor_rate += -math.expm1(-dt / motor_tau_s) * (rate - self.motor_rate)
        travel = self.motor_rate * dt
        self.motor += travel
        # Once sliding, the stage follows the compliant moving slope. Reversing
        # unloads the spring before the other side can break free.
        if self.direction and travel * self.direction > 0:
            self.spring_target += self.slope * travel
            self.loaded_motor = self.motor
        else:
            self.direction = 0
            direction = 1 if travel > 0 else -1
            if self.loaded_direction == 0:
                threshold = self.breakaway
            elif direction == self.loaded_direction:
                threshold = 0.
            else:
                threshold = self.play
            excess = direction * (self.motor - self.loaded_motor) - threshold
            if excess > 0:
                self.direction = self.loaded_direction = direction
                self.loaded_motor = self.motor
                self.spring_target += direction * (self.slope * excess + (.005 if threshold else 0.))
        old = self.stage
        self.stage += -math.expm1(-dt / self.stage_lag_s) * (self.spring_target - self.stage)
        return (self.stage - old) / dt


def yaw_calibration(root, summary, gyro_s):
    path = root / 'raw/yaw-ramp.csv'
    motor = study.nyquist.read_sweep(path, study.COMMAND, study.ENCODER)
    stage = study.read_stage(path, motor, 1, 1, gyro_s)
    ramp = study.read_ramp(path, motor, stage)
    settings = summary['settings']
    coupling = study.coupling_metrics(ramp, settings['motor_moving_rate_rad_s'], settings['stage_still_rate_rad_s'])
    slow = [r for r in coupling['stroke_travel']['strokes'] if abs(r['command_rate_rad_s']) == .05]
    breakaway = max(abs(r['motor_delta_rad']) for r in slow)
    axis = summary['axes']['yaw']
    slope = round(np.mean([v['stage_over_motor'] for v in axis['step_coupling']]), 2)
    fit = axis['step_fits'][0]['fit']
    return coupling, breakaway, slope, fit['parameters']['tau_s']


def yaw_replay(kp, mode, kd, gyro_s, play, breakaway, slope, motor_tau, scenario):
    dt = .001
    interval = round(CONTROLLER_S / dt)
    steps = round(scenario[-1][0] / dt)
    plant = YawPlant(play, breakaway, slope)
    gated = mode == 'IMU-gated'
    backlash = YawBacklash(0. if mode == 'uncompensated' else .062, adapt=False, imu_gate=gated,
                          hold_rate_rad_s=YAW_HOLD, min_breakaway_rate_rad_s=YAW_FLOOR)
    t = np.arange(steps) * dt
    motor, angle, rate = (np.zeros(steps) for _ in range(3))
    demand = np.zeros(steps)
    for (start, position), (end, _) in zip(scenario, scenario[1:]):
        demand[round(start/dt):round(end/dt)] = position
    ramped = output = 0.
    endpoint = None
    for i in range(steps-1):
        if i % interval == 0:
            intent = np.clip(kp * (demand[i] - delayed(angle, i, CAMERA_S, dt)), -RATE_LIMIT, RATE_LIMIT)
            cap = ACCEL_LIMIT * CONTROLLER_S
            if intent * ramped < 0:
                ramped = math.copysign(min(abs(intent), cap), intent)
            elif abs(intent) <= abs(ramped):
                ramped = intent
            else:
                ramped = ramped + np.clip(intent-ramped, -cap, cap)
            gyro = delayed(rate, i, gyro_s, dt)
            backlash.stage(plant.motor)
            stamp = round(t[i] * 1e9)
            output = backlash.rate(ramped, plant.motor, RATE_LIMIT, now_ns=stamp, imu_sample_ns=stamp,
                                   stage_rate=gyro)
            endpoint = backlash.windup_limit
            if gated and output == ramped and ramped:
                opposing = abs(gyro) >= .015 and abs(plant.motor_rate) >= .03 and gyro*plant.motor_rate < 0
                if not opposing and (ramped*gyro >= 0 or plant.motor_rate*gyro > 0):
                    direction = math.copysign(1., ramped)
                    output = direction * np.clip(direction*(ramped - kd*gyro), 0., RATE_LIMIT)
        applied = output
        if endpoint is not None:
            direction, bound = endpoint
            headroom = max(0., direction * (bound - plant.motor))
            applied = direction * min(abs(output), headroom / YawBacklash.TAKEUP_TAU_S)
        rate[i+1] = plant.step(applied, dt, motor_tau)
        motor[i+1], angle[i+1] = plant.motor, plant.stage
    return t, motor, angle, rate


def yaw_metrics(t, stage, rate, start, end, goal):
    i, j = t.searchsorted([start, end])
    direction = np.sign(goal - stage[i])
    overshoot = max(0., np.max(direction * (stage[i:j] - goal))) * 1000
    outside = np.flatnonzero(abs(stage[i:j] - goal) > .020)
    first = 0 if not outside.size else outside[-1] + 1
    moving = np.flatnonzero(direction * rate[i:j] >= .03)
    lag = None if not moving.size else t[i+moving[0]] - start
    return (None if i+first >= j else t[i+first] - start), overshoot, lag


def fmt(value, decimals=2):
    return '—' if value is None else f'{value:.{decimals}f}'


def plot_pitch(path, frequency, plant, gyro_s, kd, coherence, threshold):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout='constrained')
    for gain, color in zip(PITCH_KP, ('C0', 'C1', 'C2', 'C3')):
        for damping, style in ((0., '--'), (kd, '-')):
            loop, _ = pitch_loops(gain, damping, frequency, plant, gyro_s)
            loop = np.where(coherence >= threshold, loop, np.nan+1j*np.nan)
            mag, phase = study.nyquist.bode_values(loop)
            label = f'Kp {gain}, Kd {damping:.2f} s'
            axes[0].semilogx(frequency, mag, style, marker='.', color=color, label=label)
            if gain == PITCH_KP[0]:  # Kp changes magnitude only
                axes[1].semilogx(frequency, phase, style, marker='.', label=f'Kd {damping:.2f} s')
            axes[2].plot(loop.real, loop.imag, style, marker='.', color=color)
    axes[0].axhline(0, color='0.6', linewidth=1)
    axes[1].axhline(-180, color='0.6', linewidth=1)
    axes[2].plot(-1, 0, 'kx')
    axes[0].legend(fontsize=8, ncol=2)
    axes[1].legend(fontsize=9)
    for ax in axes[:2]:
        ax.set_xticks(frequency, [f'{f:g}' for f in frequency])
        ax.tick_params(axis='x', which='minor', labelbottom=False)
    for ax, ylabel in zip(axes, ('Magnitude (dB)', 'Phase (deg)', 'Imaginary')):
        ax.set(xlabel='Frequency (Hz)' if ax != axes[2] else 'Real', ylabel=ylabel)
        ax.grid(alpha=.25)
    axes[2].set(xlim=(-2, 1), ylim=(-3, .6), title='Positive-frequency locus near −1')
    fig.suptitle('Pitch camera loop · 0.12 rad hardware sweep · 70 ms video delay')
    fig.savefig(path, dpi=170)
    plt.close(fig)


def report(root, output, pitch_kd, yaw_kd):
    summary_path = root / 'analysis/summary.json'
    summary = study.read_json(summary_path)
    threshold = summary['settings']['min_coherence']
    gyro_s = next(r['imu_gyro_delay_ms'] for r in summary['inputs'] if r['csv'] == 'pitch-sine-0p12.csv') / 1000
    frequency, plant, coherence = pitch_response(summary)
    pitch_model, fit_error = fit_pitch_rate(frequency, plant, coherence, threshold)
    coupling, breakaway, slope, motor_tau = yaw_calibration(root, summary, gyro_s)
    play = coupling['reversal_play_width_mrad'] / 1000
    pitch_ratio = summary['axes']['pitch']['describing_function']['median_resolved_stage_over_motor']
    lines = [
        '# Camera-gimbal dragging compensation, 2026-12-02', '',
        '## Pitch camera loop', '',
        'The stage-angle frequency response `G` comes from the 0.12 rad pitch B sine sweep in `summary.json`. '
        f'The median stage-to-motor gain across the recorded pitch sines is {pitch_ratio:.3f}. '
        'The system-identification analysis already removes the nominal gyro delay from `G`. '
        f'The inner rate loop restores {gyro_s*1000:.1f} ms on its gyro path only. '
        'The outer loop is `Kp G exp(−s × 0.070) / (1 + Kd s G exp(−s × 0.0059))`. '
        f'Margins use adjacent bins with coherence at least {threshold:g} and log-frequency interpolation. '
        f'The largest measured-bin inner-loop magnitude at Kd {pitch_kd:g} s is '
        f'{np.max(np.abs(pitch_loops(1, pitch_kd, frequency, plant, gyro_s)[1][coherence>=threshold])):.3f}.', '',
        '[Measured-band Bode and Nyquist plots](dragging_pitch_bode_nyquist.png)', '',
        '| Kp | PM off (°) | PM on (°) | PM gain (°) | GM off (dB) | GM on (dB) | Step OS off (%) | Step OS on (%) | Reduction (pp) |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for kp in PITCH_KP:
        off, on = [study.nyquist.stability_margins(frequency, pitch_loops(kp, kd, frequency, plant, gyro_s)[0],
                                                   coherence, threshold) for kd in (0., pitch_kd)]
        pm0, pm1 = off['phase_margin_deg'], on['phase_margin_deg']
        os0, os1 = [pitch_step(kp, kd, pitch_model, gyro_s) for kd in (0., pitch_kd)]
        numbers = (pm0, pm1, None if pm0 is None or pm1 is None else pm1-pm0,
                   off['gain_margin_db'], on['gain_margin_db'], os0, os1, os0-os1)
        lines.append(f'| {kp} | ' + ' | '.join(map(fmt, numbers)) + ' |')
    lines.extend([
        '', 'A dash marks an unresolved measured-band crossover. The Nyquist trace covers the coherent measured band. '
        'Step overshoot uses a causal surrogate fitted to the same complex bins, a 120 mrad reference step, '
        '50 Hz command updates, 1 ms integration, the two measured delays and a 1 rad/s command cap. '
        'The pitch step comparison omits a separate controller acceleration ramp to isolate the damping gain. '
        f'The relative complex fit RMS is {fit_error:.1%}. These are simulated step values. '
        'The roughly 50 px observed on 2026-11-30 came from a separate live test.', '',
        '## Yaw elastic stick-slip replay', '',
        f'`yaw-ramp.csv` yields {1000*play:.2f} mrad median reversal play, '
        f'{coupling["windup_pp_mrad"]:.2f} mrad peak-to-peak windup and {1000*breakaway:.2f} mrad '
        'maximum motor displacement on the 0.05 rad/s stuck strokes. '
        f'The replay uses that last value as the neutral breakaway distance, a {slope:.2f} moving slope '
        'from the mean step-train and holdout stroke ratios, and the identified motor rate pole '
        f'({1000*motor_tau:.2f} ms). The stage surrogate relaxes at 25 ms and releases 5 mrad of elastic '
        'displacement at breakaway. These two values are model assumptions. The ramp samples show only '
        'the combined slip and follow motion. The controller runs at 50 Hz with 70 ms video delay, '
        f'{gyro_s*1000:.1f} ms gyro delay and a {ACCEL_LIMIT:g} rad/s² requested-rate ramp.', '',
        '`t20` measures entry into ±20 mrad for the rest of each segment. Overshoot is absolute peak '
        'past the new reference along the step direction. Reversal lag ends at the first stage speed '
        'of 30 mrad/s in the new direction. The test steps to +120 mrad, waits four seconds, then reverses '
        'to −120 mrad for six seconds. The dither test starts unloaded and alternates ±5 mrad every '
        '200 ms for 2.4 s. It reports peak-to-peak excursion.', '',
        '| Kp | Mode | Step t20 (s) | Step OS (mrad) | Reversal t20 (s) | Reversal OS (mrad) | Reversal lag (s) | Dither motor (mrad) | Dither stage (mrad) |',
        '|---:|:---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    dither = [(i*.2, (-1)**i*.005) for i in range(12)] + [(2.4, 0.)]
    for kp in YAW_KP:
        for mode in YAW_MODES:
            args = (kp, mode, yaw_kd, gyro_s, play, breakaway, slope, motor_tau)
            t, _, stage, rate = yaw_replay(*args, [(0., .12), (4., -.12), (10., 0.)])
            step_t, step_os, _ = yaw_metrics(t, stage, rate, 0., 4., .12)
            rev_t, rev_os, rev_lag = yaw_metrics(t, stage, rate, 4., 10., -.12)
            _, dith_motor, dith_stage, _ = yaw_replay(*args, dither)
            values = (step_t, step_os, rev_t, rev_os, rev_lag, 1000*np.ptp(dith_motor), 1000*np.ptp(dith_stage))
            lines.append(f'| {kp} | {mode} | ' + ' | '.join(map(fmt, values)) + ' |')
    lines.extend(['', 'A dash in the yaw table marks a condition unreached during its measurement window.', '',
                  '### Yaw damping sensitivity at Kp 3', '',
                  'A 7 mrad step at Kp 3 puts the initial demand just above the hold threshold. '
                  'Overshoot is measured in the 1.5 s after the step. The full-reversal t20 uses the ±120 mrad case above.', '',
                  '| Yaw Kd (s) | Overshoot after 7 mrad step (mrad) | Full-reversal t20 (s) |',
                  '|---:|---:|---:|'])
    for candidate in sorted({0., .05, .10, .20, yaw_kd}):
        args = (3, 'IMU-gated', candidate, gyro_s, play, breakaway, slope, motor_tau)
        _, _, stage, _ = yaw_replay(*args, [(0., .007), (1.5, 0.)])
        overshoot = max(0., 1000 * (np.max(stage) - .007))
        t, _, stage, rate = yaw_replay(*args, [(0., .12), (4., -.12), (10., 0.)])
        settling, _, _ = yaw_metrics(t, stage, rate, 4., 10., -.12)
        lines.append(f'| {candidate:.2f} | {overshoot:.2f} | {fmt(settling)} |')
    lines.extend(['',
                  '## Tuning and provenance', '',
                  f'This run uses pitch Kd {pitch_kd:g} s, yaw Kd {yaw_kd:g} s, yaw hold {YAW_HOLD:g} rad/s '
                  f'and yaw floor {YAW_FLOOR:g} rad/s. The floor uses the first recorded speed with stage motion. '
                  'The hold suppresses the 5 mrad dither through Kp 4. The 0.05 s yaw candidate limits the settling-time '
                  'cost of damping on full reversals. The replay uses the production yaw gate '
                  'with two distinct 30 mrad/s samples, 400 mrad/s boost and a 175 mrad cap. '
                  'The boost ends at confirmation, and the spring and camera delay can still produce overshoot. '
                  'It represents an already calibrated sensor and omits firmware rate quantization and serial jitter. '
                  'Both source study motor fits failed hardware holdout qualification. These results support '
                  'offline tuning candidates. Hardware acceptance requires a separate bench run.', '',
                  'Reproduce with `python -m tools.analyze_dragging_comp <sysid-20261202>`.', '',
                  f'- Python {platform.python_version()}, NumPy {np.__version__}, {platform.system()} {platform.release()}.',
                  '- Sweep timestamps use one monotonic acquisition clock. Replays use deterministic simulated time.',
                  '- Input SHA-256 digests'])
    for input_path in (summary_path, root/'raw/yaw-ramp.csv', root/'raw/pitch-sine-0p12.csv'):
        digest = hashlib.sha256(input_path.read_bytes()).hexdigest()
        lines.append(f'  - `{input_path.relative_to(root).as_posix()}` `{digest}`')
    revision = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip())
    lines += [f'- Worktree revision `{revision}` ({"dirty" if dirty else "clean"}).', '']
    output.parent.mkdir(parents=True, exist_ok=True)
    plot_pitch(output.with_name('dragging_pitch_bode_nyquist.png'), frequency, plant, gyro_s, pitch_kd, coherence, threshold)
    output.write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sweep_dir', type=Path, help='Parent of raw/ and analysis/summary.json')
    parser.add_argument('--output', type=Path, help='Override the destination of the Markdown report')
    parser.add_argument('--pitch-kd', type=float, default=.20)
    parser.add_argument('--yaw-kd', type=float, default=.05)
    args = parser.parse_args()
    report(args.sweep_dir, args.output or args.sweep_dir/'analysis/DRAGGING_COMP_REPORT.md', args.pitch_kd, args.yaw_kd)


if __name__ == '__main__':
    main()
