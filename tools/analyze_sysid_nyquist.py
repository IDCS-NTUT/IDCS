#!/usr/bin/env python3
"""Estimate a gimbal FRF and plot Bode and Nyquist responses from sweep CSVs.

Use CSVs from one axis and excitation type per invocation. Steps and chirps
use Welch spectra. Stepped-sine dwells use complex fits over complete cycles
after discarding the first cycle of each dwell. Both average input, output and
cross power before computing the H1 estimate and magnitude-squared coherence.

Example: python tools/analyze_sysid_nyquist.py yaw.csv --output-dir report/yaw --loop-gain 2
Install analysis dependencies with python -m pip install .[sysid].

The default plant is requested axis rate to measured encoder angle. Margins
and plots use the proportional loop L = loop_gain * G with negative unity
feedback. Gain is in 1/s for the default signals. Margins are measured-band
estimates, with a null value when no qualifying crossover was observed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np


@dataclass
class Sweep:
    axis: str
    t_input: np.ndarray
    t_output: np.ndarray
    u: np.ndarray
    y: np.ndarray
    dwells: list[tuple[float, float, slice]]
    stepped_sine: bool


@dataclass
class FrequencyResponse:
    frequency_hz: np.ndarray
    gain: np.ndarray
    coherence: np.ndarray
    averages: np.ndarray


def read_sweep(path, input_column, output_column):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        missing = {'elapsed_s', input_column, output_column} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{path}: missing columns {", ".join(sorted(missing))}')
        rows = [r for r in reader if all(r.get(flag) not in ('0', 'false', 'False')
                                        for flag in ('valid_encoder', 'send_ok'))
                and (output_column != 'omega_rad_s' or r.get('omega_valid') != '0')]
    axes = {r.get('axis') or 'unknown' for r in rows}
    if len(axes) != 1 or len(rows) < 2:
        raise ValueError(f'{path}: expected at least two valid samples from a single axis')
    try:
        elapsed, u, y = np.array([[float(r[c]) for c in ('elapsed_s', input_column, output_column)]
                                  for r in rows]).T
        if not np.all(np.isfinite([elapsed, u, y])) or np.any(np.diff(elapsed) <= 0):
            raise ValueError('signal data must be finite and elapsed_s strictly increasing')

        # The two events share a monotonic clock. For legacy CSVs with missing or
        # repeated command timestamps, use the per-row elapsed clock for both.
        t_input = elapsed
        if all(r.get('command_tx_monotonic_ns') and r.get('encoder_sample_monotonic_ns') for r in rows):
            tx = np.array([int(r['command_tx_monotonic_ns']) for r in rows], dtype=np.int64)
            enc = np.array([int(r['encoder_sample_monotonic_ns']) for r in rows], dtype=np.int64)
            if np.all(tx > 0) and np.all(enc > 0) and np.all(np.diff(tx) > 0):
                t_input = elapsed + (tx - enc) / 1e9
                if np.any(np.diff(t_input) <= 0):
                    raise ValueError('inconsistent elapsed and monotonic timestamps')

        dwells = []
        stepped_sine = any(r.get('profile') == 'stepped_sine' or r.get('excitation_freq_hz') for r in rows)
        def dwell_key(row):
            return row.get('setting_id'), row.get('excitation_freq_hz')

        start = 0
        for (setting, frequency), group in groupby(rows, key=dwell_key):
            end = start + sum(1 for _ in group)
            if frequency:
                f = float(frequency)
                phase_elapsed = float(rows[start]['phase_elapsed_s'])
                if setting in (None, '') or not math.isfinite(f) or f <= 0 or not math.isfinite(phase_elapsed):
                    raise ValueError('invalid stepped-sine setting, frequency or phase time')
                dwells.append((f, elapsed[start] - phase_elapsed, slice(start, end)))
            start = end
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        raise ValueError(f'{path}: {exc}') from exc
    return Sweep(axes.pop(), t_input, elapsed, u, y, dwells, stepped_sine)


def response_from_spectra(frequency, suu, suy, syy, averages):
    """H1 = S_uy/S_uu with S_uy = E[conj(U) Y]."""
    excited = suu > np.max(suu) * 1e-8
    usable = excited & (syy > 0)
    gain = np.full(len(frequency), complex(np.nan, np.nan))
    coherence = np.full(len(frequency), np.nan)
    gain[excited] = suy[excited] / suu[excited]
    coherence[usable] = np.clip(abs(suy[usable]) ** 2 / (suu[usable] * syy[usable]), 0, 1)
    if not np.any(excited):
        raise ValueError('no input excitation in the analyzed frequency range')
    return FrequencyResponse(frequency, gain, coherence, averages)


def welch_response(sweeps, nperseg):
    from scipy import signal

    # Resample jittered clocks on their common time support and keep gaps out of
    # Welch windows. Use the slowest median cadence across the input runs.
    dt = max(np.median(np.diff(run.t_output)) for run in sweeps)
    step = nperseg - nperseg // 2
    spectra = np.zeros((3, nperseg // 2 + 1), dtype=complex)
    count = 0
    for run in sweeps:
        gap = (np.diff(run.t_input) > 3 * dt) | (np.diff(run.t_output) > 3 * dt)
        for ix in np.split(np.arange(len(run.u)), np.flatnonzero(gap) + 1):
            tu, ty = run.t_input[ix], run.t_output[ix]
            grid = np.arange(max(tu[0], ty[0]), min(tu[-1], ty[-1]) + dt * 1e-8, dt)
            windows = 1 + (len(grid) - nperseg) // step
            if windows <= 0:
                continue
            u = np.interp(grid, tu, run.u[ix])
            y = np.interp(grid, ty, run.y[ix])
            settings = dict(fs=1 / dt, nperseg=nperseg, noverlap=nperseg // 2, detrend='linear')
            frequency, suu = signal.welch(u, **settings)
            _, syy = signal.welch(y, **settings)
            _, suy = signal.csd(u, y, **settings)
            spectra += windows * np.array([suu, suy, syy])
            count += windows
    if count < 2:
        raise ValueError('need at least two Welch windows for coherence; use longer CSVs or reduce --nperseg')
    # Omit DC and the Nyquist bin (the latter lacks a separately resolved phase).
    bands = (frequency > 0) & (frequency < 0.5 / dt)
    suu, suy, syy = spectra[:, bands] / count
    return response_from_spectra(frequency[bands], suu.real, suy, syy.real, np.full(sum(bands), count))


def cycle_phasor(times, values, start, period, dt):
    left, right = times.searchsorted((start, start + period))
    t = times[left:right] - start
    if len(t) < 6 or np.max(np.diff(np.r_[0, t, period])) > 3 * dt:
        return None
    p = t / period
    design = np.column_stack([np.cos(2 * np.pi * p), np.sin(2 * np.pi * p), np.ones(len(p)), p])
    coeffs, _, rank, _ = np.linalg.lstsq(design, values[left:right], rcond=None)
    return complex(coeffs[0], -coeffs[1]) if rank == len(coeffs) else None


def stepped_sine_response(sweeps, discard_cycles):
    phasors = {}
    for run in sweeps:
        dt = np.median(np.diff(run.t_output))
        for f, start, samples in run.dwells:
            period = 1 / f
            tu, ty = run.t_input[samples], run.t_output[samples]
            u, y = run.u[samples], run.y[samples]
            cycles = math.floor((min(tu[-1], ty[-1]) + 1.5 * dt - start) * f)
            pairs = phasors.setdefault(f, [])
            for c in range(discard_cycles, cycles):
                cycle_start = start + c * period
                a = cycle_phasor(tu, u, cycle_start, period, dt)
                b = cycle_phasor(ty, y, cycle_start, period, dt)
                if a is not None and b is not None:
                    pairs.append((a, b))
    if not any(len(pairs) >= 2 for pairs in phasors.values()):
        raise ValueError('need at least two complete retained sine cycles at an excitation frequency')
    frequency = np.array(sorted(phasors))
    spectra = np.zeros((3, len(frequency)), dtype=complex)
    counts = np.array([len(phasors[f]) for f in frequency])
    for i in np.flatnonzero(counts >= 2):
        u, y = np.array(phasors[frequency[i]]).T
        spectra[:, i] = np.mean(abs(u) ** 2), np.mean(u.conj() * y), np.mean(abs(y) ** 2)
    suu, suy, syy = spectra
    return response_from_spectra(frequency, suu.real, suy, syy.real, counts)


def bode_values(gain):
    magnitude = np.full(len(gain), np.nan)
    phase = np.full(len(gain), np.nan)
    points = np.flatnonzero(np.isfinite(gain) & (abs(gain) > 0))
    magnitude[points] = 20 * np.log10(abs(gain[points]))
    for segment in np.split(points, np.flatnonzero(np.diff(points) > 1) + 1):
        phase[segment] = np.rad2deg(np.unwrap(np.angle(gain[segment])))
    return magnitude, phase


def stability_margins(frequency, gain, coherence, min_coherence):
    """Interpolate supported crossovers in log frequency and select the margin closest to zero."""
    mag, phase = bode_values(gain)
    good = np.isfinite(mag) & (coherence >= min_coherence)
    gain_crossovers, phase_crossovers = [], []

    def crossing(x0, x1, level):
        if x0 == x1 or not min(x0, x1) <= level <= max(x0, x1):
            return None
        return (level - x0) / (x1 - x0)

    log_f = np.log(frequency)
    for i in np.flatnonzero(good[:-1] & good[1:]):
        x0, x1 = log_f[i:i + 2]
        m0, m1 = mag[i:i + 2]
        p0, p1 = phase[i:i + 2]
        t = crossing(m0, m1, 0)
        if t is not None:
            margin = (p0 + t * (p1 - p0) + 360) % 360 - 180
            gain_crossovers.append((margin, math.exp(x0 + t * (x1 - x0))))
        first = math.ceil((min(p0, p1) + 180) / 360)
        last = math.floor((max(p0, p1) + 180) / 360)
        for k in range(first, last + 1):
            t = crossing(p0, p1, 360 * k - 180)
            if t is not None:
                phase_crossovers.append((-(m0 + t * (m1 - m0)), math.exp(x0 + t * (x1 - x0))))

    pm, fg = min(gain_crossovers, key=lambda pair: abs(pair[0]), default=(None, None))
    gm, fp = min(phase_crossovers, key=lambda pair: abs(pair[0]), default=(None, None))
    return dict(phase_margin_deg=pm, gain_crossover_hz=fg, gain_margin_db=gm, phase_crossover_hz=fp)


def write_plots(directory, axis, response, loop, min_coherence):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    f = response.frequency_hz
    magnitude, phase = bode_values(loop)
    bode = Figure(figsize=(8, 8), layout='constrained')
    FigureCanvasAgg(bode)
    axes = bode.subplots(3, 1, sharex=True)
    for plot, values, label, baseline in zip(axes, (magnitude, phase, response.coherence),
                                             ('Magnitude (dB)', 'Phase (deg)', 'Coherence'),
                                             (0, -180, min_coherence)):
        plot.semilogx(f, values, '.-')
        plot.axhline(baseline, color='0.45', linestyle='--', linewidth=0.8)
        plot.set_ylabel(label)
        plot.grid(alpha=0.25, which='both')
    axes[-1].set(xlabel='Frequency (Hz)', ylim=(-0.03, 1.03))
    bode.suptitle(f'{axis.capitalize()} measured loop frequency response')
    bode.savefig(directory / 'bode.png', dpi=150)

    nyquist = Figure(figsize=(7, 6), layout='constrained')
    FigureCanvasAgg(nyquist)
    plot = nyquist.subplots()
    plot.plot(loop.real, loop.imag, '.-', markersize=3, label='Positive frequencies')
    plot.plot(loop.real, -loop.imag, '--', label='Negative frequencies (conjugate)')
    plot.plot(-1, 0, 'rx', label='Critical point')
    plot.axhline(0, color='0.6', linewidth=0.7)
    plot.axvline(0, color='0.6', linewidth=0.7)
    plot.set(xlabel='Re L(jω)', ylabel='Im L(jω)', aspect='equal',
             title=f'{axis.capitalize()} measured-band Nyquist plot')
    plot.legend()
    nyquist.savefig(directory / 'nyquist.png', dpi=150)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('csvs', type=Path, nargs='+', help='one or more CSVs for the same axis and excitation type')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--input-column', default='cmd_rate_rad_s')
    parser.add_argument('--output-column', default='angle_rad')
    parser.add_argument('--loop-gain', type=float, default=1.0, help='positive proportional multiplier for margins and plots')
    parser.add_argument('--min-coherence', type=float, default=0.6, help='minimum coherence at both bins bracketing a crossover')
    parser.add_argument('--nperseg', type=int, default=256, help='Welch window length in samples (50%% overlap)')
    parser.add_argument('--discard-cycles', type=int, default=1, help='initial cycles discarded per stepped-sine dwell')
    args = parser.parse_args(argv)
    if not math.isfinite(args.loop_gain) or args.loop_gain <= 0 or not 0 <= args.min_coherence <= 1:
        parser.error('loop gain must be finite and positive, and minimum coherence must be in [0, 1]')
    if args.nperseg < 8 or args.discard_cycles < 0:
        parser.error('--nperseg must be at least 8 and --discard-cycles must be nonnegative')
    try:
        sweeps = [read_sweep(path, args.input_column, args.output_column) for path in args.csvs]
        axis = sweeps[0].axis
        stepped_sine = sweeps[0].stepped_sine
        if any(run.axis != axis or run.stepped_sine != stepped_sine for run in sweeps):
            raise ValueError('input CSVs must use the same axis and excitation type')
        if stepped_sine:
            response = stepped_sine_response(sweeps, args.discard_cycles)
        else:
            response = welch_response(sweeps, args.nperseg)
        loop = args.loop_gain * response.gain
        margins = stability_margins(response.frequency_hz, loop, response.coherence, args.min_coherence)
        summary = dict(axis=axis, method='stepped_sine' if stepped_sine else 'welch',
                       input_column=args.input_column, output_column=args.output_column,
                       input_files=[str(path) for path in args.csvs], loop_gain=args.loop_gain,
                       min_coherence=args.min_coherence, nperseg=None if stepped_sine else args.nperseg,
                       discard_cycles=args.discard_cycles if stepped_sine else None, **margins)
        outputs = [(args.output_dir / name).resolve() for name in ('bode.png', 'nyquist.png', 'frf.csv', 'margins.json')]
        if any(path.resolve() in outputs for path in args.csvs):
            raise ValueError('output files would overwrite an input CSV')
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_plots(args.output_dir, axis, response, loop, args.min_coherence)
        with (args.output_dir / 'frf.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(('frequency_hz', 'omega_rad_s', 'G_real', 'G_imag', 'coherence', 'averages'))
            for f, g, coherence, count in zip(response.frequency_hz, response.gain, response.coherence, response.averages):
                writer.writerow((f, 2 * math.pi * f, g.real, g.imag, coherence, count))
        report = json.dumps(summary, indent=2, allow_nan=False)
        (args.output_dir / 'margins.json').write_text(report + '\n', encoding='utf-8')
    except ImportError as exc:
        parser.error(f'{exc}. Install the analysis dependencies with python -m pip install .[sysid]')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
