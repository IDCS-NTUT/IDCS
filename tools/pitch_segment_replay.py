"""Independent pitch segment replays with measured or centred contact state."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import signal

from tools import stage_backlash_inertia as inertia


ANGLE_SCALE_S = .25


def gap_displacement(stage, encoder, gain, offset):
    """Stage position relative to the motor-side gap centre, in stage radians."""
    return stage - gain * encoder - offset


def segment_sampler(run, drive_time=None, drive_angle=None):
    """Prepare angle/rate samples for repeated fits on the fixed segment starts."""
    observed_time, observed_angle = run.inertia_grid, run.inertia_drive
    if drive_time is None:
        drive_time, drive_angle = observed_time, observed_angle
    dt = inertia.INTERNAL_DT
    starts = np.r_[0, np.flatnonzero(np.diff(run.blocks)) + 1]
    parts = [slice(lo, hi) for lo, hi in zip(starts, np.r_[starts[1:], len(run.time)])]
    grids = [run.time[part.start] + dt * np.arange(
        int(np.ceil((run.time[part.stop - 1] - run.time[part.start]) / dt)) + 1) for part in parts]
    grid = np.concatenate(grids)
    resets = np.r_[0, np.cumsum([len(values) for values in grids[:-1]])].astype(np.uintp)
    origins = np.repeat(np.arange(len(parts)), [part.stop - part.start for part in parts])
    initial_rate = run.fused_rate[starts]
    initial_angle = run.fused_angle[starts]
    # Cache each IMU sample's two bracketing integration samples. With
    # independent grids, the right endpoint must stay in the same segment.
    sample_indices = [np.interp(run.time[part], g, np.arange(len(g))) for part, g in zip(parts, grids)]
    left = np.concatenate([start + index.astype(int) for start, index in zip(resets.astype(int), sample_indices)])
    right = np.minimum(left + 1, (resets + np.array([len(g) - 1 for g in grids]))[origins]).astype(int)
    sample_weight = np.concatenate([index % 1 for index in sample_indices])

    @lru_cache(maxsize=3)
    def delayed(delay):
        motor = np.interp(grid - delay, drive_time, drive_angle)
        measured = np.interp(grid[resets] - delay, observed_time, observed_angle) + run.encoder_origin
        return motor, measured

    def sample(params, informed):
        motor, encoder = delayed(params.get('delay_s', 0.))
        gain = params['gain']
        rate0 = initial_rate if informed else np.zeros_like(initial_rate)
        if params.get('contact'):
            displacement = (gap_displacement(initial_angle, encoder, gain, params['gap_offset_rad'])
                            if informed else np.zeros_like(initial_angle))
            angle, rate = inertia._simulate_on_grid(params, dt, motor, 0., (resets, displacement, rate0))
        else:
            # The first-order rate model has no gap. Its dynamic state is rate.
            b, a = signal.bilinear([1.], [params['tau_s'], 1.], fs=1 / dt)
            rates = []
            for i, drive in enumerate(np.split(motor, resets[1:])):
                input_rate = np.gradient(drive, dt) * gain if len(drive) > 1 else np.zeros(1)
                filtered, _ = signal.lfilter(b, a, input_rate, zi=[rate0[i] - b[0] * input_rate[0]])
                rates.append(filtered)
            rate = np.concatenate(rates)
            angle = np.concatenate([np.r_[0., np.cumsum(.5 * dt * (r[1:] + r[:-1]))] for r in rates])
        sampled = [x[left] + sample_weight * (x[right] - x[left]) for x in (angle, rate)]
        relative = sampled[0] - sampled[0][starts][origins]
        return relative, sampled[1]

    return sample, run.fused_angle - initial_angle[origins]
