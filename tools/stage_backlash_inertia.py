"""Offline simulation of a position-driven stage with compliant backlash."""
from __future__ import annotations

import math

import numpy as np


INTERNAL_DT = .001


def _contact(p0, p1, stiffness, damping):
    """Average contact contribution along the predicted relative-position step."""
    if p0 <= 0 and p1 <= 0:
        return 0., 0.
    if p0 >= 0 and p1 >= 0:
        fraction, penetration = 1., (p0 + p1) / 2
    else:
        depth = max(p0, p1)
        fraction, penetration = depth / abs(p1 - p0), depth / 2
    return fraction * stiffness * penetration, fraction * damping


def _integrate(motor, dt, width, wn, zeta, viscous, coulomb, initial_fraction):
    """Motor position is in stage coordinates and stage starts at rest."""
    angle, rate = [0.] * len(motor), [0.] * len(motor)
    half, stiffness, damping = width / 2, wn**2, 2 * wn * zeta
    pos, vel = motor[0] + half * initial_fraction, 0.
    angle[0] = pos
    previous = motor[0]
    for i in range(1, len(motor)):
        current = motor[i]
        motor_rate = (current - previous) / dt
        rel0, rel1 = previous - pos, current - (pos + dt * vel)
        if width == 0:
            spring, contact_drag = stiffness * (rel0 + rel1) / 2, damping
        else:
            push, positive = _contact(rel0 - half, rel1 - half, stiffness, damping)
            pull, negative = _contact(-rel0 - half, -rel1 - half, stiffness, damping)
            spring, contact_drag = push - pull, positive + negative
        # Midpoint viscous/contact damping and a Coulomb impulse capped at
        # the momentum required to stop (also gives static breakaway).
        drag = (viscous + contact_drag) * dt / 2
        momentum = vel * (1 - drag) + dt * (spring + contact_drag * motor_rate)
        new_vel = math.copysign(max(abs(momentum) - coulomb * dt, 0.), momentum) / (1 + drag)
        pos += dt * (vel + new_vel) / 2
        angle[i], rate[i] = pos, new_vel
        vel, previous = new_vel, current
    return np.asarray(angle), np.asarray(rate)


def simulate(params, time, motor, initial_fraction=0.):
    """Return angle and rate on a uniform grid of at most 1 ms.

    The input motor angle is interpolated onto this grid by the caller.
    ``initial_fraction`` is the starting stage displacement from gap centre
    divided by half-width. The angle origin absorbs the static gap offset.
    """
    time, motor = np.asarray(time, dtype=float), np.asarray(motor, dtype=float)
    if time.ndim != 1 or time.shape != motor.shape or len(time) < 2:
        raise ValueError('stage simulation requires paired time and motor samples')
    dt = (time[-1] - time[0]) / (len(time) - 1)
    if (dt <= 0 or dt > INTERNAL_DT * (1 + 1e-9)
            or not np.allclose(np.diff(time), dt, rtol=1e-9, atol=1e-12)):
        raise ValueError('stage simulation requires a uniform grid of at most 1 ms')
    delay = params.get('delay_s', 0.)
    if delay:
        motor = np.interp(time - delay, time, motor)
    return _integrate((params['gain'] * motor).tolist(), dt, params['width_rad'],
                      params['wn_rad_s'], params['zeta'], params.get('viscous_per_s', 0.),
                      params.get('coulomb_rad_s2', 0.), initial_fraction)


def sample_rate(params, time, motor, sample_times, initial_fraction=0.):
    _, rate = simulate(params, time, motor, initial_fraction)
    return np.interp(sample_times, time, rate)


def harmonic(params, frequency, amplitude):
    """Stage/motor angle first harmonic after periodic drive from gap centre."""
    if amplitude <= 0 or frequency <= 0:
        raise ValueError('frequency and amplitude must be positive')
    if 2 * params['gain'] * amplitude <= params['width_rad']:
        # A stage at the neutral angle can stay entirely in the clearance.
        return 0j
    samples = 4 * math.ceil(1 / (4 * frequency * INTERNAL_DT))
    # Four cycles plus enough physical time for the contact mode to decay.
    # Use the last two complete cycles to reduce the effect of stick-slip.
    burn = max(4, math.ceil(5 * frequency))
    time = np.arange((burn + 2) * samples + 1) / (frequency * samples)
    phase = 2 * np.pi * frequency * time
    motor = amplitude * np.cos(phase)
    angle, _ = simulate(params, time, motor)
    last = slice(-2 * samples - 1, -1)
    steady = angle[last] - np.mean(angle[last])
    return 2 * np.mean(steady * np.exp(-1j * phase[last])) / amplitude
