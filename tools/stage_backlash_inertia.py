"""Offline simulation of a position-driven stage with compliant backlash."""
from __future__ import annotations

import ctypes
import hashlib
import logging
import math
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from functools import cache, lru_cache
from pathlib import Path

import numpy as np


INTERNAL_DT = .001
LOG = logging.getLogger(__name__)


def _build_native(source, library):
    windows = sys.platform == 'win32'
    names = ('gcc', 'clang', 'cl') if windows else ('cc', 'gcc', 'clang')
    if compiler := os.environ.get('CC'):
        names = (compiler,)
    for name in names:
        compiler = shutil.which(name)
        if compiler is None:
            continue
        with tempfile.TemporaryDirectory(dir=library.parent) as directory:
            output = Path(directory) / library.name
            if Path(compiler).stem.lower() == 'cl':
                command = [compiler, '/nologo', '/LD', '/O2', '/fp:strict', str(source), f'/Fe:{output}']
            else:
                shared = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
                command = [compiler, shared, '-O3', '-std=c99', '-ffp-contract=off']
                command += [str(source), '-o', str(output)]
                if not windows:
                    command += ['-fPIC', '-lm']
            try:
                subprocess.run(command, cwd=directory, check=True, capture_output=True, timeout=60)
            except (OSError, subprocess.SubprocessError):
                continue
            # Publish a complete binary. Other processes may have populated
            # the cache while this process was compiling.
            try:
                if not library.exists():
                    output.replace(library)
            except OSError:
                if not library.exists():
                    raise
            return
    raise OSError('no usable C compiler')


@cache
def _native_integrator():
    source = Path(__file__).resolve().with_suffix('.c')
    if sys.platform == 'win32':
        default_cache = Path.home() / 'AppData' / 'Local'
        cache_root = Path(os.environ.get('LOCALAPPDATA') or default_cache)
        suffix = '.dll'
    else:
        cache_root = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
        suffix = '.dylib' if sys.platform == 'darwin' else '.so'
    directory = (cache_root / 'idcs' / 'stage-sim').resolve()
    try:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
        library = directory / f'stage-{sysconfig.get_platform()}-{digest}{suffix}'
        if not library.is_file():
            directory.mkdir(parents=True, exist_ok=True)
            _build_native(source, library)
        function = ctypes.CDLL(str(library)).stage_integrate
    except (OSError, AttributeError) as exc:
        LOG.info('Stage integrator: Python reference (%s)', exc)
        return None
    vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=('C_CONTIGUOUS', 'ALIGNED'))
    indices = np.ctypeslib.ndpointer(dtype=np.uintp, ndim=1, flags=('C_CONTIGUOUS', 'ALIGNED'))
    function.argtypes = [vector, ctypes.c_size_t, *([ctypes.c_double] * 8), indices,
                         vector, vector, ctypes.c_size_t, vector, vector]
    function.restype = None
    LOG.info('Stage integrator: compiled C')
    return function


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


def _integrate_python(motor, dt, width, wn, zeta, viscous, coulomb, initial_fraction, log_ratio=0., a_load=0.,
                      resets=None):
    """Motor position is in stage coordinates. Optional resets carry displacement and rate."""
    angle, rate = [0.] * len(motor), [0.] * len(motor)
    half, stiffness, damping = width / 2, wn**2, 2 * wn * zeta
    # wn is the geometric mean of the two contact frequencies. Preserve
    # the damping ratio on each flank at its own frequency.
    scale = math.exp(log_ratio / 4)
    positive_stiffness, negative_stiffness = stiffness * scale**2, stiffness / scale**2
    positive_damping, negative_damping = damping * scale, damping / scale
    starts, displacements, rates = resets if resets is not None else ((0,), (half * initial_fraction,), (0.,))
    next_reset = iter(zip(starts, displacements, rates))
    start, displacement, initial_rate = next(next_reset)
    for i, current in enumerate(motor):
        if i == start:
            pos, vel, previous = current + displacement, initial_rate, current
            angle[i], rate[i] = pos, vel
            start, displacement, initial_rate = next(next_reset, (-1, 0., 0.))
            continue
        motor_rate = (current - previous) / dt
        rel0, rel1 = previous - pos, current - (pos + dt * vel)
        if width == 0 and log_ratio == 0:
            spring, contact_drag = stiffness * (rel0 + rel1) / 2, damping
        else:
            push, positive = _contact(rel0 - half, rel1 - half, positive_stiffness, positive_damping)
            pull, negative = _contact(-rel0 - half, -rel1 - half, negative_stiffness, negative_damping)
            spring, contact_drag = push - pull, positive + negative
        # Midpoint viscous/contact damping and a Coulomb impulse capped at
        # the momentum required to stop (also gives static breakaway).
        drag = (viscous + contact_drag) * dt / 2
        momentum = vel * (1 - drag) + dt * (spring + contact_drag * motor_rate + a_load)
        new_vel = math.copysign(max(abs(momentum) - coulomb * dt, 0.), momentum) / (1 + drag)
        pos += dt * (vel + new_vel) / 2
        angle[i], rate[i] = pos, new_vel
        vel, previous = new_vel, current
    return np.asarray(angle), np.asarray(rate)


def _integrate(motor, dt, width, wn, zeta, viscous, coulomb, initial_fraction, log_ratio=0., a_load=0.,
               resets=None):
    native = _native_integrator()
    if native is None:
        return _integrate_python(motor.tolist(), dt, width, wn, zeta, viscous, coulomb,
                                 initial_fraction, log_ratio, a_load, resets)
    starts, displacements, rates = resets if resets is not None else ((0,), (width / 2 * initial_fraction,), (0.,))
    angle, rate = np.empty_like(motor), np.empty_like(motor)
    native(motor, len(motor), dt, width, wn**2, 2 * wn * zeta, viscous, coulomb, log_ratio, a_load,
           np.asarray(starts, dtype=np.uintp), np.asarray(displacements, dtype=float),
           np.asarray(rates, dtype=float), len(starts), angle, rate)
    return angle, rate


def _uniform_drive(time, motor):
    time, motor = np.asarray(time, dtype=float), np.asarray(motor, dtype=float)
    if time.ndim != 1 or time.shape != motor.shape or len(time) < 2:
        raise ValueError('stage simulation requires paired time and motor samples')
    dt = (time[-1] - time[0]) / (len(time) - 1)
    if (dt <= 0 or dt > INTERNAL_DT * (1 + 1e-9)
            or not np.allclose(np.diff(time), dt, rtol=1e-9, atol=1e-12)):
        raise ValueError('stage simulation requires a uniform grid of at most 1 ms')
    return time, motor, dt


def _delayed_drive(time, motor, delay):
    return np.interp(time - delay, time, motor) if delay else motor


def _simulate_on_grid(params, dt, motor, initial_fraction, resets=None):
    return _integrate(params['gain'] * motor, dt, params['width_rad'],
                      params['wn_rad_s'], params['zeta'], params.get('viscous_per_s', 0.),
                      params.get('coulomb_rad_s2', 0.), initial_fraction,
                      params.get('log_stiffness_ratio', 0.), params.get('a_load_rad_s2', 0.), resets)


def simulate(params, time, motor, initial_fraction=0.):
    """Return angle and rate on a uniform grid of at most 1 ms.

    The input motor angle is interpolated onto this grid by the caller.
    ``initial_fraction`` is the starting stage displacement from gap centre
    divided by half-width. The angle origin absorbs the static gap offset.
    """
    time, motor, dt = _uniform_drive(time, motor)
    drive = _delayed_drive(time, motor, params.get('delay_s', 0.))
    return _simulate_on_grid(params, dt, drive, initial_fraction)


def sample_rate(params, time, motor, sample_times, initial_fraction=0.):
    _, rate = simulate(params, time, motor, initial_fraction)
    return np.interp(sample_times, time, rate)


def rate_sampler(time, motor, sample_times):
    """Prepare a fixed recording for repeated residual evaluations in one fit."""
    time, motor, dt = _uniform_drive(time, motor)

    @lru_cache(maxsize=3)
    def delayed(delay):
        # The Jacobian usually reuses the centre delay and perturbs it twice.
        return _delayed_drive(time, motor, delay)

    def sample(params, initial_fraction):
        _, rate = _simulate_on_grid(params, dt, delayed(params.get('delay_s', 0.)), initial_fraction)
        return np.interp(sample_times, time, rate)

    return sample


def harmonic(params, frequency, amplitude):
    """Stage/motor angle first harmonic after periodic drive from gap centre."""
    if amplitude <= 0 or frequency <= 0:
        raise ValueError('frequency and amplitude must be positive')
    if not params.get('a_load_rad_s2', 0.) and 2 * params['gain'] * amplitude <= params['width_rad']:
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
