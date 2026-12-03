from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from tools import stage_backlash_inertia as inertia
from tools.stage_backlash_inertia import INTERNAL_DT, harmonic, simulate


def test_gap_lags_on_slow_moves_and_coasts_to_other_flank_at_fast_stop() -> None:
    time = np.arange(8001) * INTERNAL_DT
    params = dict(gain=1., width_rad=.08, wn_rad_s=55., zeta=.3, viscous_per_s=7.)
    target = .2
    slow, slow_rate = simulate(params, time, np.minimum(.05 * time, target))
    fast, fast_rate = simulate(params, time, np.minimum(time, target))

    assert slow[-1] < target
    assert max(fast) > target + params['width_rad'] / 2
    assert fast[-1] > target
    assert_allclose([slow_rate[-1], fast_rate[-1]], 0., atol=1e-10)


def test_zero_gap_matches_position_driven_linear_contact_response() -> None:
    params = dict(gain=.83, width_rad=0., wn_rad_s=12., zeta=.45, viscous_per_s=2., delay_s=.013)
    wn = params['wn_rad_s']
    damping = 2 * params['zeta'] * wn
    for frequency in (.4, 1., 2.2):
        s = 2j * np.pi * frequency
        expected = (params['gain'] * np.exp(-s * params['delay_s']) * (wn**2 + damping * s)
                    / (s**2 + (damping + params['viscous_per_s']) * s + wn**2))
        assert_allclose(harmonic(params, frequency, .12), expected, atol=3e-4)


def test_coulomb_impulse_holds_stage_until_spring_torque_breaks_away() -> None:
    time = np.arange(1001) * INTERNAL_DT
    params = dict(gain=1., width_rad=.08, wn_rad_s=10., zeta=0., coulomb_rad_s2=2.)
    held, rate = simulate(params, time, np.minimum(.1 * time, .055))
    moving, _ = simulate(params, time, np.minimum(.1 * time, .09))
    assert_allclose(held, 0.)
    assert_allclose(rate, 0.)
    assert moving[-1] > 0.


def test_centered_subgap_harmonic_is_exactly_zero() -> None:
    params = dict(gain=1., width_rad=.12, wn_rad_s=20., zeta=.3)
    assert harmonic(params, 1., .05) == 0j


def test_compiled_integrator_matches_python_with_contact_friction_and_delay(monkeypatch) -> None:
    if inertia._native_integrator() is None:
        pytest.skip('no usable C compiler or cached stage library')
    rng = np.random.default_rng(401)
    time = .025 + np.arange(5301) * INTERNAL_DT
    for width in (0., .04, .14):
        for coulomb in (0., rng.uniform(.1, 8.)):
            for delay in (0., rng.uniform(.005, .15)):
                motor = .18 * np.sin(time * rng.uniform(3., 30.)) + .05 * np.cos(time * 17)
                params = dict(gain=rng.uniform(.45, 1.5), width_rad=width, wn_rad_s=rng.uniform(3., 75.),
                              zeta=rng.uniform(0., 1.5), viscous_per_s=rng.uniform(0., 35.),
                              coulomb_rad_s2=coulomb, delay_s=delay)
                initial = rng.uniform(-1., 1.)
                compiled = simulate(params, time, motor, initial)
                with monkeypatch.context() as patch:
                    patch.setattr(inertia, '_native_integrator', lambda: None)
                    reference = simulate(params, time, motor, initial)
                assert_allclose(compiled[0], reference[0], rtol=0, atol=1e-12)
                assert_allclose(compiled[1], reference[1], rtol=0, atol=1e-12)
