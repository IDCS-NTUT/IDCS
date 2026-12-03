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


def test_asymmetric_stiffness_distinguishes_flanks_and_reflects_with_drive() -> None:
    time = np.arange(1601) * INTERNAL_DT
    motor = np.minimum(.25 * time, .18)
    params = dict(gain=1., width_rad=.04, wn_rad_s=21., zeta=.3, coulomb_rad_s2=1.,
                  log_stiffness_ratio=np.log(4.))
    forward, forward_rate = simulate(params, time, motor, .3)
    backward, _ = simulate(params, time, -motor, -.3)
    reflected, reflected_rate = simulate(dict(params, log_stiffness_ratio=-np.log(4.)),
                                         time, -motor, -.3)
    assert forward[-1] > -backward[-1]
    assert_allclose(forward, -reflected, rtol=0, atol=2e-12)
    assert_allclose(forward_rate, -reflected_rate, rtol=0, atol=2e-12)


def test_zero_log_ratio_retains_symmetric_response() -> None:
    time = np.arange(1601) * INTERNAL_DT
    motor = .13 * np.sin(13. * time)
    for width in (0., .07):
        params = dict(gain=.85, width_rad=width, wn_rad_s=21., zeta=.3, viscous_per_s=1.)
        original = simulate(params, time, motor, -.2)
        explicit = simulate(dict(params, log_stiffness_ratio=0.), time, motor, -.2)
        assert_allclose(original, explicit, rtol=0, atol=0)


def test_zero_load_preserves_the_unloaded_model() -> None:
    time = np.arange(3001) * INTERNAL_DT
    motor = .12 * np.sin(4. * time)
    params = dict(gain=.9, width_rad=.08, wn_rad_s=19., zeta=.4, coulomb_rad_s2=1.)
    explicit = dict(params, a_load_rad_s2=0.)
    assert_allclose(simulate(explicit, time, motor, -.3), simulate(params, time, motor, -.3), atol=0., rtol=0.)
    assert harmonic(explicit, .4, .025) == harmonic(params, .4, .025) == 0j


def test_load_maintains_contact_through_a_slow_reversal() -> None:
    time = np.arange(13001) * INTERNAL_DT
    motor = np.interp(time, [0., 2., 6., 7., 11., 13.], [0., 0., .2, .2, 0., 0.])
    params = dict(gain=1., width_rad=.08, wn_rad_s=20., zeta=.5, coulomb_rad_s2=1.)
    unloaded, _ = simulate(params, time, motor)
    loaded = dict(params, a_load_rad_s2=-2.)
    angle, rate = simulate(loaded, time, motor)
    reflected, _ = simulate(dict(loaded, a_load_rad_s2=2.), time, -motor)
    half = params['width_rad'] / 2
    assert np.all(angle[time >= 2.] < motor[time >= 2.] - half)
    assert unloaded[-1] > motor[-1] + half
    assert abs(angle[7000] - angle[2000] - .2) < .01
    assert_allclose(reflected, -angle, atol=1e-12)
    assert_allclose(rate[-1], 0., atol=1e-10)
    assert abs(harmonic(loaded, .4, .02)) > .5


def test_compiled_integrator_matches_python_with_contact_friction_and_delay(monkeypatch) -> None:
    if inertia._native_integrator() is None:
        pytest.skip('no usable C compiler or cached stage library')
    rng = np.random.default_rng(401)
    for ratio in (0., np.log(.3), np.log(3.)):
        _check_integrator_parity(monkeypatch, rng, ratio)


def _check_integrator_parity(monkeypatch, rng, ratio):
    time = .025 + np.arange(5301) * INTERNAL_DT
    for width in (0., .04, .14):
        for coulomb in (0., rng.uniform(.1, 8.)):
            for delay in (0., rng.uniform(.005, .15)):
                motor = .18 * np.sin(time * rng.uniform(3., 30.)) + .05 * np.cos(time * 17)
                params = dict(gain=rng.uniform(.45, 1.5), width_rad=width, wn_rad_s=rng.uniform(3., 75.),
                              zeta=rng.uniform(0., 1.5), viscous_per_s=rng.uniform(0., 35.),
                              coulomb_rad_s2=coulomb, delay_s=delay, log_stiffness_ratio=ratio,
                              a_load_rad_s2=rng.uniform(-4., 4.))
                initial = rng.uniform(-1., 1.)
                compiled = simulate(params, time, motor, initial)
                with monkeypatch.context() as patch:
                    patch.setattr(inertia, '_native_integrator', lambda: None)
                    reference = simulate(params, time, motor, initial)
                assert_allclose(compiled[0], reference[0], rtol=0, atol=1e-12)
                assert_allclose(compiled[1], reference[1], rtol=0, atol=1e-12)
