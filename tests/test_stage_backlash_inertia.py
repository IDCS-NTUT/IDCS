from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose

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
