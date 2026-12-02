from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose

from tools.fit_stage_plant_models import (
    DT, angle_from_rate, linear_stage, play_fundamental, play_position, stage_filter, yaw_evidence_band,
)


def test_play_position_holds_until_width_is_taken_up() -> None:
    motor = np.array([0., .1, .2, .3, .25, .2, .1, 0., .1, .3])
    assert_allclose(play_position(motor, .2), [0., 0., .1, .2, .2, .2, .2, .1, .1, .2])


def test_vector_play_matches_sequential_projection_with_nonzero_preload() -> None:
    motor = np.random.default_rng(3).normal(0., .08, size=750).cumsum()
    width = .14
    preload = motor[0] - width / 2
    sequential = []
    state = preload
    for position in motor:
        state = np.clip(state, position - width / 2, position + width / 2)
        sequential.append(state)
    assert_allclose(play_position(motor, width, initial=preload), sequential, atol=1e-12)


def test_describing_function_matches_steady_periodic_play() -> None:
    width = .13
    assert_allclose(play_fundamental(np.array([0., .04, .065, np.inf]), width), [0, 0, 0, 1])
    phase = np.linspace(0, 6 * np.pi, 12000, endpoint=False)
    for amplitude in (.075, .13, .25):
        output = play_position(amplitude * np.cos(phase), width)[-4000:]
        harmonic = np.mean(2 * output * np.exp(-1j * phase[-4000:])) / amplitude
        assert_allclose(harmonic, play_fundamental(amplitude, width), atol=2e-6)


def test_stage_time_filter_has_expected_gain_phase_and_angle() -> None:
    f = 1.
    time = np.arange(0, 8, DT)
    phase = 2 * np.pi * f * time
    theta = np.sin(phase) / (2 * np.pi * f)
    for params in ({'gain': .83, 'tau_s': .07, 'delay_s': .015},
                   {'gain': .83, 'wn_rad_s': 12., 'zeta': .7, 'delay_s': .015}):
        output = stage_filter(params, time, theta)
        keep = time >= 4
        phasor = np.mean(2 * output[keep] * np.exp(-1j * phase[keep]))
        assert_allclose(phasor, linear_stage(params, f), atol=3e-4)
    assert_allclose(angle_from_rate(time, np.ones(len(time))), time)



def test_yaw_margin_evidence_uses_measured_motor_amplitude() -> None:
    points = [
        dict(frequency_hz=.2, motor_amplitude_rad=.125, resolved=True),
        dict(frequency_hz=.7, motor_amplitude_rad=.123, resolved=True),
        dict(frequency_hz=1.0, motor_amplitude_rad=.120, resolved=False),
    ]
    assert yaw_evidence_band(.12, points) == (.2, .7)
    assert yaw_evidence_band(.25, points) is None
    assert yaw_evidence_band(None, points) is None
