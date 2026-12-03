from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from tools import fit_stage_plant_models as model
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


def test_parallel_cv_and_bootstrap_match_serial() -> None:
    structure = model.ContactStructure(delay=True, fixed=(('wn_rad_s', 22.), ('zeta', .4)))
    grid = np.arange(801) * model.inertia.INTERNAL_DT
    time = grid[::5]
    runs = []
    for i in range(2):
        run = SimpleNamespace(name=f'run-{i}', inertia_grid=grid,
                              inertia_drive=.15 * np.sin((20 + i) * grid), time=time,
                              blocks=np.arange(len(time)) // 16)
        params = dict(structure.fixed, contact=True, gain=.85, width_rad=.04, delay_s=.012)
        predicted = model.predict_rate(run, params)
        sample = model.inertia.rate_sampler(run.inertia_grid, run.inertia_drive, run.time)
        assert_array_equal(sample(params, 0.), predicted)
        assert_array_equal(sample(params, 0.), predicted)
        run.rate = predicted + .02 * np.sin((8 + i) * time)
        runs.append(run)
    values = np.array([.045, .9, .015, 0., 0.])
    serial = model.bootstrap_intervals(runs, structure, values, count=8)
    serial_cv = model.cv_score(runs, structure)
    with model._fit_pool(runs, 2) as pool:
        assert model.bootstrap_intervals(runs, structure, values, count=8, pool=pool) == serial
        assert model.cv_score(runs, structure, pool=pool) == serial_cv



def test_equal_flank_stiffness_inside_interval_is_weak() -> None:
    structure = model.ContactStructure(asymmetric=True)
    assert 'log_stiffness_ratio' not in model.ContactStructure().names
    assert structure.names[-1] == 'log_stiffness_ratio'
    assert 'log_stiffness_ratio' in model.contact_identifiability(
        {'log_stiffness_ratio': (-.2, .7)}, (.2, 4.))
    assert model.contact_identifiability({'log_stiffness_ratio': (.4, .7)}, (.2, 4.)) == {}


def test_pitch_ramp_loss_uses_settled_displacement_and_independent_tilt_origin() -> None:
    time = np.linspace(0, 2, 201)
    motor = np.interp(time, [0., .8, 1., 1.8, 2.], [0., .2, .2, 0., 0.])
    gyro = np.interp(time, [0., .8, 1., 1.8, 2.], [0., .18, .18, .04, .04])
    encoder = np.interp(time, [0., .8, 1., 1.8, 2.], [0., .17, .17, .06, .06])
    command_motor = .9 * motor
    command = np.interp(time, [0., .8, 1., 1.8, 2.], [0., .16, .16, .04, .04])
    run = SimpleNamespace(name='pitch-ramp-test', time=time,
                          steps=((0., 1., .2), (1., 2., -.2)), tilt=.35 + gyro)
    result, _ = model.pitch_ramp_validation(run, (motor, command_motor, gyro, encoder, command), [])
    first, second = result['strokes']
    assert first['reversal'] is None and first['tilt_loss_rad'] is None
    assert second['reversal']
    assert_allclose([second['gyro_loss_rad'], second['tilt_loss_rad'],
                     second['encoder_model_loss_rad'], second['command_model_loss_rad']],
                    [.06, .06, .09, .06])
    assert_allclose(result['rest_angle_scores']['gyro']['rmse'], 0., atol=1e-12)
