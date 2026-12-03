from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose

from tools import pitch_imu_fusion as fusion
from tools.analyze_sysid_nyquist import Sweep
from tools.run_sysid_study_analysis import describing_points
from tools.pitch_segment_replay import gap_displacement, segment_sampler


def gravity(angle):
    return np.column_stack((-np.sin(angle), np.cos(angle)))


def test_pitch_filter_rejects_gyro_bias_during_pure_rotation():
    time = np.arange(0., 30., .02)
    angle = .4 + .45 * np.sin(.6 * time)
    rate = .27 * np.cos(.6 * time)
    estimated, gyro = fusion.estimate(time, rate + .08, gravity(angle), fusion.Calibration(tau_s=.5))
    assert_allclose(estimated[-200:], angle[-200:], atol=1e-3)
    assert_allclose(gyro[-200:], rate[-200:], atol=2e-3)


def test_stationary_pitch_has_no_drift():
    time = np.linspace(0., 300., 15001)
    angle = np.full_like(time, .43)
    estimated, rate = fusion.estimate(time, np.zeros_like(time), gravity(angle), fusion.Calibration())
    assert_allclose(estimated, angle, atol=1e-14)
    assert_allclose(rate, 0., atol=1e-14)


def test_forward_pitch_state_is_independent_of_later_samples():
    time = np.arange(100) * .02
    rate = .2 + time * .01
    angle = .1 + .2 * time + .005 * time**2
    full = fusion.estimate(time, rate, gravity(angle), fusion.Calibration())
    prefix = fusion.estimate(time[:43], rate[:43], gravity(angle[:43]), fusion.Calibration())
    assert_allclose(np.asarray(full)[:, :43], prefix, atol=1e-14)


def test_measured_gap_uses_gain_offset_and_keeps_flank_penetration():
    t = np.arange(21) * .001
    gain, offset = .8, .04
    encoder = np.full_like(t, .1)
    stage = np.where(t < .01, .43, .48)
    rate = np.where(t < .01, .12, -.06)
    run = SimpleNamespace(inertia_grid=t, inertia_drive=encoder, time=t, blocks=(t >= .01).astype(int),
                          encoder_origin=.35, fused_angle=stage, fused_rate=rate)
    # The signed displacement preserves spring penetration outside ±10 mrad.
    assert_allclose(gap_displacement(stage[[0, 10]], encoder[[0, 10]] + run.encoder_origin, gain, offset),
                    [.03, .08])
    params = dict(gain=gain, gap_offset_rad=offset, contact=True, width_rad=.02, wn_rad_s=15., zeta=.25)
    replay, _ = segment_sampler(run)
    pure_angle, pure_rate = replay(params, False)
    observed_angle, observed_rate = replay(params, True)
    assert_allclose((pure_angle, pure_rate), 0.)
    assert_allclose(observed_angle[[0, 10]], 0.)
    assert_allclose(observed_rate[[0, 10]], [.12, -.06])
    assert observed_rate[1] < observed_rate[0]
    assert observed_rate[11] < observed_rate[10]
    # F5 can have a different absolute prediction at the boundary. Its
    # relative drive starts with the same measured encoder contact state.
    chained, _ = segment_sampler(run, t, encoder + .35)
    assert_allclose(chained(params, True), (observed_angle, observed_rate), atol=1e-14)


def test_fused_angle_and_gyro_rate_give_the_same_sine_phasor():
    time = np.arange(501) * .01
    phase = 2 * np.pi * time
    command = .06 * np.sin(phase)
    encoder = .05 * np.sin(phase)
    motor = Sweep('pitch', time, time, command, encoder, [(1., 0., slice(0, len(time)))], True)
    angle = replace(motor, y=.04 * np.cos(phase))
    rate = replace(motor, y=-.04 * 2 * np.pi * np.sin(phase))
    fused = describing_points([(motor, angle, .001)], 1, stage_angle=True)[1.]
    gyro = describing_points([(motor, rate, .001)], 1)[1.]
    assert_allclose(fused.gain, gyro.gain, atol=1e-14)
    assert_allclose(fused.gain, .8j, atol=1e-14)
