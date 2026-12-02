"""Yaw lost-motion model, take-up and IMU width estimate (jetson.motion.backlash, bench 2026-11-25)."""
import math
import pytest
from jetson.motion.backlash import YawBacklash


def test_disabled_by_default_width_zero():
    b = YawBacklash(0.0)
    assert not b.enabled and b.stage(0.3) == 0.3 and b.rate(0.1, 0.3, 1.0) == 0.1


def test_play_operator_stage_stays_until_the_gap_is_crossed():
    b = YawBacklash(0.10)
    assert b.stage(0.0) == 0.0                      # centred at start
    assert b.stage(0.04) == 0.0                     # inside the gap
    assert b.stage(0.20) == pytest.approx(0.15)     # follows at motor - w/2
    assert b.stage(0.15) == pytest.approx(0.15)     # reversal: stage stays
    assert b.stage(0.06) == pytest.approx(0.11)     # gap crossed (0.1 back): follows at motor + w/2


def test_takeup_runs_fast_against_the_gap_then_hands_back_the_controller_rate():
    b = YawBacklash(0.10, takeup_rate_rad_s=0.4)
    b.stage(0.0); b.stage(0.20)                     # gap rests on the + side (stage 0.15)
    assert b.remaining(+1, 0.20) == 0.0 and b.rate(0.05, 0.20, 1.0) == 0.05     # same direction: unchanged
    assert b.remaining(-1, 0.20) == pytest.approx(0.10)
    assert b.rate(-0.05, 0.20, 1.0) == pytest.approx(-0.4)                     # capped take-up rate
    assert b.rate(-0.05, 0.11, 1.0) == pytest.approx(-0.1)                     # proportional near the end (0.01/0.1)
    assert b.rate(-0.05, 0.20, 0.3) == pytest.approx(-0.3)                     # never above the envelope
    assert b.rate(0.0, 0.20, 1.0) == 0.0                                        # a hold stays a hold


def simulate(b, true_gap, moves, dt=0.02, rate=0.1):
    """Motor sweeps per `moves` (signed travel, rest between); IMU sees the stage of a true_gap play model."""
    truth = YawBacklash(true_gap); t = 0; m = 0.0; truth.stage(m); s_prev = truth.stage(m)
    def step(r):
        nonlocal t, m, s_prev
        m += r * dt; t += int(dt * 1e9); s = truth.stage(m)
        b.observe(t, m, r, -(s - s_prev) / dt)       # stage gyro has the opposite sign (envelope yaw sign -1)
        s_prev = s
    for _ in range(30): step(0.0)
    for travel in moves:
        r = math.copysign(rate, travel)
        for _ in range(int(round(abs(travel) / (rate * dt)))): step(r)
        for _ in range(30): step(0.0)


def test_imu_estimate_converges_to_the_true_gap():
    b = YawBacklash(0.05, adapt=True)
    simulate(b, 0.11, [-0.16, 0.32, -0.16, 0.32, -0.16, 0.32, -0.16])
    assert len(b.measurements) >= 4
    assert all(m == pytest.approx(0.11, abs=0.01) for m in b.measurements)
    assert b.width == pytest.approx(0.11, abs=0.015)


def test_estimate_ignores_moves_that_never_crossed_the_gap_and_respects_adapt_off():
    b = YawBacklash(0.08, adapt=False)
    simulate(b, 0.11, [-0.05, 0.05, -0.05])          # small dithers inside the gap: no measurement
    assert b.measurements == [] and b.width == 0.08
    simulate(b, 0.11, [-0.16, 0.32])                 # measured, but adapt off keeps the width
    assert b.measurements and b.width == 0.08


def test_observe_never_raises():
    b = YawBacklash(0.1)
    b.observe(0, 0.0, 0.0, None); b.observe(10, float('nan'), 0.2, 0.1); b.observe(20, 0.1, 0.2, 'bad')


def test_a_reversal_after_a_partial_gap_crossing_is_not_measured():
    # Closed-loop dithers stop inside the gap; the next reversal would under-measure it (bench 2026-11-25).
    b = YawBacklash(0.11, adapt=True)
    simulate(b, 0.11, [-0.16, 0.05, -0.20])          # +0.05 never engages: the -0.20 move is not measured
    assert all(m == pytest.approx(0.11, abs=0.01) for m in b.measurements)
    simulate(b, 0.11, [0.30, -0.30])                 # full crossings measure normally again
    assert b.measurements and b.width == pytest.approx(0.11, abs=0.015)


def gated_rate(b, request, motor, tick, gyro, *, sample_tick=None):
    now = tick * 20_000_000
    stamp = now if sample_tick is None else sample_tick * 20_000_000
    b.stage(motor)
    return b.rate(request, motor, 1., now_ns=now, imu_sample_ns=stamp, stage_rate=gyro)


def test_imu_gated_partial_reversal_stops_on_distinct_same_direction_samples():
    b = YawBacklash(.062, imu_gate=True, adapt=False)
    gated_rate(b, .08, .15, 0, 0.)
    gated_rate(b, .08, .18, 1, .05)
    assert gated_rate(b, .08, .20, 2, .05) == .08
    assert gated_rate(b, -.08, .2, 3, 0.) == -.4
    assert gated_rate(b, -.08, .19, 4, -.03) < -.08
    assert gated_rate(b, -.08, .188, 5, -.03, sample_tick=4) < -.08
    assert gated_rate(b, -.08, .186, 6, +.04) < -.08   # opposing motion clears the streak
    assert gated_rate(b, -.08, .18, 7, -.04) < -.08
    assert gated_rate(b, -.08, .175, 8, -.04) == -.08
    assert b.remaining(-1, .175) == pytest.approx(0.)
    assert b.windup_limit is None
    assert gated_rate(b, -.08, .175, 9, 0.) == -.08   # no second boost on the loaded side


def test_full_reversal_is_boosted_beyond_legacy_width_and_tapers_before_cap():
    b = YawBacklash(.062, imu_gate=True, adapt=False)
    assert gated_rate(b, .09, 0., 0, 0.) == .4
    gated_rate(b, .09, .06, 10, .09)
    gated_rate(b, .09, .07, 11, .09)
    assert gated_rate(b, -.09, .08, 12, 0.) == -.4
    assert gated_rate(b, -.09, -.02, 13, 0.) == -.4   # already moved 100 mrad
    assert gated_rate(b, -.09, -.07, 14, 0.) == pytest.approx(-.25)  # 150 mrad
    assert gated_rate(b, -.09, -.076, 15, -.03) == pytest.approx(-.19)
    assert gated_rate(b, -.09, -.08, 16, -.03) == -.09
    assert b.windup_limit is None


def test_stale_and_missing_samples_reproduce_fixed_width_after_a_gated_reanchor():
    old = YawBacklash(.062, adapt=False)
    new = YawBacklash(.062, imu_gate=True, adapt=False, hold_rate_rad_s=.02, min_breakaway_rate_rad_s=.1)
    for tick, motor, gyro in ((0, .2, 0.), (1, .19, -.04), (2, .18, -.04)):
        gated_rate(new, -.08, motor, tick, gyro)
        old.stage(motor)
    assert gated_rate(new, -.08, .18, 2, -.04) == -.08
    for tick, gyro, stamp in ((3, None, 3), (8, -.04, 2), (9, -.04, 10)):
        assert new.stage(.18) == old.stage(.18)
        for request in (-.08, .01, 0.):
            assert gated_rate(new, request, .18, tick, gyro, sample_tick=stamp) == old.rate(request, .18, 1.)
            assert new.windup_limit is None


def test_stiction_floor_holds_noise_and_cannot_extend_the_cap_after_a_partial_dither():
    b = YawBacklash(.062, imu_gate=True, hold_rate_rad_s=.02, min_breakaway_rate_rad_s=.1,
                    takeup_rate_rad_s=.10)
    assert gated_rate(b, .02, 0., 0, 0.) == 0.
    assert gated_rate(b, .03, 0., 1, 0.) == .10
    assert b.windup_limit == (1, .175)
    assert gated_rate(b, .03, .172, 2, 0.) == pytest.approx(.03)
    assert gated_rate(b, .03, .175, 3, 0.) == 0.
    assert gated_rate(b, -.03, .17, 4, 0.) == -.10
    assert gated_rate(b, .03, .17, 5, 0.) == pytest.approx(.05)
    assert b.windup_limit == (1, .175)
    assert gated_rate(b, .03, .174, 6, .04) == .03   # floor drops on motion


def test_slope_compensated_diagnostics_separate_reversal_from_moving_travel():
    b = YawBacklash(.062, imu_gate=True, adapt=False, stage_slope=.77)
    # 150 mrad take-up then 100 mrad motor travel at a 0.77 stage ratio.
    b.observe(0, 0., 0., 0., bias_corrected=True)
    for i in range(1, 26):
        b.observe(i * 20_000_000, i * .01, .5, .5 * .77 if i > 5 else 0., bias_corrected=True)
    for i in range(26, 45):
        b.observe(i * 20_000_000, .25, 0., 0., bias_corrected=True)
    for i in range(1, 27):
        b.observe((44 + i) * 20_000_000, .26 - i * .01, -.5,
                  -.5 * .77 if i > 16 else 0., bias_corrected=True)
    for i in range(71, 90):
        b.observe(i * 20_000_000, 0., 0., 0., bias_corrected=True)
    assert b.stats()['reversal_play_mrad'] == [150.]
    assert b.width == .062
