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
