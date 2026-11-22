import math

import pytest

from common.gimbal import pitch_level as pl
from common.gimbal.slip_monitor import (ImuMount, PitchSlipMonitor, YawSlipMonitor, imu_pitch_up_rad,
                                        imu_yaw_rate)

D = math.radians


def test_imu_pitch_matches_bench_measurement():
    # bench: encoder level at IMU tilt +3.95 deg -> stage was ~4.2 deg DOWN
    tilt = D(3.948)
    ax, az = math.sin(tilt), math.cos(tilt)
    assert imu_pitch_up_rad(ax, 0.0, az, ImuMount()) == pytest.approx(-D(3.948) / 0.94)


def test_imu_yaw_rate_projection():
    m = ImuMount()
    assert imu_yaw_rate(0.0, 1.0, 0.0, m) == pytest.approx(1.0)
    p = D(30); assert imu_yaw_rate(math.sin(p), math.cos(p), p, m) == pytest.approx(1.0)


def run_pitch(mon, samples):
    out = []
    for t, a, b, imu, g in samples:
        out += mon.update(t, a, b, imu, g)
    return out


def test_pitch_rigid_no_warning():
    mon = PitchSlipMonitor()
    s = [(i * 0.01, D(5) * math.sin(i / 50), D(5) * math.sin(i / 50) + D(0.1), None, 1.0) for i in range(500)]
    assert run_pitch(mon, s) == []


def test_pitch_a_slip_identified_by_imu():
    mon = PitchSlipMonitor()
    # load (and B, IMU) at 2 deg; A's encoder kept counting to 4 deg
    s = [(i * 0.01, D(4), D(2), D(2), 0.0) for i in range(100)]
    w = run_pitch(mon, s)
    assert [x.kind for x in w] == ['pitch_ab_disagree'] and w[0].suspect == 'pitch_a'
    assert 'coupling' in w[0].message()


def test_pitch_ab_transient_ignored_and_latched_once():
    mon = PitchSlipMonitor()
    s = [(i * 0.01, D(1.0) if i < 10 else 0.0, 0.0, None, None) for i in range(50)]
    assert run_pitch(mon, s) == []
    s = [(1 + i * 0.01, D(1.0), 0.0, None, None) for i in range(200)]
    w = run_pitch(mon, s)
    assert len(w) == 1 and w[0].suspect == 'unknown'


def test_pitch_both_encoders_slip_seen_by_imu_static_only():
    mon = PitchSlipMonitor(imu_baseline_rad=0.0)   # baseline from the levelling record
    moving = [(i * 0.01, D(3), D(3), 0.0, 0.5) for i in range(100)]
    assert run_pitch(mon, moving) == []          # accelerometer not trusted while moving
    still = [(1 + i * 0.01, D(3), D(3), 0.0, 0.0) for i in range(100)]
    w = run_pitch(mon, still)
    assert [x.kind for x in w] == ['pitch_imu_disagree']


def yaw_run(mon, enc_rate, gyro_rate, seconds=3.0, bias=0.0, dt=0.01):
    out = []; enc = 0.0
    for i in range(int(seconds / dt)):
        t = i * dt; out += mon.update(t, enc, gyro_rate + bias); enc += enc_rate * dt
    return out


def test_yaw_matching_rates_no_warning_with_bias_learned():
    mon = YawSlipMonitor()
    assert yaw_run(mon, 0.0, 0.0, seconds=20, bias=0.01) == []
    assert mon.bias_rad_s == pytest.approx(0.01, rel=0.05)
    enc = 0.0; w = []
    for i in range(300):
        w += mon.update(20 + i * 0.01, enc, 0.5 + 0.01); enc += 0.5 * 0.01
    assert w == []


def test_yaw_slip_warns_once():
    mon = YawSlipMonitor(gyro_sign=1.0)
    w = yaw_run(mon, 0.5, 0.3, seconds=5)   # encoder turns faster than the load
    assert len(w) == 1 and w[0].kind == 'yaw_gyro_disagree'


def test_yaw_small_moves_not_judged():
    assert yaw_run(YawSlipMonitor(), 0.02, 0.0, seconds=5) == []


def test_level_plan_signs_and_limits():
    mv = pl.plan_level_move(-D(4.2))        # stage 4.2 deg down -> move up -> A counts negative
    assert mv.up_rad == pytest.approx(D(4.2)) and mv.delta_a < 0 and mv.delta_b == -mv.delta_a
    assert abs(mv.delta_a) == round(D(4.2) / pl.RAD_PER_COUNT)
    assert pl.plan_level_move(D(0.1)) is None
    with pytest.raises(ValueError): pl.plan_level_move(D(25))
    with pytest.raises(ValueError): pl.plan_level_move(0.0, roll_rad=D(10))
    with pytest.raises(ValueError): pl.plan_level_move(float('nan'))
    assert pl.null_move_ok(11) and not pl.null_move_ok(72)
    assert pl.mirror_ok(-188, 182) and not pl.mirror_ok(-188, 120)


def test_pitch_baseline_learned_then_drift_detected():
    mon = PitchSlipMonitor()
    still = [(i * 0.01, D(1), D(1), D(1.4), 0.0) for i in range(50)]   # IMU 0.4 deg off: mount, not slip
    assert run_pitch(mon, still) == [] and mon.imu_baseline_rad == pytest.approx(D(0.4))
    slipped = [(1 + i * 0.01, D(4), D(4), D(1.4), 0.0) for i in range(60)]   # both encoders moved, load did not
    assert [w.kind for w in run_pitch(mon, slipped)] == ['pitch_imu_disagree']


def test_yaw_sign_learned_then_judged():
    mon = YawSlipMonitor()
    assert yaw_run(mon, 0.5, -0.5, seconds=3) == [] and mon.gyro_sign == -1.0
    enc = 3 * 0.5; w = []
    for i in range(300):
        w += mon.update(3 + i * 0.01, enc, -0.25); enc += 0.5 * 0.01
    assert [x.kind for x in w] == ['yaw_gyro_disagree']


def test_yaw_sign_not_learned_from_inconsistent_window():
    mon = YawSlipMonitor()
    assert yaw_run(mon, 0.5, 0.1, seconds=3) == [] and mon.gyro_sign is None


def test_status_bar_shows_latest_slip():
    from rpi.display.status import SystemStatus
    s = SystemStatus()
    hil = dict(capable=True, actual_backend='real', state='HIL ACTIVE',
               slip_warnings=['pitch_ab_disagree: 0.66 deg > 0.50 deg (suspect pitch_a); check the coupling'])
    s.on_agent(dict(runtime=dict(hil=hil), mode='camera'), 1.)
    assert 'SLIP: pitch_ab_disagree' in s.agent_text(1., include_source=False)
    s.on_agent(dict(runtime=dict(hil=dict(hil, slip_warnings=[])), mode='camera'), 2.)
    assert 'SLIP' not in s.agent_text(2., include_source=False)
