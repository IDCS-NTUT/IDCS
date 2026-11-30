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
    # Since the 2026-11-25 stage rework a yaw rotation at pitch-up p reads gx = -sin(p) (bench fit 2026-11-26).
    p = D(30); assert imu_yaw_rate(-math.sin(p), math.cos(p), p, m) == pytest.approx(1.0)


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
    soft = [x for x in w if not x.hard]; hard = [x for x in w if x.hard]
    assert len(soft) == 1 and soft[0].kind == 'yaw_gyro_disagree'
    # 40 % of 0.5 rad/s lost for 5 s diverges > 10 deg: the stage is not following, motion must stop
    assert len(hard) == 1 and hard[0].kind == 'yaw_stage_not_following'


def test_yaw_dead_stage_is_hard_even_before_the_gyro_sign_is_known():
    # Bench 2026-11-25: the yaw motor turned while the stage stayed put (gyro and image unchanged).
    # 2026-11-26: judged on windows moving the motor > 10 deg (more than the play), 3 in a row.
    mon = YawSlipMonitor()
    w = yaw_run(mon, 0.3, 0.0, seconds=3.5)
    assert [x.hard for x in w] == [True] and w[0].kind == 'yaw_stage_not_following'


def test_yaw_backlash_reversals_are_not_hard():
    # 35 mrad of play (bench 2026-11-25: 27-37 mrad), reversing every 0.4 s at 0.3 rad/s for 20 s.
    mon = YawSlipMonitor(gyro_sign=1.0); enc = stage = 0.0; play = 0.035; out = []; dt = 0.01
    for i in range(2000):
        t = i * dt; rate = 0.3 if (i // 40) % 2 == 0 else -0.3
        new_enc = enc + rate * dt
        lo, hi = new_enc - play / 2, new_enc + play / 2
        new_stage = min(max(stage, lo), hi)
        out += mon.update(t, enc, (new_stage - stage) / dt if i else 0.0)
        enc, stage = new_enc, new_stage
    assert not [x for x in out if x.hard]


def test_yaw_hard_warning_rearms_only_after_rest():
    mon = YawSlipMonitor()
    first = yaw_run(mon, 0.3, 0.0, seconds=6)
    assert len([x for x in first if x.hard]) == 1
    enc = 1.8; out = []
    for i in range(300):  # 3 s at rest
        out += mon.update(6 + i * 0.01, enc, 0.0)
    for i in range(400):  # dead again
        out += mon.update(9 + i * 0.01, enc, 0.0); enc += 0.3 * 0.01
    assert len([x for x in out if x.hard]) == 1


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
    assert [x.kind for x in w if not x.hard] == ['yaw_gyro_disagree']
    assert [x.kind for x in w if x.hard] == ['yaw_stage_not_following']  # half the motion lost: stop


def test_yaw_sign_not_learned_from_inconsistent_window():
    mon = YawSlipMonitor()
    w = yaw_run(mon, 0.5, 0.1, seconds=4)
    assert mon.gyro_sign is None
    # The stage turns 20 % of the motor: the sign cannot be learned, but the dead-stage rule stops it anyway.
    assert [(x.kind, x.hard) for x in w] == [('yaw_stage_not_following', True)]


def test_status_bar_shows_latest_slip():
    from rpi.display.status import SystemStatus
    s = SystemStatus()
    hil = dict(capable=True, actual_backend='real', state='HIL ACTIVE',
               slip_warnings=['pitch_ab_disagree: 0.66 deg > 0.50 deg (suspect pitch_a); check the coupling'])
    s.on_agent(dict(runtime=dict(hil=hil), mode='camera'), 1.)
    assert 'SLIP: pitch_ab_disagree' in s.agent_text(1., include_source=False)
    s.on_agent(dict(runtime=dict(hil=dict(hil, slip_warnings=[])), mode='camera'), 2.)
    assert 'SLIP' not in s.agent_text(2., include_source=False)


def test_yaw_home_rezero_jump_is_not_motion():
    # Bench 2026-11-26: Yaw home took the encoder from 243 deg to 0 -> "stage not following 243.73 deg".
    mon = YawSlipMonitor(gyro_sign=1.0)
    out = []
    for i in range(100):
        out += mon.update(i * 0.01, math.radians(243.0), 0.0)
    for i in range(300):
        out += mon.update(1 + i * 0.01, 0.0, 0.0)
    assert out == []


def test_yaw_play_lag_and_gyro_scale_over_a_long_episode_do_not_stop():
    # After the 2026-11-26 rework: 7 deg play, stage lags ~100 ms, gyro reads 6 % low; continuous tracking with
    # reversals and no 2 s rest for 60 s. The old 10 deg episode limit stopped this (RE-ARM loop).
    import math as m
    mon = YawSlipMonitor(gyro_sign=1.0); enc = stage = lagged = 0.0; play = m.radians(7.0); out = []; dt = 0.01
    for i in range(6000):
        t = i * dt; rate = 0.4 * m.sin(2 * m.pi * t / 7.0) + 0.1   # drifting sweep with reversals
        new_enc = enc + rate * dt
        new_stage = min(max(stage, new_enc - play / 2), new_enc + play / 2)
        lagged += (new_stage - lagged) * dt / 0.1
        prev = getattr(mon, '_lag_prev', 0.0); mon._lag_prev = lagged
        out += mon.update(t, enc, 0.94 * (lagged - prev) / dt if i else 0.0)
        enc, stage = new_enc, new_stage
    assert not [x for x in out if x.hard]


def test_yaw_projection_matches_the_bench_after_the_stage_rework():
    # 2026-11-26 yaw_ratio steps at pitch ~19 deg: a 6.02 deg encoder step integrated gyro (-3.19, 0.41, 5.50) deg.
    from common.gimbal.slip_monitor import ImuMount, imu_yaw_rate
    ratio = imu_yaw_rate(-3.19, 5.50, math.radians(19.0), ImuMount()) / 6.02
    assert 0.95 <= ratio <= 1.15, ratio
    wrong = imu_yaw_rate(-3.19, 5.50, math.radians(19.0), ImuMount(yaw_x_sign=1.0)) / 6.02
    assert wrong < 0.75   # the pre-fix sign under-read the stage by ~30 %



def coupling_run(mon, ratio, swings=4, amp=math.radians(14.0), drift_per_swing=0.0):
    out = []; t = 0.0; m = 0.0; s = 0.0
    for k in range(swings + 1):
        for _ in range(100):                     # 1 s at rest
            out += mon.update(t, m, s); t += 0.01
        step = amp if k % 2 == 0 else -amp
        for i in range(50):                      # 0.5 s move
            m += step / 50; s += ratio * step / 50 + drift_per_swing / 50; t += 0.01
            out += mon.update(t, m, s)
    return out


def test_pitch_coupling_warns_when_loose_and_stays_quiet_when_tight():
    # Laptop 2026-11-29 calibration sweeps replayed: ratios 0.71/0.69/0.67 loose -> warn; 0.83/0.84/0.81 tight -> none.
    from common.gimbal.slip_monitor import PitchCouplingMonitor
    assert coupling_run(PitchCouplingMonitor(), 0.83) == []
    w = coupling_run(PitchCouplingMonitor(), 0.62)
    assert [x.kind for x in w] == ['pitch_coupling_loose'] and not w[0].hard
    assert 'stage turns 0.62x the motor' in w[0].message()


def test_pitch_coupling_creep_at_the_same_place_warns():
    from common.gimbal.slip_monitor import PitchCouplingMonitor
    w = coupling_run(PitchCouplingMonitor(), 0.85, swings=4, drift_per_swing=math.radians(1.2))
    assert 'pitch_coupling_creep' in [x.kind for x in w] and not any(x.hard for x in w)


def test_coupling_warning_runs_with_the_slip_monitor_off():
    from common import hil_timing
    from common.config import load_config_bundle, resolve_config_paths
    tuning = load_config_bundle(resolve_config_paths('configs/base')).data['resident_hil']['tuning']
    assert tuning['coupling_warning'] is True and tuning['slip_monitor'] is False
    assert hil_timing.HilTuning().coupling_warning is True
    src = open('jetson/motion/hil_backend.py').read()
    assert 'if not tun.slip_monitor and not tun.coupling_warning:return' in src and 'PitchCouplingMonitor(' in src


def test_backlash_gets_the_imu_yaw_rate_with_the_slip_monitor_off(monkeypatch):
    """2026-11-30: the IMU yaw rate was computed only inside the slip monitor (off since 2026-11-26), so the
    backlash width never adapted. It now comes from every IMU sample, monitor and coupling warning on or off."""
    from dataclasses import replace
    from types import SimpleNamespace as NS
    from common import hil_timing
    from common.gimbal.slip_monitor import ImuMount
    from jetson.motion.hil_backend import RealMotionBackend
    sample = NS(acc=(0.0, 0.0, 1.0), gyro=(0.0, 0.0, 0.4))
    for coupling in (False, True):
        monkeypatch.setattr(hil_timing, 'tuning', lambda c=coupling: replace(
            hil_timing.HilTuning(), slip_monitor=False, coupling_warning=c))
        fake = NS(imu=NS(latest=lambda now_ns: sample), imu_mount=ImuMount(), stage_lost='x', _imu_yaw_rate=None,
                  slip_warnings=[], slip_error=None, pitch_coupling=None)
        yaw = NS(address=1, axis='yaw', feedback_sign=1); pitch = [NS(address=3, axis='pitch', feedback_sign=1)]
        RealMotionBackend._slip_check(fake, 1_000_000_000, {1: 0.0, 3: 0.0}, yaw, pitch)
        assert fake.slip_error is None and fake.stage_lost is None
        assert fake._imu_yaw_rate is not None and abs(fake._imu_yaw_rate) > 0.1
        fake.imu = NS(latest=lambda now_ns: None)
        RealMotionBackend._slip_check(fake, 2_000_000_000, {1: 0.0, 3: 0.0}, yaw, pitch)
        assert fake._imu_yaw_rate is None                  # no sample: no stale rate
