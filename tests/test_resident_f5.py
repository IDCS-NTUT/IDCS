"""Streamed F5 lead targets for resident HIL (fake bus only; no device access)."""
import hashlib
import math

import pytest

from common.gimbal import f5_position as f5
from common.resident_hil import HilAxis
from common.serial_io.runtime_fence import SerialEpochFence, TimedSerialWrite
from tests import test_resident_hil as hil


def axis(**changes):
    data = dict(address=2, axis='pitch', motor_sign=-1, feedback_sign=-1, gear_ratio=3.,
                counts_per_rev=16384, steps_per_rev=3200, zero_rad=.25)
    data.update(changes)
    return HilAxis(**data)


def test_codec_roundtrip_and_feedback_frame():
    a = axis()
    payload = f5.encode_payload(600, 2, -0x4000)
    assert payload == (0x02, 0x58, 0x02, 0xFF, 0xFF, 0xC0, 0x00)  # manual 11.4.1 example bytes
    assert f5.decode_payload(payload) == (600, 2, -0x4000)
    for counts in (-123456, -1, 0, 1, 98765):
        assert f5.rad_to_counts(a, f5.counts_to_rad(a, counts)) == counts
    # Same conversion hil_serial applies to 0x31 feedback.
    scale = 2 * math.pi / (a.counts_per_rev * a.gear_ratio) * a.feedback_sign
    assert f5.counts_to_rad(a, 5000) == pytest.approx(5000 * scale - a.zero_rad)
    assert f5.rate_to_rpm(a, 0.) == 0 and f5.rate_to_rpm(a, 1e-6) == 1
    assert f5.rate_to_rpm(a, -1.) == round(3 * 60 / (2 * math.pi))
    for bad in ((3001, 0, 0), (1, 256, 0), (1, 0, 1 << 31)):
        with pytest.raises(ValueError):
            f5.encode_payload(*bad)


def test_lead_target_clamps_inside_travel():
    assert f5.lead_target(.1, .5, .1, -1., 1.) == pytest.approx(.15)
    assert f5.lead_target(.98, .5, .1, -1., 1.) == 1.  # the limit itself near the edge
    assert f5.lead_target(-.98, -.5, .1, -1., 1.) == -1.
    assert f5.lead_target(.3, 0., .1, -1., 1.) == .3  # zero rate holds
    with pytest.raises(ValueError):
        f5.lead_target(1.2, 0., .1, -1., 1.)


def test_fence_requires_a_lead_bound_for_f5_only():
    payload = f5.encode_payload(10, 2, 1000)
    with pytest.raises(ValueError):
        TimedSerialWrite(address=1, function=245, payload=payload)
    with pytest.raises(ValueError):
        TimedSerialWrite(address=1, payload=(0, 2, 10, 0, 0, 0, 10), lead_ns=50_000_000)
    write = TimedSerialWrite(address=1, function=245, payload=payload, lead_ns=100_000_000)
    assert write.runtime_ns == 100_000_000 and write.wire_function == 'F5'
    assert TimedSerialWrite(address=1, payload=(0, 2, 10, 0, 0, 0, 10)).wire_function == 'F6'
    fence = SerialEpochFence('s', addresses=(1,), max_firmware_runtime_ns=100_000_000)
    too_long = TimedSerialWrite(address=1, function=245, payload=payload, lead_ns=150_000_000)
    assert too_long.runtime_ns > fence.max_firmware_runtime_ns  # rejected by _check like a long F6 timer


def test_f5_is_the_default_and_f6_digests_are_unchanged():
    env = hil.envelope()
    assert env.actuation == 'f5_lead'
    f6 = env.model_copy(update={'actuation': 'f6_timed'})
    legacy = hashlib.sha256(f6.model_dump_json(
        exclude={'actuation', 'pitch_divergence_hard_rad', 'pitch_divergence_transient_ns'}).encode()).hexdigest()
    assert f6.digest == legacy and env.digest != legacy


class F5Bus(hil.FakeBus):
    """FakeBus plus F5: records targets; optionally moves a motor during the null check."""
    def __init__(self, now):
        super().__init__(now)
        self.f5 = []
        self.drift = None  # (address, counts) applied on the first F5 to emulate a frame mismatch
        self.follow = True  # motors follow streamed targets (an idle fake would trip the tracking fault)
        self.offset = {}    # address -> standing load offset in counts (encoder short of target)
        self.targets = {}   # address -> last F5 target (the physical model reads against it)

    def send_command(self, address, function, payload, **kwargs):
        if function != 0xF5:
            if function in (0x31, 0x33) and self.follow and address in self.targets:
                # Physical model: the encoder sits at the last target minus the current offset, at read time
                # (holds are not rewritten every tick, so an offset must not wait for the next write).
                self.counts[address] = self.targets[address] - self.offset.get(address, 0)
                self.step_counts[address] = round(self.counts[address] * 3200 / 16384)
            return super().send_command(address, function, payload, **kwargs)
        self.now[0] += 200_000
        self.last_tx_monotonic_ns = self.now[0] - 100_000
        self.last_tx_complete_monotonic_ns = self.now[0]
        self.calls.append((address, function, tuple(payload)))
        speed, acc, target = f5.decode_payload(payload)
        self.f5.append((address, speed, acc, target))
        if self.drift and self.drift[0] == address:
            self.counts[address] += self.drift[1]
            self.step_counts[address] = round(self.counts[address] * 3200 / 16384)
            self.drift = None
        if target != self.counts[address]:
            self.moving.add(address)
        if self.follow:
            self.targets[address] = target
            # The motor reaches each streamed target, short by a standing load offset.
            self.counts[address] = target - self.offset.get(address, 0)
            self.step_counts[address] = round(self.counts[address] * 3200 / 16384)
        return b'\x01'


def f5_fixture(monkeypatch):
    monkeypatch.setattr(hil, 'FakeBus', F5Bus)
    return hil.fixture(monkeypatch)  # F5 is the envelope default


SEQ = [0]


def command_at(f, yaw, pitch, dt_ns=20_000_000):
    f.now[0] += dt_ns
    hil.physical(f, auto=True)
    f.transaction.maintain()  # coordinator permit renewal, as the runtime does every round
    SEQ[0] += 1
    value = hil.command(f.bridge.bridge.token, now=f.now[0], sequence=SEQ[0], yaw_rate_rad_s=yaw, pitch_rate_rad_s=pitch)
    receipt = f.bridge.apply(value, now_ns=f.now[0])
    f.peer.pump()
    f.bridge.poll(f.now[0])
    return receipt


def test_null_move_then_lead_targets_and_hold(monkeypatch):
    f = f5_fixture(monkeypatch)
    hil.enter(f)
    receipt = command_at(f, .3, .3)
    assert receipt.accepted, receipt
    first = f.bus.f5[-3:]
    assert {a for a, *_ in first} == {1, 2, 3}
    assert all(target == f.bus.counts[a] and speed == 1 for a, speed, _, target in first)  # null move
    while f.now[0] - hil.NOW < 400_000_000:
        receipt = command_at(f, .3, .3)
        assert receipt.accepted, receipt
    yaw = [x for x in f.bus.f5 if x[0] == 1]
    # Moving targets are rewritten every 20 ms controller tick (50 Hz, user 2026-11-24; each leads by 100 ms):
    axis = f.grant[0].envelope.axes[0]
    low, high = f5.rad_to_counts(axis, .3 * .02), f5.rad_to_counts(axis, .3 * .04)  # 20-40 ms between writes
    assert low - 2 <= yaw[-1][3] - yaw[-2][3] <= high + 2  # integrated reference, not the encoder
    assert yaw[-1][1] == f5.rate_to_rpm(f.grant[0].envelope.axes[0], .3)


def test_null_move_detects_a_coordinate_mismatch(monkeypatch):
    f = f5_fixture(monkeypatch)
    hil.enter(f)
    f.bus.follow = False  # hold phase: the encoder must stay put unless the frames differ
    f.bus.drift = (1, 40)  # yaw runs toward a different frame's target during the hold
    for _ in range(4):
        command_at(f, .3, .3)
    assert f.bridge.hil_state != 'ready' and 'F5 null move' in str(f.serial.fault)  # latched, never re-armed
    assert not any(speed > 1 for _, speed, _, _ in f.bus.f5)  # never left the 1 RPM hold


def test_panel_withdrawal_and_resume_under_f5(monkeypatch):
    f = f5_fixture(monkeypatch)
    hil.enter(f)
    while f.now[0] - hil.NOW < 300_000_000:  # past the null move
        assert command_at(f, .3, .3).accepted
    assert f.bus.moving == {1, 2, 3}
    hil.physical(f, auto=False)  # FIRE CTRL off: everything stops, authority withdrawn
    f.peer.pump()
    assert f.bridge.paused and not f.bus.moving
    hil.physical(f, auto=True)
    receipt = command_at(f, .3, .3)
    assert receipt.accepted, receipt
    first = f.bus.f5[-3:]
    assert all(target == f.bus.counts[a] and speed == 1 for a, speed, _, target in first)  # null move again


def test_latched_hold_does_not_creep_with_a_standing_load_offset(monkeypatch):
    f = f5_fixture(monkeypatch)
    hil.enter(f)
    while f.now[0] - hil.NOW < 300_000_000:  # past the null move
        assert command_at(f, 0., 0.).accepted
    f.bus.offset = {2: 20, 3: -20}  # loaded pitch: encoder now sits 20 counts (~0.44 deg) off its target
    assert command_at(f, 0., 0.).accepted
    held = {a: t for a, _, _, t in f.bus.f5[-3:]}
    for _ in range(25):  # 0.5 s of zero-rate commands
        assert command_at(f, 0., 0.).accepted
    assert {a: t for a, _, _, t in f.bus.f5[-3:]} == held  # targets latched: no creep
    assert abs(f.bus.counts[2] - (held[2] - 20)) <= 1


def test_reference_far_from_encoder_faults(monkeypatch):
    f = f5_fixture(monkeypatch)
    hil.enter(f)
    while f.now[0] - hil.NOW < 300_000_000:
        assert command_at(f, .3, .3).accepted
    f.bus.follow = False  # motors stop following: stall/collision
    for _ in range(20):
        receipt = command_at(f, .3, .3)
        if not receipt.accepted:
            break
    assert not receipt.accepted and 'divergence' in receipt.reason


def test_tracking_lag_allowance_scales_with_rate(monkeypatch):
    f = f5_fixture(monkeypatch)
    hil.enter(f)
    while f.now[0] - hil.NOW < 300_000_000:
        assert command_at(f, 0., 0.).accepted
    f.bus.offset = {1: 1200}  # yaw lags ~0.46 rad: beyond 0.035 + 0.3 x 0.15 -> fault
    receipt = command_at(f, .3, 0.)
    receipt = command_at(f, .3, 0.)
    assert not receipt.accepted and 'divergence' in receipt.reason


def twist_fixture(monkeypatch):
    original = hil.envelope
    monkeypatch.setattr(hil, 'envelope', lambda: original().model_copy(update={
        'pitch_divergence_rad': math.radians(1.5), 'pitch_divergence_hard_rad': math.radians(2.0)}))
    f = f5_fixture(monkeypatch)
    hil.enter(f)
    while f.now[0] - hil.NOW < 300_000_000:  # past the null move
        assert command_at(f, 0., 0.).accepted
    return f


def test_brief_pitch_twist_above_steady_passes(monkeypatch):
    f = twist_fixture(monkeypatch)
    f.bus.offset = {3: 77}  # ~1.7 deg between A and B: above steady, below hard
    for _ in range(3):  # 60 ms
        assert command_at(f, 0., 0.).accepted
    f.bus.offset = {}
    for _ in range(5):
        assert command_at(f, 0., 0.).accepted


def test_sustained_pitch_twist_faults(monkeypatch):
    f = twist_fixture(monkeypatch)
    f.bus.offset = {3: 77}
    receipts = [command_at(f, 0., 0.) for _ in range(10)]  # 200 ms above steady
    assert not receipts[-1].accepted and 'divergence' in str(f.serial.fault or receipts[-1].reason)


def test_hard_pitch_twist_faults_immediately(monkeypatch):
    f = twist_fixture(monkeypatch)
    f.bus.offset = {3: 100}  # ~2.2 deg > hard limit (the fake encoder applies it at the next read)
    receipts = [command_at(f, 0., 0.) for _ in range(3)]
    assert not all(r.accepted for r in receipts)


def test_legacy_single_limit_digest_unchanged():
    env = hil.envelope().model_copy(update={'actuation': 'f6_timed'})
    legacy = hashlib.sha256(env.model_dump_json(
        exclude={'actuation', 'pitch_divergence_hard_rad', 'pitch_divergence_transient_ns'}).encode()).hexdigest()
    assert env.digest == legacy


class _StillImu:
    error = None

    def __init__(self, fail=False):
        self.fail = fail

    def latest(self, now_ns):
        if self.fail:
            raise OSError('i2c gone')
        from jetson.motion.imu_sampler import ImuSample
        return ImuSample(now_ns, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0))


def slip_fixture(monkeypatch, imu):
    # The slip monitor is off in the release (user 2026-11-26); these tests exercise it switched on.
    from dataclasses import replace as _replace
    from common import hil_timing as _ht
    monkeypatch.setattr(_ht, "_current", [_ht._current[0], _replace(_ht._current[1], slip_monitor=True)])
    original = hil.envelope
    monkeypatch.setattr(hil, 'envelope', lambda: original().model_copy(update={
        'pitch_divergence_rad': math.radians(1.5), 'pitch_divergence_hard_rad': math.radians(2.0)}))
    monkeypatch.setattr(hil, 'FakeBus', F5Bus)
    f = hil.fixture(monkeypatch)
    f.bridge.imu = imu
    hil.enter(f)
    while f.now[0] - hil.NOW < 300_000_000:
        assert command_at(f, 0., 0.).accepted
    return f


def test_slip_warning_reported_without_stopping_motion(monkeypatch):
    f = slip_fixture(monkeypatch, _StillImu())
    f.bus.offset = {3: 30}  # ~0.66 deg A/B: above the 0.5 deg slip warning, below the 1.5 deg fault
    receipts = [command_at(f, 0., 0.) for _ in range(20)]
    assert all(r.accepted for r in receipts)
    status = f.bridge.handle(hil.OwnerCommand(request_id='s', phase='status'), now_ns=f.now[0]) \
        if hasattr(hil, 'OwnerCommand') else f.bridge._status({})
    warnings = status['slip_warnings']
    assert len(warnings) == 1 and warnings[0].startswith('pitch_ab_disagree')
    assert 'suspect pitch_' in warnings[0]   # IMU still -> attributed to A or B


def test_imu_failure_never_affects_motion(monkeypatch):
    f = slip_fixture(monkeypatch, _StillImu(fail=True))
    assert all(command_at(f, .2, .1).accepted for _ in range(10))
    assert 'i2c gone' in f.bridge.bridge.backend.slip_error


def test_pitch_b_reference_follows_a_after_the_null_check(monkeypatch):
    """B starting slightly off A's mirror is driven back to it, not held at its own reading."""
    f = f5_fixture(monkeypatch)
    f.bus.counts[3] = 15            # B sits 15 counts off the mirror of A (inside the twist limit)
    f.bus.step_counts[3] = round(15 * 3200 / 16384)
    hil.enter(f)
    while f.now[0] - hil.NOW < 300_000_000:   # past the null move
        assert command_at(f, 0., 0.).accepted
    b_targets = [t for a, _s, _acc, t in f.bus.f5 if a == 3]
    a_targets = [t for a, _s, _acc, t in f.bus.f5 if a == 2]
    assert b_targets[0] == 15                    # null move: hold where it is
    assert b_targets[-1] == -a_targets[-1] == 0  # then: exact mirror of A (axis frames equal)


def single_pitch_fixture(monkeypatch):
    """Envelope with yaw (1) and pitch B (3) only: A is not part of the session."""
    original = hil.envelope
    def env():
        e = original()
        return e.model_copy(update={'axes': tuple(a for a in e.axes if a.address != 2)})
    monkeypatch.setattr(hil, 'envelope', env)
    return f5_fixture(monkeypatch)


def test_single_motor_pitch_drives_b_only(monkeypatch):
    f = single_pitch_fixture(monkeypatch)
    hil.enter(f)
    while f.now[0] - hil.NOW < 600_000_000:
        assert command_at(f, 0., .2).accepted
    addressed = {a for a, *_ in f.bus.f5}
    assert addressed == {1, 3}                       # A is never commanded
    b = [t for a, _s, _acc, t in f.bus.f5 if a == 3]
    assert b[-1] != b[0]                             # pitch actually moves on B


def test_slip_monitor_pitch_up_sign_is_per_motor():
    from jetson.motion import hil_backend as hb
    assert hb.PITCH_UP_COUNT_SIGN == {2: -1, 3: 1}


def test_ramp_from_the_null_hold_is_limited_not_faulted(monkeypatch):
    """Rehearsal 2026-11-23: the controller ramped during the null-check hold; the hand-over must ramp."""
    f = f5_fixture(monkeypatch)
    hil.enter(f)
    rate = 0.0
    while f.now[0] - hil.NOW < 300_000_000:          # controller ramps at 2 rad/s^2 through the null check
        rate = min(0.3, rate + 0.04)
        receipt = command_at(f, rate, 0.)
        assert receipt.accepted, receipt
    speeds = [speed for a, speed, _, _ in f.bus.f5 if a == 1]
    assert speeds[-1] > 1                             # moving after the check
    env = f.grant[0].envelope
    yaw_axis = env.axes[0]
    assert speeds[-1] <= f5.rate_to_rpm(yaw_axis, 0.3) + 1


def test_pause_after_holds_only_sends_no_f7_but_after_motion_does(monkeypatch):
    f = f5_fixture(monkeypatch)
    hil.enter(f)
    while f.now[0] - hil.NOW < 300_000_000:          # hold targets only (zero rate)
        assert command_at(f, 0., 0.).accepted
    mark = len(f.bus.calls)
    f.bridge.bridge.gate._stopped = False             # as after an accepted hold intent
    hil.physical(f, auto=False); f.peer.pump()       # FIRE CTRL off: pause
    assert f.bridge.paused
    assert not any(func == 0xF7 for _, func, _ in f.bus.calls[mark:])

    g = f5_fixture(monkeypatch)
    hil.enter(g)
    while g.now[0] - hil.NOW < 300_000_000:          # real motion
        assert command_at(g, .3, .3).accepted
    mark = len(g.bus.calls)
    hil.physical(g, auto=False); g.peer.pump()
    assert g.bridge.paused
    assert any(func == 0xF7 for _, func, _ in g.bus.calls[mark:])


def test_stop_command_is_never_refused_by_the_acceleration_limit(monkeypatch):
    f = f5_fixture(monkeypatch)
    hil.enter(f)
    rate = 0.0
    while f.now[0] - hil.NOW < 500_000_000:
        rate = min(0.3, rate + 0.04)
        assert command_at(f, rate, 0.).accepted
    receipt = command_at(f, 0., 0.)                  # immediate stop from 0.3 rad/s
    assert receipt.accepted, receipt


def test_resume_after_a_zero_ramps_instead_of_faulting(monkeypatch):
    f = f5_fixture(monkeypatch)
    hil.enter(f)
    rate = 0.0
    while f.now[0] - hil.NOW < 500_000_000:
        rate = min(0.3, rate + 0.04)
        assert command_at(f, rate, 0.).accepted
    assert command_at(f, 0., 0.).accepted            # zero interrupts
    assert command_at(f, 0.26, 0.).accepted          # resumes: ramped, not faulted


def test_soft_mode_releases_pitch_follower_once_after_motion_comes_to_rest(monkeypatch):
    """User 2026-11-24: A mirrors B by step count; a brief disable at rest releases the A/B strain."""
    from dataclasses import replace
    from common import hil_timing
    hil_timing._current[1] = replace(hil_timing._current[1], strict_checks=False)
    f = f5_fixture(monkeypatch)
    hil.enter(f)
    released = []
    backend = f.bridge.bridge.backend
    monkeypatch.setattr(backend.serial, 'release', lambda address: released.append(address) or {}, raising=False)
    while f.now[0] - hil.NOW < 400_000_000:            # null check, then pitch moves
        command_at(f, 0., .3)
    assert not released
    start = f.now[0]
    while f.now[0] - start < 500_000_000:              # at rest
        command_at(f, 0., 0.)
    assert released == [2]                             # A (the follower), exactly once
    start = f.now[0]
    while f.now[0] - start < 500_000_000:              # still at rest: no repeated release
        command_at(f, 0., 0.)
    assert released == [2]


def test_soft_mode_limit_targets_keep_the_target_at_travel_and_hold_where_the_motor_stops(monkeypatch):
    """User 2026-11-24: target at the travel limit while moving so acceleration cannot cost speed."""
    from dataclasses import replace
    from common import hil_timing
    hil_timing._current[1] = replace(hil_timing._current[1], strict_checks=False, f5_limit_targets=True)
    f = f5_fixture(monkeypatch)
    hil.enter(f)
    while f.now[0] - hil.NOW < 400_000_000:
        command_at(f, .3, 0.)
    yaw = [x for x in f.bus.f5 if x[0] == 1]
    axis = f.grant[0].envelope.axes[0]
    far = f5.rad_to_counts(axis, f.grant[0].envelope.yaw_max) - 2 * abs(f5.rad_to_counts(axis, .3 * .1))
    assert yaw[-1][3] >= far                                     # at (near) the yaw travel limit, not 100 ms ahead
    assert len({x[3] for x in yaw[-3:]}) == 1                    # constant target while the speed is unchanged
    assert yaw[-1][1] == f5.rate_to_rpm(axis, .3)
    command_at(f, 0., 0.)
    held = [x for x in f.bus.f5 if x[0] == 1][-1]
    assert abs(held[3] - f.bus.counts[1]) < abs(f5.rad_to_counts(axis, .3 * .1))   # hold near where it is


def test_soft_mode_command_deadband_suppresses_tiny_sub_rpm_steps(monkeypatch):
    """Bench 2026-11-25: 49-69 % of SIM commands were sub-RPM; each became a short drive step (shake)."""
    from dataclasses import replace
    from common import hil_timing
    def run(db_mrad):
        hil_timing._current[1] = replace(hil_timing._current[1], strict_checks=False, f5_limit_targets=True,
                                         command_deadband_mrad=db_mrad, yaw_backlash_mrad=0.0)  # deadband alone
        f = f5_fixture(monkeypatch)
        hil.enter(f)
        n0 = len([x for x in f.bus.f5 if x[0] == 1])
        start = f.now[0]
        while f.now[0] - start < 1_000_000_000:
            command_at(f, .03, 0.)   # 0.03 rad/s: below 1 RPM
        return f, [x for x in f.bus.f5 if x[0] == 1][n0:]
    f, plain = run(0.0)
    f, held = run(9.0)
    axis = f.grant[0].envelope.axes[0]
    db_counts = abs(f5.rad_to_counts(axis, 0.009))
    assert len(held) < len(plain) / 2                             # far fewer drive writes
    targets = [x[3] for x in held]
    assert all(abs(b - a) >= db_counts for a, b in zip(targets, targets[1:]) if a != b)
    hil_timing._current[1] = replace(hil_timing._current[1], command_deadband_mrad=0.0)


def test_soft_mode_new_session_holds_the_last_sent_target_not_the_loaded_position(monkeypatch):
    """Bench 2026-11-24: seeding each session's hold from the measured position ratcheted loaded pitch up."""
    from dataclasses import replace
    from common import hil_timing
    hil_timing._current[1] = replace(hil_timing._current[1], strict_checks=False)
    f = f5_fixture(monkeypatch)
    hil.enter(f)
    while f.now[0] - hil.NOW < 300_000_000:
        assert command_at(f, 0., 0.).accepted
    f.bus.offset = {3: -20}  # pitch B settles 20 counts past its target under load
    assert command_at(f, 0., 0.).accepted
    held = {a: t for a, _, _, t in f.bus.f5[-3:]}
    for cycle in range(3):  # revoke + enable, as the operator (and the bench) does: a new backend session
        assert f.transaction.revoke()
        hil.physical(f); assert hil.transition(f, backend='simulated')['error'] is None
        f.now[0] += 1_000_000_000
        f.grant[0] = f.grant[0].model_copy(update={'grant_id': f'regrant-{cycle}', 'issued_ns': f.now[0]})
        f.transaction.enable_request(); hil.physical(f)
        assert hil.transition(f)['error'] is None
        assert command_at(f, 0., 0.).accepted
        for _ in range(5):
            command_at(f, 0., 0.)
        assert {a: t for a, _, _, t in f.bus.f5[-3:]}[3] == held[3], cycle   # no ratchet
    assert abs(f.bus.counts[3] - (held[3] + 20)) <= 1


def test_soft_mode_bridge_retries_after_a_stop_instead_of_latching(monkeypatch):
    """User 2026-11-24 'fix it, allow retry': a stopped real backend is re-armed; no latched bridge fault."""
    from dataclasses import replace
    from common import hil_timing
    hil_timing._current[1] = replace(hil_timing._current[1], strict_checks=False)
    f = f5_fixture(monkeypatch)
    hil.enter(f)
    while f.now[0] - hil.NOW < 300_000_000:
        assert command_at(f, .3, .3).accepted
    bridge = f.bridge.bridge
    bridge.stop(f.now[0])                      # any stop: watchdog, permit gap, late completion
    assert bridge.backend.stop_requested
    receipt = command_at(f, .3, .3)
    assert not receipt.accepted and bridge.fault is None          # holding, nothing latched
    f.now[0] += bridge.SOFT_RETRY_NS
    for _ in range(40):                       # re-arm, the next permit re-activates, motion resumes
        receipt = command_at(f, .3, .3)
        if receipt.accepted: break
    assert receipt.accepted and bridge.fault is None, receipt


def test_soft_mode_lapsed_serial_lease_reactivates_instead_of_refusing_the_permit(monkeypatch):
    """Bench 2026-11-24: 'expired/foreign serial permission cannot be renewed' ended a SIM HIL session."""
    from dataclasses import replace
    from common import hil_timing
    hil_timing._current[1] = replace(hil_timing._current[1], strict_checks=False)
    f = f5_fixture(monkeypatch)
    hil.enter(f)
    while f.now[0] - hil.NOW < 300_000_000:
        assert command_at(f, .3, .3).accepted
    backend = f.bridge.bridge.backend
    calls = []
    original = backend.serial.renew
    def renew(lease):
        calls.append(1)
        # The real RPC client reports the serial owner's refusal as RuntimeError (candidate48 bench).
        if len(calls) == 1:raise RuntimeError('serial RPC fault: expired/foreign serial permission cannot be renewed')
        return original(lease)
    monkeypatch.setattr(backend.serial, 'renew', renew)
    backend._serial_lease_until = f.now[0]          # force a renewal on the next permit
    for _ in range(10):
        receipt = command_at(f, .3, .3)
    assert calls and backend.activated and receipt.accepted, receipt


def test_slip_monitor_off_in_the_release_reports_nothing(monkeypatch):
    # User 2026-11-26 "still reporting slip. need it off": resident_hil.tuning.slip_monitor false in base.
    from common import hil_timing as _ht
    from common.config import load_config_bundle, resolve_config_paths
    base = load_config_bundle(resolve_config_paths('configs/base')).data
    assert base['resident_hil']['tuning']['slip_monitor'] is False and _ht.HilTuning().slip_monitor is False
    f = hil.fixture(monkeypatch)
    f.bridge.imu = _StillImu()
    hil.enter(f)
    f.bus.offset = {3: 30}
    assert all(command_at(f, .2, .1).accepted for _ in range(20))
    backend = f.bridge.bridge.backend
    assert not getattr(backend, 'slip_warnings', None) and backend.stage_lost is None



def test_speed_field_units_follow_the_microsteps():
    # Manual 9.1: one speed unit = 1 RPM at 16/32/64 subdivisions, 16/m RPM otherwise (0.125 at 128).
    from types import SimpleNamespace as NS
    m16 = NS(steps_per_rev=3200, gear_ratio=1.0); m128 = NS(steps_per_rev=25600, gear_ratio=1.0)
    assert f5.speed_unit_rpm(m16) == 1.0 and f5.speed_unit_rpm(m128) == 0.125
    assert f5.speed_unit_rpm(NS(steps_per_rev=12800, gear_ratio=1.0)) == 1.0      # 64
    one_rpm = 2 * math.pi / 60
    assert f5.rate_to_rpm(m16, one_rpm) == 1 and f5.rate_to_rpm(m128, one_rpm) == 8
    assert f5.rpm_to_rate(m128, 8) == pytest.approx(one_rpm)
    assert f5.rate_to_rpm(m128, 0.02) == round(0.02 * 60 / (2 * math.pi) / 0.125)   # 0.02 rad/s is 2 units, not 1 RPM
    assert not f5.moving_rate(m16, 0.05) and f5.moving_rate(m128, 0.05)             # 0.48 RPM: steps at 16, smooth at 128


def test_the_configured_envelope_is_128_microsteps_on_yaw_and_pitch_b_only():
    import json
    from common.config import load_config_bundle, resolve_config_paths
    path = load_config_bundle(resolve_config_paths('configs/base')).data['resident_hil']['envelope_file']
    env = json.loads(open(path).read())
    assert {a['address']: a['steps_per_rev'] for a in env['axes']} == {1: 25600, 3: 25600}   # pitch A never in it


def stage_imu_fixture(monkeypatch, *, strict=False):
    from dataclasses import replace
    from pathlib import Path
    from types import SimpleNamespace

    from common import hil_timing
    from common.resident_hil import HilEnvelope
    from jetson.motion.hil_backend import RealMotionBackend
    from jetson.motion.imu_sampler import ImuSample
    from tests.test_resident_motion import token

    tuning = replace(hil_timing.tuning(), strict_checks=strict, yaw_imu_gate=True, yaw_stage_kd_s=.05, pitch_stage_kd_s=.20,
                     yaw_hold_rate_rad_s=.02, yaw_min_breakaway_rate_rad_s=.1, coupling_warning=False)
    monkeypatch.setattr(hil_timing, 'tuning', lambda: tuning)
    envelope = HilEnvelope.model_validate_json(Path('deploy/hil/envelope-yaw-b-20261129-ms128.json').read_text())
    tok = token(backend='real')
    grant = SimpleNamespace(serial_session='serial', envelope=envelope, expires_ns=hil.NOW + 10_000_000_000)
    now = [hil.NOW]
    status = dict(serial_session='serial', feedback={})
    imu = [None]
    writes = []
    serial = SimpleNamespace(status=lambda: status, motion=writes.append)
    backend = RealMotionBackend(serial, grant, bridge_session='bridge', clock=lambda: now[0],
                                imu=SimpleNamespace(latest=lambda _: imu[0]))
    backend.token = tok
    backend.f5_null = 'verified'
    backend.f5_ref = {1: 0., 3: 0.}
    backend.f5_ref_ns = now[0]
    bias = (.010, -.012, .008)
    sequence = 0

    def feedback(*, pos=(0., 0.), motor_rates=(0., 0.), gyro=(0., 0., 0.), age_ns=0):
        now[0] += 20_000_000
        status['feedback'] = {str(a): (now[0], p, r)
                              for a, p, r in zip((1, 3), pos, motor_rates)}
        imu[0] = None if gyro is None else ImuSample(now[0]-age_ns, (0., 0., 1.),
                                                      tuple(b+g for b, g in zip(bias, gyro)))
        return backend.sample(now[0])

    def apply(yaw, pitch, reason='tracking'):
        nonlocal sequence
        sequence += 1
        value = hil.command(tok, now=now[0], sequence=sequence, yaw_rate_rad_s=yaw,
                            pitch_rate_rad_s=pitch, reason=reason)
        receipt = backend.apply(value, now[0])
        backend.pending = None   # the test captures transmitted batches without a concurrent serial owner
        return receipt

    for _ in range(30):
        feedback()
    return backend, feedback, apply, writes


def test_fresh_bias_corrected_stage_rates_and_missing_or_stale_fallback(monkeypatch):
    backend, feedback, _, _ = stage_imu_fixture(monkeypatch)
    assert backend._stage_imu.bias == pytest.approx((.010, -.012, .008))
    pose = feedback(pos=(.04, .03), motor_rates=(-.25, .30), gyro=(.04, .19, .12), age_ns=100_000_000)
    # An old duplicate/out-of-order sample is never accepted, even inside the freshness window.
    assert pose.pitch_rate == .30
    pose = feedback(pos=(.04, .03), motor_rates=(-.25, .30), gyro=(.04, .19, .12))
    assert (pose.yaw_rate, pose.pitch_rate) == pytest.approx((-.12, .19))
    pose = feedback(pos=(.06, .05), motor_rates=(.25, .30), gyro=(0., .19, -.12), age_ns=100_000_001)
    assert (pose.yaw_rate, pose.pitch_rate) == (.25, .30)
    pose = feedback(pos=(.07, .06), motor_rates=(.25, .30), gyro=None)
    assert (pose.yaw_rate, pose.pitch_rate) == (.25, .30)


@pytest.mark.parametrize('axis_index', [0, 1])
def test_stage_rate_sign_opposition_latches_off_for_both_axes(monkeypatch, capsys, axis_index):
    from common import soft_check

    backend, feedback, apply, _ = stage_imu_fixture(monkeypatch)
    monkeypatch.setattr(soft_check, '_last', {})
    gyro = (0., 0., .20) if axis_index == 0 else (0., -.20, 0.)
    for i in range(8):
        pose = feedback(pos=(.002*i, .002*i), motor_rates=(.10, .10), gyro=gyro)
        if i < 6:
            assert backend._stage_rates is None and not backend._stage_imu.sign_fault
    assert backend._stage_imu.sign_fault and backend._stage_rates is None
    assert pose.pitch_rate == .10
    assert 'stage_imu_sign' in capsys.readouterr().out
    feedback(pos=(.018, .018), motor_rates=(.1, .1), gyro=(0., .1, -.1))
    assert backend._stage_rates is None  # later agreement cannot silently re-enable feedback
    apply(.04, .04)
    assert backend.last_rates[1] == .04
    assert backend.yaw_backlash.windup_limit is None


def test_f5_gated_takeup_uses_quantized_inward_bound_and_hold_stays_zero(monkeypatch):
    from jetson.motion.hil_backend import HOLD_UNCHANGED

    backend, feedback, apply, writes = stage_imu_fixture(monkeypatch)
    feedback()
    apply(-.04, .04)  # tiny compliant-stage motion calls for bounded take-up, not a travel-limit target
    yaw = backend.grant.envelope.axes[0]
    yaw_write = next(w for w in writes[-1].writes if w.address == yaw.address)
    target = f5.counts_to_rad(yaw, f5.decode_payload(yaw_write.payload)[2])
    assert -.175 <= target < -.174
    assert backend.last_rates[0] < -.1
    feedback(pos=(-.1749, .0))
    apply(-.04, 0.)
    assert abs(backend.last_rates[0]) <= .0011
    feedback(pos=(-.175, .0))
    apply(-.04, 0.)
    assert backend.last_rates == (0., 0.)
    feedback(pos=(-.175, .0), gyro=(0., .6, -.7))
    apply(0., 0.)
    mark = len(writes)
    feedback(pos=(-.175, .0), gyro=(0., .6, -.7))
    assert apply(0., 0.) is HOLD_UNCHANGED
    assert backend.last_rates == (0., 0.) and len(writes) == mark


def test_stage_damping_does_not_feed_back_into_acceleration_checks_or_manual(monkeypatch):
    from common import soft_check

    backend, feedback, apply, _ = stage_imu_fixture(monkeypatch)
    before = soft_check.counts['accel']
    for i in range(1, 5):
        feedback(pos=(0., .02*i), motor_rates=(0., .5), gyro=(0., 1., 0.))
        apply(0., .04*i)
        assert backend.last_rates == (0., 0.)  # braking clamps at zero
    feedback(pos=(0., .1), motor_rates=(0., .5), gyro=(0., .1, 0.))
    apply(0., .20)
    assert backend.last_rates == pytest.approx((0., .18))
    assert backend.last_controller_rates == (0., .20)
    assert soft_check.counts['accel'] == before
    feedback(pos=(0., .12), motor_rates=(0., .5), gyro=(0., .6, 0.))
    apply(.04, .24, reason='manual')
    assert backend.last_rates[1] == .24
    assert backend.yaw_backlash.windup_limit is None


def test_accel_clamp_preserves_an_individual_axis_zero(monkeypatch):
    from common import soft_check

    backend, feedback, apply, _ = stage_imu_fixture(monkeypatch)
    for i in range(1, 6):
        feedback()
        apply(.04*i, 0., reason='manual')
    before = soft_check.counts['accel']
    feedback()
    apply(0., .5)
    assert backend.last_controller_rates == (0., .5)
    assert backend.last_rates == pytest.approx((0., .1))
    assert soft_check.counts['accel'] == before+1


def test_strict_checks_keep_raw_rates_with_compensation_tuned(monkeypatch):
    backend, feedback, apply, _ = stage_imu_fixture(monkeypatch, strict=True)
    pose = feedback(pos=(.03, .02), motor_rates=(.10, .10), gyro=(0., .20, -.20))
    assert (pose.yaw_rate, pose.pitch_rate) == (.10, .10)
    apply(.04, .04)
    assert backend.last_rates == (.04, .04)
    assert backend._stage_rates is None and not backend.yaw_backlash.enabled
    feedback()
    with pytest.raises(ValueError, match='acceleration exceeds'):
        apply(.5, .5)


def test_dragging_tuning_is_validated_at_restart_tier():
    from common import hil_timing
    from common.config import ConfigError, load_config_bundle, resolve_config_paths
    from common.config_schema import tier, validate_fields

    base = load_config_bundle(resolve_config_paths('configs/base')).data
    validate_fields({'resident_hil': base['resident_hil']})
    limits, tuning = hil_timing.from_config(base)
    assert limits == hil_timing.HilLimits() and tuning.yaw_imu_gate
    for key, invalid in dict(yaw_imu_gate=1, yaw_breakaway_rad_s=0, yaw_engage_samples=1.5,
                             yaw_stage_slope=0, yaw_hold_rate_rad_s=-.1, yaw_min_breakaway_rate_rad_s=.6,
                             yaw_stage_kd_s=-1, pitch_stage_kd_s=float('nan')).items():
        assert tier(f'resident_hil.tuning.{key}') == 'restart'
        with pytest.raises(ConfigError, match=key):
            validate_fields({'resident_hil': {'tuning': {key: invalid}}})
