import time

import pytest

from common.gimbal.mks_servo42_rs485 import RS485Bus
from tools.hil_rehearsal import SimPort


def bus(timeout, retries):
    class SimBus(RS485Bus):
        def __post_init__(self):
            self._serial = SimPort(timeout=self.timeout)
    return SimBus("sim", baudrate=115200, timeout=timeout, max_retries=retries)


def test_sim_reproduces_the_bench_yaw_miss_and_the_fix():
    old = bus(.01, 0)
    old.send_command(1, 0xF7, [], response_expected=False)
    with pytest.raises(TimeoutError):
        old.send_command(1, 0xF1, [], response_expected=True, expected_response_len=1)
    new = bus(.05, 1)
    new.send_command(1, 0xF7, [], response_expected=False)
    assert new.send_command(1, 0xF1, [], response_expected=True, expected_response_len=1) == b"\x01"
    # pitch B has no post-F7 silence
    new.send_command(3, 0xF7, [], response_expected=False)
    assert new.send_command(3, 0xF1, [], response_expected=True, expected_response_len=1) == b"\x01"


def test_sim_f5_moves_toward_target_and_reports_moving_then_stopped():
    b = bus(.05, 1)
    target = 2000
    b.send_command(1, 0xF5, [0x00, 60, 50] + list(target.to_bytes(4, "big", signed=True)),
                   response_expected=True, expected_response_len=1)
    assert b.send_command(1, 0xF1, [], response_expected=True, expected_response_len=1) == b"\x04"
    time.sleep(0.25)
    assert b.send_command(1, 0xF1, [], response_expected=True, expected_response_len=1) == b"\x01"
    assert int.from_bytes(b.send_command(1, 0x31, [], response_expected=True, expected_response_len=6),
                          "big", signed=True) == target


def test_sim_step_count_agrees_with_encoder_in_envelope_units():
    b = bus(.05, 1)
    target = 16384
    b.send_command(3, 0xF5, [0x00, 200, 50] + list(target.to_bytes(4, "big", signed=True)),
                   response_expected=True, expected_response_len=1)
    time.sleep(0.4)
    enc = int.from_bytes(b.send_command(3, 0x31, [], response_expected=True, expected_response_len=6), "big", signed=True)
    steps = int.from_bytes(b.send_command(3, 0x33, [], response_expected=True, expected_response_len=4), "big", signed=True)
    assert enc == 16384 and steps == 3200


def test_real_time_stop_is_reproven_while_feedback_rounds_keep_the_queue_busy():
    """Rehearsal 2026-11-23: the first permit's stop re-check never ran ('activation stop unconfirmed')."""
    from common.gimbal.mks_servo42_rs485 import RS485Bus
    from jetson.control.resident import ResidentControlProfile
    from jetson.motion.hil_serial import HilSerialOwner
    from tests.test_resident_hil import envelope, grant
    from tools.resident_hil_serial import dispatch

    class SimBus(RS485Bus):
        def __post_init__(self):
            self._serial = SimPort(addresses=tuple(envelope().addresses), timeout=self.timeout)
    g = grant(ResidentControlProfile(acceleration_limit=20.), now=time.monotonic_ns())
    owner = HilSerialOwner(capable=True, bus_factory=lambda: SimBus("sim", timeout=.05, max_retries=1),
                           grant_reader=lambda: g, boot_id="boot", clock=time.monotonic_ns, session="serial")

    def call(action, body=None):
        return dispatch(owner, dict(action=action, body=body))
    call("authorize", g.grant_id)
    assert call("stop")["stopped"]
    end = time.monotonic() + 0.35          # let the 200 ms proof expire while feedback rounds run
    while time.monotonic() < end:
        owner.tick()
    assert owner.status()["stopped"]        # kept fresh by the owner while stopped and not activated
    owner.runtime.stopped_samples.clear()   # and if it lapses anyway, stop() re-proves behind busy reads
    assert call("stop")["stopped"]
    t0 = time.monotonic(); assert call("stop")["stopped"]; assert time.monotonic() - t0 < 0.02


def test_stop_while_proven_stopped_sends_no_f7_but_after_motion_does():
    import io, json
    from unittest.mock import Mock
    from common.gimbal.mks_servo42_rs485 import RS485Bus
    from jetson.motion import serial_runtime
    log = io.StringIO()

    class SimBus(RS485Bus):
        def __post_init__(self):
            self._serial = SimPort(timeout=self.timeout, log=log)
    q = serial_runtime.ResidentSerialQueue(SimBus("sim", timeout=.05, max_retries=1), Mock(), addresses=(1, 3),
                                           max_firmware_runtime_ns=100_000_000)
    q.query_stopped()
    while q.tick():
        pass
    assert q.standing_proof_ns() is not None
    mark = len(log.getvalue().splitlines())
    assert q.request_stop()["stopped"] is True
    while q.tick():
        pass
    assert not any(json.loads(l)["func"] == "0xf7" for l in log.getvalue().splitlines()[mark:])
    q.fence.wire_completed[1] = time.monotonic_ns()      # a motion write after the proof
    assert q.standing_proof_ns() is None
    assert q.request_stop()["stopped"] is False
    while True:
        try:
            if not q.tick(): break
        except Exception: break
    assert any(json.loads(l)["func"] == "0xf7" for l in log.getvalue().splitlines()[mark:])
