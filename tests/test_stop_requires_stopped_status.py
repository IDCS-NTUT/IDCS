"""Bench 2026-11-30: soft mode counted pitch B's F1 0x04 (full speed) as stopped; request_stop then skipped F7 and
B ran on to its F5 limit target (+45 deg). Only 0x01 is stopped; a moving status after a stop re-sends F7."""
from common import soft_check
from tests.test_serial_runtime_fence import service_fixture


def queue_with(monkeypatch, status_for):
    """status_for(address, f1_count) -> F1 reply byte; every other function answers 0x01."""
    from jetson.motion.serial_runtime import ResidentSerialQueue
    monkeypatch.setattr(soft_check, 'strict', lambda: False)
    warnings = []
    monkeypatch.setattr(soft_check, 'check', lambda tag, message: warnings.append((tag, message)))
    service, fence, permission, clock, bus, execution = service_fixture(monkeypatch)
    execution.admit = lambda command: None
    counts = {}
    plain = bus.send_command

    def send_command(address, function, payload, **kwargs):
        reply = plain(address, function, payload, **kwargs)
        if function == 0xF1:
            counts[address] = counts.get(address, 0) + 1
            return status_for(address, counts[address])
        return reply
    bus.send_command = send_command
    owner = ResidentSerialQueue(bus, execution, addresses=(1, 3), max_firmware_runtime_ns=100_000_000,
                                clock=lambda: clock[0])
    return owner, bus, warnings


def drain(owner):
    for _ in range(100):
        if not owner.tick():
            return
    raise AssertionError('queue did not drain')


def calls(bus):
    return [(address, function) for address, function, *_ in bus.calls]


def test_moving_status_is_no_stop_proof_so_request_stop_sends_f7(monkeypatch):
    owner, bus, warnings = queue_with(monkeypatch, lambda address, n: b'\x04' if address == 3 else b'\x01')
    owner.query_stopped(); drain(owner)
    assert set(owner.stopped_samples) == {1}           # 0x04 is not stopped, in soft mode too
    assert any(tag == 'f1_moving' and 'address 3' in message for tag, message in warnings)
    assert owner.standing_proof_ns() is None
    receipt = owner.request_stop()
    assert receipt == dict(authority_revoked=True, stopped=False)  # the F7 path, not the proof shortcut
    drain(owner)
    assert (1, 0xF7) in calls(bus) and (3, 0xF7) in calls(bus)


def test_moving_after_a_stop_resends_f7_until_stopped(monkeypatch):
    # Pitch B keeps reporting full speed for its first two reads after the stop (first F7 lost on the bus).
    owner, bus, warnings = queue_with(monkeypatch, lambda address, n: b'\x04' if address == 3 and n <= 2 else b'\x01')
    owner.request_stop(); drain(owner)
    sequence = [c for c in calls(bus) if c[0] == 3]
    assert sequence[:2] == [(3, 0xF7), (3, 0xF1)]
    assert sequence.count((3, 0xF7)) == 3                # first stop + one re-send per moving read
    for i, c in enumerate(sequence[1:-1], 1):            # every re-send goes out before the next status read
        if c == (3, 0xF1) and i + 1 < len(sequence) and sequence[i + 1][1] == 0xF7:
            assert sequence[i + 2] == (3, 0xF1)
    assert set(owner.stopped_samples) == {1, 3}
    assert not owner.stop_pending and owner.standing_proof_ns() is not None


def test_hold_only_pause_escalates_to_f7_when_a_motor_moves(monkeypatch):
    owner, bus, warnings = queue_with(monkeypatch, lambda address, n: b'\x04' if address == 3 and n == 1 else b'\x01')
    owner.interrupt_motion(f7=False); drain(owner)
    assert (1, 0xF7) not in calls(bus)                   # stopped motors get no F7 on a hold-only pause
    assert (3, 0xF7) in calls(bus)
    assert set(owner.stopped_samples) == {1, 3}


def test_f7_resends_are_bounded_then_warn(monkeypatch):
    owner, bus, warnings = queue_with(monkeypatch, lambda address, n: b'\x04' if address == 3 else b'\x01')
    owner.request_stop(); drain(owner)
    assert calls(bus).count((3, 0xF7)) == 1 + owner.F7_RESEND_LIMIT
    assert any(tag == 'stop_unconfirmed' for tag, _ in warnings)
    assert 3 not in owner.stopped_samples and owner.standing_proof_ns() is None


def test_stopped_motors_get_no_extra_f7(monkeypatch):
    owner, bus, warnings = queue_with(monkeypatch, lambda address, n: b'\x01')
    owner.request_stop(); drain(owner)
    assert calls(bus).count((1, 0xF7)) == 1 and calls(bus).count((3, 0xF7)) == 1
    assert not any(tag in ('f1_moving', 'stop_unconfirmed') for tag, _ in warnings)


def test_failed_f7_write_is_not_resent(monkeypatch):
    # A port error on F7 is a serial fault for the owner to latch; re-sending is only for frames lost on the line.
    import pytest
    owner, bus, warnings = queue_with(monkeypatch, lambda address, n: b'\x04' if address == 3 else b'\x01')
    wrapped = bus.send_command

    def failing(address, function, payload, **kwargs):
        if function == 0xF7 and address == 3:
            bus.calls.append((address, function, tuple(payload), kwargs))
            raise OSError('F7 stop failed')
        return wrapped(address, function, payload, **kwargs)
    bus.send_command = failing
    owner.request_stop()
    for _ in range(100):
        try:
            if not owner.tick():
                break
        except OSError:
            pass
    assert calls(bus).count((3, 0xF7)) == 1
    assert any(tag == 'stop_unconfirmed' for tag, _ in warnings)
    assert 3 not in owner.stopped_samples
