"""tools/bench/set_microsteps.py against a fake MKS bus (no hardware)."""
import pytest

from tools.bench.set_microsteps import set_axis


class Bus:
    def __init__(self, enc=0, ms=16):
        self.enc = enc; self.ms = ms; self.steps = 42; self.sent = []
    def send_command(self, addr, func, payload=(), **kw):
        self.sent.append((addr, func, tuple(payload)))
        if func == 0x47: return bytes([2, 0, 0, 0, self.ms]) + bytes(29)
        if func == 0x31: return self.enc.to_bytes(6, 'big', signed=True)
        if func == 0x33: return self.steps.to_bytes(4, 'big', signed=True)
        if func == 0x84: self.ms = payload[0]; return b'\x01'
        if func == 0x92: self.enc = 0; self.steps = 0; return b'\x01'
        if func == 0xF5:
            self.enc = int.from_bytes(bytes(payload[3:7]), 'big', signed=True); return b'\x01'
        return b'\x01'


def test_sets_128_and_rezeroes_at_the_existing_zero():
    bus = Bus(enc=5)
    r = set_axis(bus, 1, 128, False, log=lambda *a: None, sleep=lambda s: None)
    assert r['result'] == 'set' and r['microsteps'] == 128 and r['encoder'] == 0 and r['steps'] == 0
    funcs = [f for _, f, _ in bus.sent]
    assert funcs.index(0x84) < funcs.index(0x92)


def test_refuses_pitch_a_and_far_from_zero_without_home_first():
    with pytest.raises(ValueError, match='pitch A'):
        set_axis(Bus(), 2, 128, True, sleep=lambda s: None)
    bus = Bus(enc=900)
    with pytest.raises(RuntimeError, match='home-first'):
        set_axis(bus, 3, 128, False, sleep=lambda s: None)
    assert not any(f in (0x84, 0x92, 0xF5) for _, f, _ in bus.sent)


def test_home_first_moves_to_zero_then_changes():
    bus = Bus(enc=900)
    r = set_axis(bus, 3, 128, True, sleep=lambda s: None)
    assert r['result'] == 'set' and (3, 0xF5) in [(a, f) for a, f, _ in bus.sent]
    assert set_axis(bus, 3, 128, False, sleep=lambda s: None)['result'] == 'already set'
