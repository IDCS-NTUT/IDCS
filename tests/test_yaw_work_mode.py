import pytest

from tools.bench import yaw_work_mode as ywm


class FakeBus:
    def __init__(self, mode=4, drift=0):
        self.mode, self.enc, self.drift, self.sent = mode, 120, drift, []

    def send_command(self, addr, func, payload, **_):
        self.sent.append((addr, func, tuple(payload)))
        if func == 0x47:
            p = bytearray(34); p[0] = self.mode; p[4] = 128; return p
        if func == 0x31:
            return self.enc.to_bytes(6, 'big', signed=True)
        if func == 0x82:
            self.mode = payload[0]; return b'\x01'
        if func == 0xF5:
            self.enc += self.drift; return b'\x01'
        raise AssertionError(hex(func))


def test_sets_vfoc_on_yaw_only_and_holds():
    bus = FakeBus()
    out = ywm.set_mode(bus, 'vfoc', sleep=lambda s: None)
    assert out['mode_name'] == 'SR_vFOC' and out['result'] == 'set' and out['other_param_bytes_changed'] == []
    assert {a for a, *_ in bus.sent} == {1}
    assert (1, 0x82, (5,)) in bus.sent
    assert ywm.set_mode(bus, 'vfoc', sleep=lambda s: None)['result'] == 'already set'
    assert ywm.set_mode(bus, 'close', sleep=lambda s: None)['mode_name'] == 'SR_CLOSE'


def test_refuses_other_addresses_pulse_modes_and_a_moving_hold():
    with pytest.raises(ValueError):
        ywm.set_mode(FakeBus(), 'vfoc', addr=2, sleep=lambda s: None)
    with pytest.raises(RuntimeError, match='not a serial closed-loop mode'):
        ywm.set_mode(FakeBus(mode=2), 'vfoc', sleep=lambda s: None)
    with pytest.raises(RuntimeError, match='hold moved'):
        ywm.set_mode(FakeBus(drift=40), 'vfoc', sleep=lambda s: None)
