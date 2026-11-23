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
