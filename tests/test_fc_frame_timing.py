import json
import sys

import pytest

sys.path.insert(0, 'jetson/tools')
import fc_frame_timing as tool  # noqa: E402


class Bus:
    """Drivers busy for `busy_ms` after an FC frame; a read inside that window gets no reply."""
    def __init__(self, busy_ms=6.0, drift=0):
        self.busy_ms, self.drift, self.now, self.busy_until = busy_ms, drift, 0.0, -1.0
        self.counts_ = {2: 100, 3: -100}; self.stopped = []

    def clock(self): return self.now
    def sleep(self, s): self.now += s
    @staticmethod
    def frame(addr, func, data=b''):
        body = bytes([0xFA, addr, func]) + bytes(data); return body + bytes([sum(body) & 0xFF])

    def read(self, addr, func, n):
        if func == 0x40:
            return bytes([0x11, 1, 0, 8, 0x10]) if addr != 1 else bytes([0x13, 1, 0, 8, 0x10])
        raise AssertionError

    def counts(self, addr):
        self.now += 0.0015; return self.counts_[addr]

    def multi_f5(self, cmds):
        self.now += 0.0045; self.busy_until = self.now + self.busy_ms / 1000.0
        self.counts_[2] += self.drift

    def _tx(self, frame, need, timeout=0.05):
        if self.now < self.busy_until:
            self.now += timeout; return b''
        self.now += 0.0015
        v = self.counts_[frame[1]].to_bytes(6, 'big', signed=True)
        body = bytes([0xFB, frame[1], 0x31]) + v; return body + bytes([sum(body) & 0xFF])

    def stop(self, addr): self.stopped.append(addr)


def run(tmp_path, bus, *extra):
    out = tmp_path / 'fc.json'
    code = tool.main(['--out', str(out), '--repeats', '5', *extra], bus=bus, clock=bus.clock, sleep=bus.sleep)
    return code, json.loads(out.read_text())


def test_finds_the_processing_time_and_versions(tmp_path):
    code, rec = run(tmp_path, Bus(busy_ms=6.0))
    assert code == 0 and rec['shortest_reliable_delay_ms'] == 6.0
    assert rec['versions']['1']['hardware'] == 'S57D_485' and rec['versions']['2']['firmware'] == '1.0.8'


def test_moving_motor_aborts_with_f7(tmp_path):
    code, rec = run(tmp_path, Bus(drift=30))
    assert code == 2 and not rec['ok']


def test_never_overwrites(tmp_path):
    (tmp_path / 'fc.json').write_text('{}')
    with pytest.raises(SystemExit):
        run(tmp_path, Bus())
