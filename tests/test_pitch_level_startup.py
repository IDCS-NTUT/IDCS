import json
import math
import sys
import types

import pytest

sys.path.insert(0, 'jetson/tools')
import pitch_level_startup as tool  # noqa: E402
from common.gimbal import pitch_level as pl  # noqa: E402

RPC = 2 * math.pi / 16384


class Rig:
    """Rigid pitch shaft: A raw counts (+ = down), B mirrored; drivers keep an F5 frame offset."""
    def __init__(self, start_up_deg, frame_offset=0, sag=0):
        self.raw_a = round(-math.radians(start_up_deg) / RPC)   # absolute, 0 = level
        self.zero = {2: 37, 3: -91}                              # arbitrary encoder origins
        self.frame_offset = frame_offset; self.sag = sag; self.stopped = []

    def enc(self, ad):
        return (self.raw_a if ad == 2 else -self.raw_a) - self.zero[ad]

    def up_rad(self):
        return -self.raw_a * RPC


def make_bus(rig):
    class Bus:
        def __init__(self, *a): pass
        def counts(self, ad): return rig.enc(ad)
        def read(self, ad, func, n):
            if func == 0x92:
                rig.zero[ad] = rig.raw_a if ad == 2 else -rig.raw_a; rig.frame_offset = 0; return b'\x01'
            if func in (0x3A, 0xF1): return b'\x01'
            raise AssertionError(hex(func))
        def multi_f5(self, cmds):
            (_, _, _, ta), (_, _, _, tb) = cmds
            new = ta + rig.zero[2] + rig.frame_offset + rig.sag
            assert abs((ta + rig.zero[2]) + (tb + rig.zero[3])) <= 1, 'A/B targets not mirrored'
            rig.raw_a = new
        def stop(self, ad): rig.stopped.append(ad)
    return Bus


def make_imu(rig):
    m = tool.ImuMount()
    class Imu:
        def __init__(self, *a): pass
        def average(self, seconds=1.0, hz=100):
            tilt = m.pitch_sign * rig.up_rad() * m.pitch_scale
            return [math.sin(tilt), 0.0, math.cos(tilt)], 0.0
    return Imu


def run(monkeypatch, tmp_path, rig):
    monkeypatch.setitem(sys.modules, 'f5_response_sweep', types.SimpleNamespace(Bus=make_bus(rig)))
    monkeypatch.setattr(tool, 'Mpu9255', make_imu(rig)); monkeypatch.setattr(tool.time, 'sleep', lambda s: None)
    rec = tmp_path / 'level.json'
    tool.main(['--record', str(rec)])
    return json.loads(rec.read_text())


def test_levels_from_4_deg_down_and_zeroes_encoders(monkeypatch, tmp_path):
    rig = Rig(-4.2, frame_offset=72)   # the bench state: F5 frame off by 72 counts before 92H
    r = run(monkeypatch, tmp_path, rig)
    assert r['result']['ok'] and abs(math.degrees(rig.up_rad())) <= 0.15
    assert rig.enc(2) == 0 and rig.enc(3) == 0 and rig.stopped == []
    assert [s['name'] for s in r['steps']][:4] == ['92H', 'null_move', 'imu_window', 'imu']


def test_refuses_far_from_level_without_moving(monkeypatch, tmp_path):
    rig = Rig(30.0); before = rig.raw_a
    with pytest.raises(SystemExit) as e:
        run(monkeypatch, tmp_path, rig)
    assert e.value.code == 3 and rig.raw_a == before and rig.stopped == [2, 3]
    assert not json.loads((tmp_path / 'level.json').read_text())['result']['ok']


def test_null_move_failure_stops(monkeypatch, tmp_path):
    rig = Rig(-4.2, sag=72)            # every F5 moves 1.6 deg: what we saw on the bench
    with pytest.raises(SystemExit) as e:
        run(monkeypatch, tmp_path, rig)
    assert e.value.code == 2 and rig.stopped == [2, 3]


def test_record_never_overwritten(monkeypatch, tmp_path):
    (tmp_path / 'level.json').write_text('{}')
    with pytest.raises(SystemExit):
        run(monkeypatch, tmp_path, Rig(0.0))
    assert (tmp_path / 'level.json').read_text() == '{}'
