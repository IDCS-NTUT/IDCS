import csv
import json

import pytest

from jetson.tools import f5_response_sweep as sweep


class FakeBus:
    a_enabled = 0

    def __init__(self, *a):
        self.c = {1: 0, 2: 0, 3: 100}; self.cmds = []; self.stopped = []; self.rpms = []

    def counts(self, ad): return self.c[ad]

    def read(self, ad, func, n):
        assert func == 0x3A and ad == 2
        return bytes([FakeBus.a_enabled])

    def f5(self, ad, rpm, acc, target):
        self.cmds.append((ad, target)); self.rpms.append(rpm); self.c[ad] = target
        return bytes([rpm >> 8, rpm & 0xFF, acc])

    def multi_f5(self, cmds): raise AssertionError('B-only mode must not send the dual frame')
    def stop(self, ad): self.stopped.append(ad)


@pytest.fixture
def bus(monkeypatch):
    made = []
    def factory(*a):
        b = FakeBus(); made.append(b); return b
    monkeypatch.setattr(sweep, 'Bus', factory)
    return made


ARGS = ['--axis', 'pitch', '--pitch-motor', 'b', '--pitch-min-a', '-2048', '--pitch-max-a', '455',
        '--rates', '0.2', '--random-steps', '0', '--step-s', '0.2', '--settle-s', '0.2', '--acc', '50']


def test_b_only_commands_b_and_up_is_positive_b(tmp_path, bus):
    FakeBus.a_enabled = 0
    out = tmp_path / 'run.csv'
    assert sweep.main(ARGS + ['--out', str(out)]) == 0
    b = bus[0]
    assert {ad for ad, _ in b.cmds} == {3}
    rows = list(csv.DictReader(open(out)))
    up = [r for r in rows if float(r['cmd_rate_rad_s']) > 0.1]
    assert up and all(r['counts_b'] == '' for r in rows)
    first, last = int(rows[0]['counts']), max(int(r['counts']) for r in up)
    assert last > first                                  # + rate (up) raises B counts
    assert json.loads(out.with_suffix('.json').read_text())['ok']


def test_b_only_refuses_while_a_is_enabled(tmp_path, bus):
    FakeBus.a_enabled = 1
    with pytest.raises(SystemExit):
        sweep.main(ARGS + ['--out', str(tmp_path / 'run.csv')])
    assert bus[0].cmds == []


def test_speed_field_default_and_headroom(tmp_path, bus):
    FakeBus.a_enabled = 0
    assert sweep.main(ARGS + ['--out', str(tmp_path / 'a.csv')]) == 0
    assert max(bus[0].rpms) == 2 and min(bus[0].rpms) == 1           # 0.2 rad/s = 1.9 RPM -> 2; hold 1
    assert sweep.main(ARGS + ['--speed-scale', '1.5', '--speed-add-rpm', '1', '--out', str(tmp_path / 'b.csv')]) == 0
    assert max(bus[1].rpms) == 4 and min(bus[1].rpms) == 2           # round(2 x 1.5) + 1; hold 1 + 1


def test_chirp_plan_respects_rate_accel_and_swing():
    import math
    plan = sweep.chirp_plan(0.1, 5.0, 60.0, 1.0, 2.0, 0.10, 50.0)
    rates = [r for ph, r, _ in plan if ph == 'chirp']
    assert max(abs(r) for r in rates) <= 1.0
    accel = max(abs(b - a) * 50.0 for a, b in zip(rates, rates[1:]))
    assert accel <= 2.0 * 1.05                       # within the acceleration limit (sampling slack)
    angle, swing = 0.0, 0.0
    for r in rates:
        angle += r / 50.0; swing = max(swing, abs(angle))
    assert swing <= 0.12 and abs(rates[0]) < 1e-9 and abs(rates[-1]) < 0.01


def test_chirp_run_commands_b_only(tmp_path, bus):
    FakeBus.a_enabled = 0
    args = ['--axis', 'pitch', '--pitch-motor', 'b', '--pitch-min-a', '-2048', '--pitch-max-a', '455',
            '--rates', '1.0', '--chirp', '0.2,2,5', '--max-accel', '2', '--acc', '50', '--out', str(tmp_path / 'c.csv')]
    assert sweep.main(args) == 0
    assert {ad for ad, _ in bus[0].cmds} == {3}
