import csv
import json
import math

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
    class Clock:
        now = 1.0

        def monotonic(self):
            self.now += 1e-6
            return self.now

        def monotonic_ns(self):
            return round(self.monotonic() * 1e9)

        def sleep(self, seconds):
            self.now += seconds

    monkeypatch.setattr(sweep, 'time', Clock())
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


def test_speed_field_at_128_microsteps(tmp_path, bus):
    FakeBus.a_enabled = 0
    out = tmp_path / 'ms128.csv'
    assert sweep.main(ARGS + ['--microsteps', '128', '--speed-scale', '1.5', '--speed-add-rpm', '1',
                              '--out', str(out)]) == 0
    assert max(bus[0].rpms) == 30 and min(bus[0].rpms) == bus[0].rpms[-1] == 9
    with out.open(newline='') as stream:
        row = next(csv.DictReader(stream))
    assert float(row['cmd_rate_encoded_rad_s']) == pytest.approx(15 / 8 * 2 * math.pi / 60)
    assert int(row['f5_speed_field']) == 30 and float(row['f5_speed_rpm']) == 3.75
    assert json.loads(out.with_suffix('.json').read_text())['speed_unit_rpm'] == 0.125


def test_limit_mode_uses_one_speed_unit_as_motion_threshold(tmp_path, bus, monkeypatch):
    # Keep the fake encoder still while observing which target the sweep selects.
    monkeypatch.setattr(FakeBus, 'counts', lambda self, ad: 0)
    args = ['--axis', 'yaw', '--rates', '0.05', '--random-steps', '0', '--step-s', '0.1',
            '--settle-s', '0.1', '--target-mode', 'limit']
    for microsteps in (16, 128):
        assert sweep.main(args + ['--microsteps', str(microsteps), '--out', str(tmp_path / f'{microsteps}.csv')]) == 0
    target_limit = round(90 / 360 * sweep.CPR) - round(sweep.CPR / 360)
    assert all(abs(target) < target_limit for _, target in bus[0].cmds)
    assert {target for _, target in bus[1].cmds} >= {-target_limit, target_limit}


def test_chirp_plan_respects_rate_accel_and_swing():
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


def test_stepped_sine_dwell_bounds():
    plan = sweep.stepped_sine_plan([0.25, 1, 4], 4, 0.2, 2.0, 0.10, 0.5)
    assert [dwell[3] for dwell in plan[::2]] == [0.25, 1, 4]
    assert plan[1::2] == [('settle', 0, 0.5, None)] * 3
    for phase, amplitude, duration, f in plan[::2]:
        assert phase == 'sine'
        assert duration * f == 4
        assert 0 < amplitude <= 0.2
        assert amplitude * (2 * math.pi * f) <= 2.0
        assert 2 * amplitude / (2 * math.pi * f) <= 0.10


def test_stepped_sine_records_frequency_and_phase_through_each_dwell(tmp_path, bus):
    FakeBus.a_enabled = 0
    out = tmp_path / 'stepped.csv'
    assert sweep.main(ARGS + ['--stepped-sine', '1,2', '--sine-cycles', '3', '--microsteps', '128',
                              '--out', str(out)]) == 0
    assert {ad for ad, _ in bus[0].cmds} == {3}
    with out.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert {row['profile'] for row in rows} == {'stepped_sine'}
    assert {row['setting_id'] for row in rows if row['phase'] == 'sine'} == {'0', '2'}
    for f in (1, 2):
        dwell = [row for row in rows if row['excitation_freq_hz'] and float(row['excitation_freq_hz']) == f]
        assert dwell and float(dwell[-1]['phase_elapsed_s']) * f == pytest.approx(3, abs=0.05)
        for row in dwell:
            expected = float(row['rate_setting_rad_s']) * math.sin(2 * math.pi * f * float(row['phase_elapsed_s']))
            assert float(row['cmd_rate_rad_s']) == pytest.approx(expected, abs=1e-4)
    assert all(row['excitation_freq_hz'] == '' for row in rows if row['phase'] == 'settle')


@pytest.mark.parametrize('extra', [
    ['--stepped-sine', '0'],
    ['--stepped-sine', '1,7'],
    ['--stepped-sine', 'bad'],
    ['--stepped-sine', '2', '--sine-cycles', '2'],
    ['--stepped-sine', '2', '--chirp', '0.2,2,5'],
    ['--microsteps', '127'],
])
def test_invalid_excitation_is_rejected_before_opening_bus(tmp_path, bus, extra):
    with pytest.raises(SystemExit) as error:
        sweep.main(ARGS + extra + ['--out', str(tmp_path / 'bad.csv')])
    assert error.value.code == 2
    assert bus == []
