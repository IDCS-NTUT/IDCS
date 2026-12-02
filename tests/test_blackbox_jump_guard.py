"""Black box + position-jump guard (user 2026-12-02: yaw spins of >= 90 deg at the demonstration and in run M, 2026-11-30
12:23:39, left no bus-level evidence; the published yaw moved 3.46 rad between two samples 13 ms apart)."""
import json
import time
from types import SimpleNamespace as NS

import pytest

from common import soft_check
from common.blackbox import BlackBox
from common.gimbal.mks_servo42_rs485 import RS485Bus
from tools.hil_rehearsal import SimPort


class Clock:
    def __init__(self): self.now = 1_000_000_000_000

    def __call__(self): return self.now

    def advance_ms(self, ms): self.now += int(ms * 1e6)


def box(tmp_path, clock=None, **kw):
    clock = clock or Clock()
    return BlackBox('serial', directory=tmp_path, clock=clock, wall=lambda: 1_796_012_619_664_000_000 + clock.now, **kw), clock


# ---- the ring ------------------------------------------------------------------------------------------------------
def test_ring_keeps_only_the_window_and_dump_writes_it(tmp_path):
    b, clock = box(tmp_path, window_s=1.0)
    for i in range(30):
        b.record('read', addr=1, pos=i * 0.01)
        clock.advance_ms(100)
    kept = b.snapshot()
    assert 9 <= len(kept) <= 11 and kept[0]['t_ns'] >= clock.now - 1_100_000_000
    path = b.dump('test event', axis='yaw', step_rad=-3.46)
    body = json.loads(open(path).read())
    assert body['reason'] == 'test event' and body['axis'] == 'yaw' and body['name'] == 'serial'
    assert [e['kind'] for e in body['events']] == ['read'] * len(kept)
    assert path.endswith('-serial.json') and not list(tmp_path.glob('*.tmp'))


def test_dumps_are_rate_limited_pruned_and_never_raise(tmp_path):
    b, clock = box(tmp_path, keep=3, min_dump_interval_s=5.0)
    first = b.dump('a')
    assert b.dump('b') == first and b.dumps == 1          # inside the interval: no second file
    for _ in range(5):
        clock.advance_ms(6000); b.dump('later')
    assert b.dumps == 6 and len(list(tmp_path.glob('*-serial.json'))) == 3
    blocked = tmp_path / 'file-not-dir'; blocked.write_text('x')
    bad = BlackBox('bridge', directory=blocked / 'sub')    # mkdir under a regular file fails
    assert bad.dump('cannot write') is None and 'Error' in bad.last_error
    with pytest.raises(ValueError):
        b.record('read', kind='x')                         # reserved field names are the box's own


def test_bus_tap_records_raw_frames_and_failed_replies(tmp_path):
    b, clock = box(tmp_path)

    class SimBus(RS485Bus):
        def __post_init__(self): self._serial = SimPort(timeout=self.timeout)
    bus = SimBus('sim', timeout=.02, max_retries=0)
    bus.tap = b.bus_tap
    assert bus.send_command(1, 0xF1, [], response_expected=True, expected_response_len=1) == b'\x01'
    with pytest.raises(TimeoutError):
        bus.send_command(9, 0xF1, [], response_expected=True, expected_response_len=1)   # nobody answers
    bus.send_multi_command_frame([(1, 0xF5, [0, 5, 230, 0, 0, 0, 100])])
    events = b.snapshot()
    kinds = [(e['kind'], e['addr'], e['func']) for e in events]
    assert kinds[:2] == [('tx', 1, 0xF1), ('rx', 1, 0xF1)]
    assert events[0]['hex'] == 'fa01f1' + format((0xFA + 1 + 0xF1) & 0xFF, '02x')
    assert ('tx', 9, 0xF1) in kinds and ('rxerr', 9, 0xF1) in kinds
    assert next(e for e in events if e['kind'] == 'rxerr')['note'].startswith('TimeoutError')
    last = events[-1]
    assert last['kind'] == 'tx' and last['addr'] is None and last['func'] == 0xFC and len(last['hex']) == 104


def test_a_raising_tap_is_dropped_not_propagated():
    class SimBus(RS485Bus):
        def __post_init__(self): self._serial = SimPort(timeout=.02)
    bus = SimBus('sim', timeout=.02, max_retries=0)
    calls = []

    def bad(*args):
        calls.append(args); raise RuntimeError('recorder broke')
    bus.tap = bad
    assert bus.send_command(1, 0xF1, [], response_expected=True, expected_response_len=1) == b'\x01'
    assert len(calls) == 1 and bus.tap is None


# ---- the guard on the serial owner --------------------------------------------------------------------------------
def owner_with_box(monkeypatch, tmp_path):
    from jetson.motion.hil_serial import HilSerialOwner
    monkeypatch.setattr(soft_check, 'strict', lambda: False)
    b, clock = box(tmp_path)
    owner = HilSerialOwner(capable=True, bus_factory=lambda: None, grant_reader=lambda: None, boot_id='boot',
                           clock=clock, blackbox=b)
    axis = lambda name, address: NS(axis=name, address=address)
    owner.grant = NS(grant_id='g', envelope=NS(axes=[axis('yaw', 1), axis('pitch', 3)]))
    return owner, b, clock


def read(owner, clock, position, ms=13, address=1):
    clock.advance_ms(ms)
    owner._publish_position(address, clock(), position, 0.0)


def test_normal_motion_never_trips(monkeypatch, tmp_path):
    owner, b, clock = owner_with_box(monkeypatch, tmp_path)
    pos = 0.0
    for _ in range(200):                                    # 0.5 rad/s tracking, 0.041 rad worst recorded step
        pos += 0.0100 if _ % 7 else 0.041
        read(owner, clock, pos, ms=20)
    assert owner.fault is None and owner.position_jump is None and b.dumps == 0


def test_the_run_m_jump_stops_hil_and_saves_the_evidence(monkeypatch, tmp_path):
    owner, b, clock = owner_with_box(monkeypatch, tmp_path)
    for p in (0.3341, 0.3341, 0.3352, 0.3352):              # run M samples before the event, 2026-11-30 12:23:39
        read(owner, clock, p)
    assert owner.fault is None
    b.bus_tap('tx', 1, 0xF5, bytes.fromhex('fa01f500260ce6fffff3f60a'))
    read(owner, clock, -3.1313)                             # 13 ms later
    assert owner.fault.startswith('yaw position jumped -3.47 rad in 13 ms')
    jump = owner.status()['position_jump']
    assert jump['axis'] == 'yaw' and jump['step_rad'] == pytest.approx(-3.4665, abs=1e-3) and jump['black_box']
    body = json.loads(open(jump['black_box']).read())
    assert body['axis'] == 'yaw' and any(e['kind'] == 'tx' and e['func'] == 0xF5 for e in body['events'])
    assert [e['pos'] for e in body['events'] if e['kind'] == 'read'][-2:] == [0.3352, -3.1313]
    assert owner.status()['black_box']['dumps'] == 1


def test_gaps_scale_the_allowance_but_not_without_bound(monkeypatch, tmp_path):
    owner, b, clock = owner_with_box(monkeypatch, tmp_path)
    read(owner, clock, 0.0)
    read(owner, clock, 0.5, ms=2000)                        # 0.25 rad/s across a 2 s bus gap: motion, fine
    assert owner.fault is None
    read(owner, clock, 4.5, ms=2000)                        # 2 rad/s average: allowance is capped at dt = 1 s
    assert owner.fault and 'jumped +4.00 rad in 2000 ms' in owner.fault


def test_hand_turns_after_a_stop_and_first_readings_are_not_judged(monkeypatch, tmp_path):
    owner, b, clock = owner_with_box(monkeypatch, tmp_path)
    read(owner, clock, 0.0)                                 # the first reading has nothing to compare with
    owner.stop_requested_ns = clock()                       # revoked: the user turns the camera by hand (Yaw home)
    read(owner, clock, 3.0, ms=100)
    assert owner.fault is None and b.dumps == 0
    owner.stop_requested_ns = None; owner.yaw_released = True
    read(owner, clock, -3.0, ms=100)
    assert owner.fault is None
    owner.yaw_released = False
    owner._drop_bus('replugged'); owner.fault = None
    read(owner, clock, 3.0, ms=100)                         # a dropped bus forgets the last reading
    assert owner.fault is None


def test_pitch_jump_stops_too_and_one_enable_clears_it(monkeypatch, tmp_path):
    owner, b, clock = owner_with_box(monkeypatch, tmp_path)
    read(owner, clock, 0.1, address=3); read(owner, clock, 0.9, address=3, ms=20)
    assert owner.fault.startswith('pitch position jumped +0.80 rad')
    owner.fault = None                                      # authorize()/activate() do this in soft mode (nothing latches)
    read(owner, clock, 0.91, address=3, ms=20)
    assert owner.fault is None                              # the new reading is the baseline; no second trip


def test_end_to_end_on_the_simulated_bus(monkeypatch, tmp_path):
    """A driver whose position teleports mid-run (the run M signature) while the owner polls it."""
    from jetson.control.resident import ResidentControlProfile
    from jetson.motion.hil_serial import HilSerialOwner
    from tests.test_resident_hil import envelope, grant
    from tools.resident_hil_serial import dispatch

    class SimBus(RS485Bus):
        def __post_init__(self): self._serial = SimPort(addresses=tuple(envelope().addresses), timeout=self.timeout)
    g = grant(ResidentControlProfile(acceleration_limit=20.), now=time.monotonic_ns())
    b = BlackBox('serial', directory=tmp_path, min_dump_interval_s=0.0)
    owner = HilSerialOwner(capable=True, bus_factory=lambda: SimBus('sim', timeout=.05, max_retries=5),
                           grant_reader=lambda: g, boot_id='boot', clock=time.monotonic_ns, session='serial', blackbox=b)
    dispatch(owner, dict(action='authorize', body=g.grant_id))
    end = time.monotonic() + 0.4
    while time.monotonic() < end:                           # feedback rounds publish a position for yaw
        owner.tick()
    assert owner.fault is None and 1 in owner.feedback
    port = owner._bus._serial
    port.drv[1]['pos'] += 9000.0                            # ~3.4 rad of encoder counts at 16384/turn, instantly
    port.drv[1]['target'] = round(port.drv[1]['pos'])
    end = time.monotonic() + 1.0
    while owner.fault is None and time.monotonic() < end:
        owner.tick()
    assert owner.fault and 'position jumped' in owner.fault
    body = json.loads(open(owner.position_jump['black_box']).read())
    kinds = {e['kind'] for e in body['events']}
    assert {'tx', 'rx', 'read'} <= kinds                    # raw frames and readings, both in the evidence


# ---- the bridge side and the recorder -----------------------------------------------------------------------------
def test_bridge_dumps_once_per_serial_report_and_not_for_old_ones(tmp_path):
    from jetson.motion.hil_backend import RealMotionBackend as HilBackend
    b, clock = box(tmp_path)
    b.name = 'bridge'
    report = dict(wall_ns=111, message='yaw position jumped -3.47 rad in 13 ms')
    backend = NS(status_cache=dict(position_jump=report), _jump_seen=False, blackbox=b)
    HilBackend._check_serial_jump(backend)                   # first status adopts an old report: no dump
    assert b.dumps == 0 and backend._jump_seen == 111
    HilBackend._check_serial_jump(backend)
    assert b.dumps == 0
    backend.status_cache = dict(position_jump=dict(report, wall_ns=222))
    HilBackend._check_serial_jump(backend)
    HilBackend._check_serial_jump(backend)
    assert b.dumps == 1
    assert json.loads(open(b.last_path).read())['serial_jump']['wall_ns'] == 222
    backend.status_cache = NS()                              # not a dict (test doubles): ignored
    HilBackend._check_serial_jump(backend)


def test_recorder_auto_start_config_and_service(tmp_path):
    from tools.flight_recorder import RecorderConfig
    section = dict(root=str(tmp_path), streams=[dict(name='pose', endpoint='tcp://127.0.0.1:25558')])
    assert RecorderConfig.from_mapping(dict(recorder=section)).auto_start is False
    assert RecorderConfig.from_mapping(dict(recorder=dict(section, auto_start=True))).auto_start is True
    with pytest.raises(ValueError):
        RecorderConfig.from_mapping(dict(recorder=dict(section, auto_start='yes')))
    import yaml
    jetson = yaml.safe_load(open('configs/resident/recorder_jetson.yaml'))
    assert jetson['recorder']['auto_start'] is True
    assert 'auto_start' not in yaml.safe_load(open('configs/resident/recorder_pc.yaml'))['recorder']
