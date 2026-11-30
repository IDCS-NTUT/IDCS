"""Operations > Pitch level (IMU) (user 2026-11-30: "IMU leveling in menu"): pitch 0 = level by the stage IMU from
the next Enable on. No motion and no driver write: a per-boot offset on the envelope's pitch zero."""
import math
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from common import soft_check
from common.resident_hil import read_pitch_level, write_pitch_level

ENVELOPE = Path('deploy/hil/envelope-yaw-b-20261129-ms128.json')


def test_level_file_is_per_boot_and_bounded(tmp_path):
    assert read_pitch_level('boot-a', tmp_path) is None
    write_pitch_level('boot-a', 0.06, tilt_rad=0.04, reading_rad=0.10, directory=tmp_path)
    assert read_pitch_level('boot-a', tmp_path)['offset_rad'] == pytest.approx(0.06)
    assert read_pitch_level('boot-b', tmp_path) is None          # another power-up: the driver zero moved
    with pytest.raises(ValueError):
        write_pitch_level('boot-a', 0.9, tilt_rad=0.0, reading_rad=0.9, directory=tmp_path)


def test_panel_grant_applies_the_level_to_the_pitch_zero_only(monkeypatch, tmp_path):
    from dataclasses import replace
    from common import hil_timing
    from tests.test_resident_hil import fixture, physical
    saved = hil_timing._current[1]
    hil_timing._current[1] = replace(saved, strict_checks=False)
    f = fixture(monkeypatch)
    try:
        physical(f)
        plain = f.transaction.issue_panel_grant((f.profile,), ENVELOPE, record=True, directory=tmp_path)
        write_pitch_level(f.transaction.boot_id, 0.06, tilt_rad=0.04, reading_rad=0.10, directory=tmp_path)
        level = f.transaction.issue_panel_grant((f.profile,), ENVELOPE, directory=tmp_path)
        zeros = lambda g: {a.axis: a.zero_rad for a in g.envelope.axes}
        assert zeros(plain) == {'yaw': 0.0, 'pitch': 0.0}
        assert zeros(level) == {'yaw': 0.0, 'pitch': pytest.approx(0.06)}
    finally:
        hil_timing._current[1] = saved; f.transaction.close()


class _Bus:
    def __init__(self, counts): self.counts = counts; self.calls = []; self.closed = False

    def send_command(self, address, function, payload, **kwargs):
        self.calls.append((address, function))
        assert function == 0x31                                 # read only: no 92H, no F3, no motion
        return self.counts.to_bytes(6, 'big', signed=True)

    def close(self): self.closed = True


def _owner(monkeypatch, bus):
    from jetson.motion.hil_serial import HilSerialOwner
    monkeypatch.setattr(soft_check, 'strict', lambda: False)
    owner = HilSerialOwner(capable=True, bus_factory=lambda: bus, grant_reader=lambda: None, boot_id='boot',
                           clock=lambda: 0)
    owner.panel_test_passed = lambda: True
    axis = lambda name, address: NS(axis=name, address=address, counts_per_rev=16384, gear_ratio=1.0,
                                    feedback_sign=-1, zero_rad=0.02)
    owner.grant = NS(grant_id='panel-test', envelope=NS(axes=[axis('yaw', 1), axis('pitch', 3)]))
    return owner


def test_serial_owner_reads_the_pitch_encoder_only(monkeypatch):
    bus = _Bus(1000)
    owner = _owner(monkeypatch, bus)
    state = owner.pitch_level()
    assert bus.calls == [(3, 0x31)] and bus.closed
    raw = state['pitch_level_raw']
    assert raw['address'] == 3 and raw['counts'] == 1000
    assert raw['raw_rad'] == pytest.approx(-1000 * 2 * math.pi / 16384)   # before any zero
    owner.panel_test_passed = lambda: False
    with pytest.raises(ValueError, match='panel check'):
        owner.pitch_level()
    monkeypatch.setattr(soft_check, 'strict', lambda: True)
    owner.panel_test_passed = lambda: True
    with pytest.raises(ValueError, match='soft-mode'):
        owner.pitch_level()


def _menu(tmp_path, raw_rad=0.10, serial_error=None):
    from jetson.runtime_menu import RuntimeMenuActions
    menu = RuntimeMenuActions.__new__(RuntimeMenuActions)
    revoked = []

    def pitch_level():
        if serial_error: raise serial_error
        return dict(pitch_level_raw=dict(raw_rad=raw_rad))
    menu.hardware_sim_profile = object()
    menu.status = lambda: dict(busy=None, selection=dict(backend='real'), hil=dict(state='HIL READY'))
    menu.request_backend = lambda backend, source=None: revoked.append(backend) or (True, '')
    menu.transaction = NS(serial=NS(pitch_level=pitch_level), boot_id='boot')
    menu.envelope_path = ENVELOPE; menu.grant_directory = tmp_path
    return menu, revoked


def test_menu_action_stores_the_encoder_minus_imu_offset(tmp_path):
    menu, revoked = _menu(tmp_path)
    ok, message = menu.pitch_level(tilt_reader=lambda: 0.04)
    assert ok and 'level' in message and revoked == ['disabled']     # HIL revoked first
    assert read_pitch_level('boot', tmp_path)['offset_rad'] == pytest.approx(0.06)
    # With that zero the same encoder reads the IMU tilt: reading = raw - offset = 0.04.
    assert 0.10 - read_pitch_level('boot', tmp_path)['offset_rad'] == pytest.approx(0.04)


def test_menu_action_refuses_far_from_level_moving_or_without_a_reading(tmp_path):
    menu, _ = _menu(tmp_path)
    ok, message = menu.pitch_level(tilt_reader=lambda: math.radians(30))
    assert not ok and 'near level' in message and read_pitch_level('boot', tmp_path) is None

    def moving():
        raise ValueError('stage moving (0.30 rad/s): let it settle and try again')
    ok, message = menu.pitch_level(tilt_reader=moving)
    assert not ok and 'moving' in message
    menu, _ = _menu(tmp_path, serial_error=RuntimeError('HIL motion is admitted: revoke HIL first'))
    ok, message = menu.pitch_level(tilt_reader=lambda: 0.0)
    assert not ok and 'revoke HIL' in message and read_pitch_level('boot', tmp_path) is None


def test_command_and_panel_menu():
    from common.operator_commands import OperatorCommand, parse_command
    assert parse_command(OperatorCommand('pitch_level').to_json()).command == 'pitch_level'
    source = Path('rpi/operator_display.py').read_text()
    assert "Page('Pitch level (IMU)'" in source and "OperatorCommand('pitch_level')" in source
    assert "if command.command=='pitch_level':return self.runtime.pitch_level()" in Path(
        'jetson/resident_operator.py').read_text()
    assert "action=='pitch_level'" in Path('tools/resident_hil_serial.py').read_text()


def test_a_changed_axis_zero_discards_the_sent_targets():
    from jetson.motion.hil_backend import RealMotionBackend
    serial = NS()
    axes = [NS(address=1, zero_rad=0.0), NS(address=3, zero_rad=0.0)]
    backend = NS(serial=serial, grant=NS(envelope=NS(axes=axes)))
    RealMotionBackend._sent_targets(backend)[3] = 0.15
    assert RealMotionBackend._sent_targets(backend) == {3: 0.15}      # same frame: kept
    axes[1] = NS(address=3, zero_rad=0.06)                              # Pitch level moved the zero
    assert RealMotionBackend._sent_targets(backend) == {}


def test_stage_tilt_refuses_a_moving_stage_and_a_silent_stream(monkeypatch):
    import json, zmq
    from jetson.motion import imu_sampler
    ctx = zmq.Context.instance(); pub = ctx.socket(zmq.PUB); port = pub.bind_to_random_port('tcp://127.0.0.1')
    import threading, time
    stop = threading.Event()

    def publish(gyro):
        while not stop.is_set():
            pub.send_string(json.dumps(dict(t_ns=0, acc=[0.0, 0.0, 1.0], gyro=gyro))); time.sleep(0.005)
    try:
        t = threading.Thread(target=publish, args=([0.0, 0.0, 0.001],), daemon=True); t.start()
        tilt = imu_sampler.stage_tilt(f'tcp://127.0.0.1:{port}', 0.3)
        assert abs(tilt) < 0.2
        stop.set(); t.join(); stop.clear()
        t = threading.Thread(target=publish, args=([0.0, 0.0, 0.4],), daemon=True); t.start()
        with pytest.raises(ValueError, match='moving'):
            imu_sampler.stage_tilt(f'tcp://127.0.0.1:{port}', 0.3)
        stop.set(); t.join()
        with pytest.raises(ValueError, match='samples'):
            imu_sampler.stage_tilt(f'tcp://127.0.0.1:{port}', 0.1, timeout_s=0.3)
    finally:
        stop.set(); pub.close(0)
