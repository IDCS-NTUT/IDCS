"""Operations > Yaw home (user 2026-11-26: "it should be an easy operation"), and the soft-mode F5 frame bound.

Bench 2026-11-26: after the yaw coupling repair (shaft turned while de-energized) the yaw driver's F5 position frame
was ~3000 counts (~66 deg motor) apart from its encoder; a HIL enable then moved yaw 1331 counts on a hold and soft
mode only warned. No hardware here: recording buses and fakes.
"""
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from common import hil_timing
from common.operator_commands import CommandError, OperatorCommand, parse_command
from jetson.motion.hil_serial import HilSerialOwner


@pytest.fixture
def soft():
    before = hil_timing._current[1]
    hil_timing._current[1] = replace(before, strict_checks=False)
    yield
    hil_timing._current[1] = before


class Bus:
    def __init__(self, counts_after_zero=0):
        self.sent = []; self.closed = False; self.counts = counts_after_zero
    def send_command(self, addr, func, data=(), **kw):
        self.sent.append((addr, func, tuple(data)))
        return self.counts.to_bytes(6, 'big', signed=True) if func == 0x31 else b'\x01'
    def close(self):
        self.closed = True


def owner(bus, *, passed=True):
    o = HilSerialOwner(capable=True, bus_factory=lambda: bus, grant_reader=lambda: None, boot_id='boot',
                       clock=lambda: 0)
    o.panel_test_passed = lambda: passed
    return o


def test_release_then_set_home_without_an_open_bus(soft):
    bus = Bus(); o = owner(bus)
    o.yaw_home('release')
    assert bus.sent == [(1, 0xF3, (0,))] and o.yaw_released and bus.closed   # temporary bus, yaw only
    with pytest.raises(ValueError, match='Set yaw home here'):
        o.authorize('any-grant')                                            # no Enable while released
    bus2 = Bus(); o.bus_factory = lambda: bus2
    status = o.yaw_home('set_home')
    assert bus2.sent == [(1, 0x92, ()), (1, 0xF3, (1,)), (1, 0x31, ())]
    assert not o.yaw_released and status['yaw_released'] is False and o.fault is None


def test_set_home_on_an_open_session_drops_its_learned_positions(soft):
    bus = Bus(); o = owner(bus)
    o.runtime = NS(fence=NS(lease=None, inhibited=True), bus=bus); o._bus = bus
    o.feedback = {1: (0, 0)}
    o.yaw_home('set_home')
    assert o.runtime is None and o.feedback == {} and o.fault is None      # next Enable opens like a first one
    assert (1, 0x92, ()) in bus.sent


def test_refusals(soft):
    bus = Bus()
    with pytest.raises(ValueError, match='panel check'):
        owner(bus, passed=False).yaw_home('release')
    o = owner(bus); o.runtime = NS(fence=NS(lease=object(), inhibited=False), bus=bus)
    with pytest.raises(ValueError, match='revoke HIL first'):
        o.yaw_home('release')
    with pytest.raises(ValueError, match='release or set_home'):
        owner(bus).yaw_home('home')
    assert bus.sent == []
    with pytest.raises(ValueError, match='after 92H'):
        owner(Bus(counts_after_zero=500)).yaw_home('set_home')             # zero not taken: reported, kept released
    o = owner(bus); o.grant = NS(envelope=NS(axes=(NS(axis='pitch', address=3),)))
    with pytest.raises(ValueError, match='single yaw motor'):
        o.yaw_home('release')


def test_strict_mode_has_no_yaw_home():
    before = hil_timing._current[1]
    hil_timing._current[1] = replace(before, strict_checks=True)
    try:
        with pytest.raises(ValueError, match='soft-mode'):
            owner(Bus()).yaw_home('release')
    finally:
        hil_timing._current[1] = before


def test_serial_rpc_dispatch_and_command_round_trip(soft):
    from tools.resident_hil_serial import dispatch
    bus = Bus(); o = owner(bus)
    assert dispatch(o, dict(action='yaw_home', body='release'))['yaw_released'] is True
    with pytest.raises(ValueError):
        dispatch(o, dict(action='yaw_home', body='zero'))
    for step in ('release', 'set_home'):
        assert parse_command(OperatorCommand('yaw_home', mode=step).to_json()) == OperatorCommand('yaw_home', mode=step)
    with pytest.raises(CommandError):
        parse_command('{"type": "OperatorCommand", "command": "yaw_home", "mode": "zero"}')


def test_agent_revokes_hil_first_and_reports_the_next_step():
    from jetson.runtime_menu import RuntimeMenuActions
    calls = []
    actions = RuntimeMenuActions.__new__(RuntimeMenuActions)
    actions.hardware_sim_profile = object()
    actions.transaction = NS(serial=NS(yaw_home=lambda step: calls.append(('serial', step))))
    actions.status = lambda: dict(busy=None, selection=dict(backend='real'), hil=dict(state='HIL READY'))
    actions.request_backend = lambda backend, source=None: calls.append(('backend', backend)) or (True, '')
    ok, message = actions.yaw_home('release')
    assert ok and calls == [('backend', 'disabled'), ('serial', 'release')] and 'Set yaw home here' in message
    def refuse(step): raise RuntimeError('run the guided panel check first')
    actions.transaction = NS(serial=NS(yaw_home=refuse))
    actions.status = lambda: dict(busy=None, selection=dict(backend='disabled'), hil=dict(state='UNKNOWN'))
    ok, message = actions.yaw_home('set_home')
    assert not ok and 'panel check' in message


def test_menu_offers_yaw_home_beside_the_hil_actions():
    source = open('rpi/operator_display.py').read()
    assert "Page('Yaw home'" in source and "OperatorCommand('yaw_home',mode='release')" in source
    assert "OperatorCommand('yaw_home',mode='set_home')" in source


def test_soft_mode_stops_hil_when_the_f5_frame_is_far_from_the_encoder(monkeypatch, soft):
    import tests.test_resident_f5 as rf
    f = rf.f5_fixture(monkeypatch)
    rf.hil.enter(f)
    f.bus.follow = False
    f.bus.drift = (1, 150)         # yaw jumps toward another frame's target on the hold (bench: 1331 counts)
    for _ in range(6):
        rf.command_at(f, .3, .3)
    # Not held-and-retried (each retry would nudge yaw again): the session ends with the fix named.
    assert f.bridge.hil_state == 'disabled'
    hil = f.transaction.status()['hil']
    assert hil['state'] == 'DISABLED' and 'F5 position frame differs' in hil['error'], hil
    assert 'Operations > Yaw home' in hil['error'] and 'operator fix required' in hil['error']


def test_soft_mode_small_hold_settling_only_warns(monkeypatch, soft):
    import tests.test_resident_f5 as rf
    f = rf.f5_fixture(monkeypatch)
    rf.hil.enter(f)
    f.bus.follow = False
    f.bus.drift = (1, 3)           # a few counts: settling, not a frame offset
    for _ in range(6):
        rf.command_at(f, .3, .3)
    assert 'F5 position frame differs' not in f'{f.serial.fault} {f.bridge.bridge.fault}'
