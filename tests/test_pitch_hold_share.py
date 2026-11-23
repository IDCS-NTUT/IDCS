import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, 'jetson/tools')
import pitch_hold_share as tool  # noqa: E402


class Bus:
    def __init__(self, enabled, refuse_first=0):
        self.enabled = enabled; self.refuse = refuse_first; self.writes = []

    @staticmethod
    def frame(addr, func, data=b''): return bytes([0xFA, addr, func]) + bytes(data)

    def _tx(self, frame, need, timeout=0.05):
        self.writes.append(frame)
        if self.refuse: self.refuse -= 1
        else: self.enabled = frame[3]
        return b'\xfb\x02\xf3\x01\xf0'

    def read(self, ad, func, n):
        return bytes([self.enabled]) if func == 0x3A else (0).to_bytes(4, 'big')

    def counts(self, ad): return 7


def test_off_disables_and_on_retries_until_enabled():
    bus = Bus(1)
    assert tool.main(['off'], bus=bus, sleep=lambda s: None) == 0 and bus.enabled == 0
    bus = Bus(0, refuse_first=1)                      # first enable ignored, as after an 80H restart
    assert tool.main(['on'], bus=bus, sleep=lambda s: None) == 0 and bus.enabled == 1 and len(bus.writes) == 2


def test_reports_failure():
    with pytest.raises(SystemExit):
        tool.main(['on'], bus=Bus(0, refuse_first=9), sleep=lambda s: None)


def test_gain_sweep_actuator_b_only_commands_b():
    from jetson.tools import f5_gain_sweep as gs
    class GBus:
        def __init__(self): self.c = {2: 0, 3: 50}; self.f5s = []
        def read(self, ad, func, n): return b'\x00'
        def counts(self, ad): return self.c[ad]
        def f5(self, ad, rpm, acc, t): self.f5s.append((ad, t)); self.c[ad] = t
        def multi_f5(self, cmds): raise AssertionError('dual frame in B-only mode')
    args = SimpleNamespace(axis='pitch', pitch_motor='b', pitch_min_a=-2048, pitch_max_a=455, acc=50, lead_s=0.1,
                           session_guard_rad=0.5, pitch_b_offset=0, twist_deg=0.5, twist_hard_deg=1.0, twist_transient_s=0.1)
    act = gs.Actuator(GBus(), args)
    act.angle(); act.command(0.2); act.hold()
    assert {ad for ad, _ in act.bus.f5s} == {3}


def test_gain_sweep_recentres_to_the_session_start():
    from jetson.tools import f5_gain_sweep as gs
    class GBus:
        def __init__(self): self.c = {1: 100}; self.f5s = []
        def read(self, ad, func, n): return b'\x01'
        def counts(self, ad): return self.c[ad]
        def f5(self, ad, rpm, acc, t): self.f5s.append((ad, rpm, t)); self.c[ad] = t
    args = SimpleNamespace(axis='yaw', acc=50, lead_s=0.1, session_guard_rad=0.5, pitch_b_offset=0)
    act = gs.Actuator(GBus(), args)
    act.bus.c[1] = 1500                                  # a scenario ended 0.5 rad away
    act.recentre(sleep=lambda s: None)
    assert act.bus.f5s[-1] == (1, 3, 100) and act.start == [100]
