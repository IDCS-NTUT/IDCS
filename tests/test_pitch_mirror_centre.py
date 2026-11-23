import sys

import pytest

sys.path.insert(0, 'jetson/tools')
import pitch_mirror_centre as tool  # noqa: E402


class Bus:
    """Each motor goes to its own F5 target; `runaway` makes A ignore its target (overtravel)."""
    def __init__(self, a, b, runaway=False):
        self.c = {2: a, 3: b}; self.t = 0.0; self.stopped = []; self.runaway = runaway; self.frames = []

    def counts(self, ad): return self.c[ad]
    def read(self, ad, func, n): return b'\x01'
    def stop(self, ad): self.stopped.append(ad)

    def multi_f5(self, cmds):
        self.frames.append(cmds)
        for ad, _rpm, _acc, target in cmds:
            self.c[ad] = target + (-500 if self.runaway and ad == 2 else 0)


def run(bus, *args):
    clock = iter(range(10 ** 6)).__next__
    return tool.main(['--target-a', '-796', *args], bus=bus, clock=lambda: clock() * 0.01, sleep=lambda s: None)


def test_recentres_an_accumulated_offset_to_the_exact_mirror():
    bus = Bus(14, -73)                      # the bench state: mirror error -59 counts (1.3 deg)
    assert run(bus) == 0
    assert bus.frames[-1] == [(2, 2, 50, -796), (3, 2, 50, 796)] and bus.c[2] + bus.c[3] == 0


def test_offset_above_hard_limit_refuses_without_moving():
    bus = Bus(14, -120)                     # 106 counts > 1.5 deg
    with pytest.raises(SystemExit):
        run(bus)
    assert bus.frames == [] and bus.stopped == [2, 3]


def test_overtravel_stops_both():
    bus = Bus(0, 0, runaway=True)
    with pytest.raises(SystemExit):
        run(bus)
    assert bus.stopped == [2, 3]
