from types import SimpleNamespace

import pytest

from jetson.deepstream.sim_playout import SimPlayoutPacer


def test_bunched_arrivals_are_released_on_their_own_cadence():
    pacer = SimPlayoutPacer(30_000_000)
    period = 17_500_000
    # Even source PTS; arrivals bunched in pairs (second frame of each pair late).
    releases = []
    for i in range(40):
        pts = 1_000_000_000 + i * period
        arrival = pts + 5_000_000 + (period if i % 2 == 0 else 0)
        # One streaming thread: a frame cannot leave before the previous one.
        start = max(arrival, releases[-1] if releases else arrival)
        releases.append(start + pacer.wait_ns(pts, start))
    steady = [b - a for a, b in zip(releases[10:], releases[11:])]
    assert max(steady) - min(steady) < 1_000_000          # evenly spaced after warm-up
    assert all(b >= a for a, b in zip(releases, releases[1:]))


def test_late_frames_pass_immediately_and_hold_is_bounded():
    pacer = SimPlayoutPacer(30_000_000)
    assert pacer.wait_ns(0, 100) == 30_000_000 - 0          # first frame sets the base
    assert pacer.wait_ns(17_500_000, 17_500_100 + 80_000_000) == 0   # very late: no hold
    assert pacer.diagnostics()['max_hold_ms'] <= 30


def test_discontinuity_resets_the_base():
    pacer = SimPlayoutPacer(30_000_000)
    pacer.wait_ns(10_000_000_000, 5)
    pacer.wait_ns(1_000, 5_000_000)   # PTS went backwards (new source segment)
    assert pacer.resets == 1


def test_probe_sleeps_for_the_hold_and_never_drops():
    slept = []
    pacer = SimPlayoutPacer(30_000_000, clock=lambda: 0, sleep=slept.append)
    gst = SimpleNamespace(CLOCK_TIME_NONE=-1, PadProbeReturn=SimpleNamespace(OK='ok'))
    info = SimpleNamespace(get_buffer=lambda: SimpleNamespace(pts=0))
    assert pacer.probe(gst)(None, info) == 'ok'
    assert slept == [pytest.approx(0.030)]


def test_delay_is_bounded():
    with pytest.raises(ValueError):
        SimPlayoutPacer(200_000_000)
