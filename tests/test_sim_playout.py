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
    steady = [b - a for a, b in zip(releases[14:], releases[15:])]
    assert max(steady) - min(steady) < 1_000_000          # evenly spaced after warm-up
    assert all(b >= a for a, b in zip(releases, releases[1:]))


def test_late_frames_pass_immediately_and_hold_is_bounded():
    pacer = SimPlayoutPacer(30_000_000)
    for i in range(12):                                     # warm-up: calibrate only
        assert pacer.wait_ns(i * 17_500_000, i * 17_500_000 + 100) == 0
    pts = 12 * 17_500_000
    assert pacer.wait_ns(pts, pts + 100) == 30_000_000        # on-time frame: full hold
    assert pacer.wait_ns(pts + 17_500_000, pts + 17_500_100 + 80_000_000) == 0   # very late
    assert pacer.diagnostics()['max_hold_ms'] <= 30


def test_discontinuity_resets_the_base():
    pacer = SimPlayoutPacer(30_000_000)
    pacer.wait_ns(10_000_000_000, 5)
    pacer.wait_ns(1_000, 5_000_000)   # PTS went backwards (new source segment)
    assert pacer.resets == 1


def test_probe_sleeps_for_the_hold_and_never_drops():
    slept = []
    now = [0]
    pacer = SimPlayoutPacer(30_000_000, clock=lambda: now[0], sleep=slept.append)
    gst = SimpleNamespace(CLOCK_TIME_NONE=-1, PadProbeReturn=SimpleNamespace(OK='ok'))
    pts = [0]
    info = SimpleNamespace(get_buffer=lambda: SimpleNamespace(pts=pts[0]))
    for i in range(13):
        pts[0] = now[0] = i * 17_500_000
        assert pacer.probe(gst)(None, info) == 'ok'
    assert slept == [pytest.approx(0.030)]          # only after warm-up


def test_stream_restart_after_a_pause_recalibrates_without_holding():
    pacer = SimPlayoutPacer(30_000_000)
    for i in range(20):
        pacer.wait_ns(i * 17_500_000, i * 17_500_000)
    resume = 20 * 17_500_000 + 400_000_000          # SIM resumes 0.4 s later (source switch)
    holds = [pacer.wait_ns(resume + i * 17_500_000 - 50_000_000, resume + i * 5_000_000) for i in range(12)]
    assert pacer.resets == 1 and holds == [0] * 12


def test_delay_is_bounded():
    with pytest.raises(ValueError):
        SimPlayoutPacer(200_000_000)


def test_switch_restart_stops_holding_until_recalibrated():
    pacer = SimPlayoutPacer(30_000_000)
    for i in range(20):
        pacer.wait_ns(i * 17_500_000, i * 17_500_000)
    pacer.restart()
    assert [pacer.wait_ns((20 + i) * 17_500_000, (20 + i) * 17_500_000) for i in range(12)] == [0] * 12
    assert pacer.wait_ns(32 * 17_500_000, 32 * 17_500_000) == 30_000_000
