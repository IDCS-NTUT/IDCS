"""created_monotonic_ns must equal the tick's now_ns after the now_ns/1e9 round trip (2026-11-30: truncation put it
1 ns early on ~10 % of ticks; camera timing then read 'clock_sample_stale' and tracking crawled)."""
import random

from jetson.control.timing import ClockBounds, FrameTimingEvidence, verify_frame_timing
from jetson.control_observation import ControlObservationAssembler


def test_round_trip_is_exact_over_jetson_uptimes():
    rng = random.Random(7)
    for _ in range(100_000):
        n = rng.randrange(1_000_000_000, 500_000_000_000_000)
        assert round(n / 1e9 * 1_000_000_000) == n


def test_assembler_observation_time_equals_now_ns_so_identity_clock_is_never_stale():
    import inspect
    src = inspect.getsource(ControlObservationAssembler.build)
    assert 'created_monotonic_ns=round(now * 1_000_000_000)' in src
    rng = random.Random(11)
    for _ in range(20_000):
        n = rng.randrange(60_000_000_000_000, 70_000_000_000_000)
        created = round(n / 1e9 * 1_000_000_000)
        verdict = verify_frame_timing(FrameTimingEvidence(frame_id=1, identity_verified=True, pc_source_ns=n - 50_000_000,
                                                          jetson_received_ns=n - 30_000_000, jetson_observed_ns=n - 1_000_000,
                                                          jetson_decision_ns=created), ClockBounds.identity(n),
                                      max_clock_sample_age_ns=150_000_000, max_capture_age_ns=250_000_000)
        assert verdict.reason != 'clock_sample_stale'
