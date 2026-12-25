"""LiteTrack opt-in ROI mode: accept rule, session wiring and default-off behaviour (no GPU)."""
import numpy as np
import pytest

from common.perception import NormalizedBoxV2, PerceptionFrameV2
from jetson.visual_lock.fusion import Gates, VisualLock
from jetson.visual_lock.litetrack_backend import (LiteTrackBackend, LiteTrackLock, litetrack_requested,
                                                  tracker_mode)
from jetson.visual_lock.session import VisualLockSession


def frame(i=0, **changes):
    args = dict(tracker_session="pixels-A", frame_id=i, source_time_ns=1_000_000_000 + i * 16_666_667,
                observed_time_ns=5_000_000_000 + i * 16_666_667, source_clock_domain="pc_monotonic",
                observation_clock_domain="jetson_monotonic", source_identity_verified=True,
                width=1280, height=720)
    args.update(changes)
    return PerceptionFrameV2(**args)


class FakeInner:
    width, height, seed_refine = 1280, 720, True

    def __init__(self):
        self.closed = self.released = 0

    def _probe_seed(self, pointer, pitch, kind, box):
        x, y, w, h = (int(v) for v in box)
        self.boxes = getattr(self, "boxes", []) + [(x, y, w, h)]
        return None, np.full((h, w), 90, np.uint8)

    def release_input(self):
        self.released += 1

    def close(self):
        self.closed += 1


class FakeTracker:
    def __init__(self, script):
        self.script, self.state, self.initialised = list(script), None, None

    def initialize(self, rgb, box):
        assert rgb.shape == (720, 1280, 3)
        self.initialised = box
        self.state = list(box)

    def track(self, rgb):
        box, score = self.script.pop(0)
        self.state = list(box)
        return box, score


class Image:
    cuda = (1, 1280)


def session(script, **gates):
    inner = FakeInner()
    tracker = FakeTracker(script)
    s = VisualLockSession(lambda w, h: LiteTrackBackend(inner, tracker),
                          Gates(lost_after_frames=gates.get("lost", 3)),
                          lock_factory=lambda g: LiteTrackLock(g, min_score=0.3, max_jump=3.0))
    return s, inner, tracker


SEED = NormalizedBoxV2(x=.4, y=.4, w=.05, h=.08)   # 64 x 57.6 px


def test_seed_needs_no_corners_and_tracks_in_three_frames():
    s, inner, tracker = session([((520 + i, 300.0, 64, 58), 0.8) for i in range(1, 6)])
    out = s.seed(frame(0), Image(), SEED)
    assert out.decision.state == "acquiring" and tracker.initialised == (512.0, 288.0, 64.0, 57.6)
    states = [s.update(frame(i), Image()).decision.state for i in range(1, 5)]
    assert states == ["acquiring", "acquiring", "tracking", "tracking"]
    assert s.lock.box == (524.0, 300.0, 64.0, 58)
    assert inner.released == 5   # one borrowed frame released per process() call


def test_low_score_becomes_lost_after_configured_frames_and_requires_reseed():
    script = [((520, 300.0, 64, 58), 0.8)] * 3 + [((520, 300.0, 64, 58), 0.1)] * 5
    s, _, _ = session(script, lost=5)
    s.seed(frame(0), Image(), SEED)
    for i in range(1, 4):
        assert s.update(frame(i), Image()).decision.accepted
    reasons = [s.update(frame(i), Image()).decision for i in range(4, 9)]
    assert [d.state for d in reasons] == ["uncertain"] * 4 + ["lost"]
    assert all(d.reason == "litetrack score low" for d in reasons[:4])
    assert s.update(frame(9), Image()).decision.reason == "explicit new seed required"


def test_jump_and_boundary_are_rejected_without_moving_the_box():
    s, _, _ = session([((900, 300.0, 64, 58), 0.9), ((1250, 300.0, 64, 58), 0.9)])
    s.seed(frame(0), Image(), SEED)
    jump = s.update(frame(1), Image()).decision
    assert (jump.accepted, jump.reason) == (False, "litetrack jump") and s.lock.box[0] == 512.0
    edge = s.update(frame(2), Image()).decision
    assert (edge.accepted, edge.reason) == (False, "target reaches image boundary")


def test_tiny_seed_still_refused_like_stock_lock():
    s, _, _ = session([])
    out = s.seed(frame(0), Image(), NormalizedBoxV2(x=.4, y=.4, w=.005, h=.01))
    assert out.decision.state == "lost"


def test_default_mode_is_untouched_and_bad_values_fail_loudly():
    factory = object()
    assert litetrack_requested({}) is False
    got = tracker_mode(factory, 6, {})
    assert got[0] is factory and got[1] is VisualLock and got[2] == Gates(min_points=6)
    with pytest.raises(ValueError):
        tracker_mode(factory, 6, {"IDCS_ROI_TRACKER": "nanotrack"})
    with pytest.raises(ValueError):
        tracker_mode(factory, 6, {"IDCS_ROI_TRACKER": "litetrack", "IDCS_LITETRACK_SCORE": "nan"})
    _, lock_factory, gates = tracker_mode(factory, 6, {"IDCS_ROI_TRACKER": "litetrack",
                                                       "IDCS_LITETRACK_LOST_FRAMES": "7"})
    assert gates.lost_after_frames == 7 and gates.max_gap_ns == 300_000_000 and isinstance(lock_factory(gates), LiteTrackLock)


def test_probe_is_limited_to_the_search_window_and_pasted_in_place():
    s, inner, tracker = session([((524, 300.0, 64, 58), 0.8)])
    s.seed(frame(0), Image(), SEED)
    seed_window = inner.boxes[0]
    assert seed_window[2] < 300 and seed_window[3] < 300          # ~2x box, not the whole frame
    seen = {}
    track = tracker.track
    tracker.track = lambda rgb: (seen.update(rgb=rgb), track(rgb))[1]
    s.update(frame(1), Image())
    x, y, w, h = inner.boxes[1]
    assert 200 < w < 400 and w * h < 0.3 * 1280 * 720              # ~4x box around the old box
    rgb = seen["rgb"]
    assert rgb.shape == (720, 1280, 3) and rgb[y + h // 2, x + w // 2, 0] == 90
    assert rgb[0, 0, 0] == 0 and rgb[719, 1279, 0] == 0             # outside the window stays zero padding
