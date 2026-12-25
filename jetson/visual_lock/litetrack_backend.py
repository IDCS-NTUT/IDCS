"""Opt-in LiteTrack (transformer) ROI tracker mode: IDCS_ROI_TRACKER=litetrack.

Default stays the NvDCF + optical-flow VisualLock. This mode keeps VisualLockSession, the lock
states, snapshots and everything downstream, and replaces only the proposer and the accept rule:
the box comes from LiteTrack (TensorRT FP16), the native layer is used only to read one gray
frame (the same full-frame probe CudaInputVerifier uses), replicated to 3 channels.

Known cost (offline 11-29, REPORT.md in bench-tuning-20261125/tracker-offline): LiteTrack starts
every seed but drifts onto wrong targets ~6 % of frames (700 with score<0.3 for 5 frames = lost);
its score separates right from wrong poorly. There is no DCF/flow verification here by design,
so this mode is for bench tests, not for unattended use.

Environment: IDCS_ROI_TRACKER=litetrack, IDCS_LITETRACK_ENGINES=<dir with litetrack_b4_*_fp16.engine>,
IDCS_LITETRACK_VARIANT=b4, IDCS_LITETRACK_SCORE=0.3 (min accepted score),
IDCS_LITETRACK_LOST_FRAMES=5 (consecutive low-score frames = lost), IDCS_LITETRACK_MAX_JUMP=3.0
(box-sizes per frame; larger centre jump is rejected).
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np

from common.perception import PerceptionFrameV2
from .fusion import Decision, Gates, Proposal, VisualLock

_ENGINE_CACHE: dict = {}


def litetrack_requested(environ=os.environ) -> bool:
    mode = environ.get("IDCS_ROI_TRACKER", "dcf").strip().lower()
    if mode not in ("dcf", "litetrack"):
        raise ValueError("IDCS_ROI_TRACKER must be dcf or litetrack")
    return mode == "litetrack"


def _env_float(name, default, environ=os.environ):
    value = float(environ.get(name, default))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number")
    return value


class LiteTrackLock(VisualLock):
    """Accept rule for LiteTrack proposals; seed/snapshot/state machine are the stock VisualLock."""

    def __init__(self, gates: Gates = Gates(), *, min_score=0.3, max_jump=3.0):
        super().__init__(gates)
        self.min_score, self.max_jump = min_score, max_jump

    def evaluate(self, frame: PerceptionFrameV2, p: Proposal) -> Decision:
        invalid = self.check_frame(frame)
        if invalid is not None:
            return invalid
        self.previous_time_ns = self.frame.source_time_ns
        self.frame = frame
        self.age += 1
        values = (*p.box, p.peak)
        if len(p.box) != 4 or not all(math.isfinite(v) for v in values):
            return self.fail("invalid litetrack proposal")
        x, y, w, h = (float(v) for v in p.box)
        if w < 12 or h < 12 or x < 0 or y < 0 or x + w > frame.width or y + h > frame.height:
            return self._reject("target reaches image boundary")
        if p.peak < self.min_score:
            return self._reject("litetrack score low", scale=float(p.peak))
        old_c = self._centre()
        jump = float(np.hypot(x + w / 2 - old_c[0], y + h / 2 - old_c[1]))
        if jump > self.max_jump * max(self.box[2], self.box[3]):
            return self._reject("litetrack jump", disagreement_px=jump)
        self.box = (x, y, w, h)
        self._accepted_position()
        self.bad = 0
        self.hold = self.lead = 0
        self.good += 1
        self.state = "tracking" if self.good >= self.gates.acquire_frames else "acquiring"
        self.was_tracking |= self.state == "tracking"
        return Decision(self.state, "litetrack", self.box, 0, 1.0, jump, True, False, 0, False)


class LiteTrackBackend:
    """Backend-protocol adapter (process/commit/discard/release_input/close) around TrtLiteTrack."""

    def __init__(self, inner, tracker):
        self.inner, self.tracker = inner, tracker
        self.width, self.height = inner.width, inner.height
        self.seed_min_points = 8   # set by the session; unused here
        self.last_gray = None
        self.timings = []   # (probe_ms, tracker_ms) per process() call, newest last, bounded

    def _gray_rgb(self, image):
        import cv2
        if getattr(image, "cuda", None) is not None:
            pointer, pitch = image.cuda
            kind = 1
        else:
            pointer, pitch, kind = image.pointer, 0, 2
        refine = self.inner.seed_refine
        self.inner.seed_refine = False
        try:
            _, gray = self.inner._probe_seed(pointer, pitch, kind, (0., 0., float(self.width), float(self.height)))
        finally:
            self.inner.seed_refine = refine
            self.inner.release_input()
        if gray.shape != (self.height, self.width):
            raise RuntimeError("litetrack frame probe returned an unexpected size")
        self.last_gray = gray
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    def _note(self, probe_ms, tracker_ms):
        self.timings.append((round(probe_ms, 2), round(tracker_ms, 2)))
        del self.timings[:-600]
        self.calls = getattr(self, "calls", 0) + 1
        if self.calls <= 40 or self.calls % 100 == 0:
            print(f"litetrack call={self.calls} probe_ms={probe_ms:.1f} tracker_ms={tracker_ms:.1f}", flush=True)

    def process(self, image, *, seed=None) -> Proposal:
        t0 = time.perf_counter()
        rgb = self._gray_rgb(image)
        t1 = time.perf_counter()
        empty = np.empty((0, 2))
        if seed is not None:
            box = tuple(float(v) for v in seed)
            self.tracker.initialize(rgb, box)
            t2 = time.perf_counter()
            self._note((t1 - t0) * 1e3, (t2 - t1) * 1e3)
            # seed_features only has to clear the lock's texture gate; there are no corners here.
            return Proposal(box, 0., 1., empty, empty, np.empty(0), (t2 - t0) * 1e3, max(self.seed_min_points, 8))
        box, score = self.tracker.track(rgb)
        t2 = time.perf_counter()
        self._note((t1 - t0) * 1e3, (t2 - t1) * 1e3)
        return Proposal(tuple(float(v) for v in box), 0., float(score), empty, empty, np.empty(0), (t2 - t0) * 1e3)

    def commit(self, box, *, update_template=False, retain_mask=None, replenish=True):
        # LiteTrack keeps its own state; the lock owns the accepted box. Re-centre on it so a
        # rejected-then-accepted sequence cannot leave the tracker on a box the lock refused.
        if box is not None:
            self.tracker.state = [float(v) for v in box]

    def discard(self):
        pass

    def release_input(self):
        pass   # the borrowed frame is released inside process()

    def close(self):
        self.inner.close()


def _engine(engine_dir: Path, variant: str):
    key = (str(engine_dir), variant)
    if key not in _ENGINE_CACHE:
        from .litetrack_trt import TrtLiteTrack
        tracker = TrtLiteTrack(engine_dir, variant)
        # Warm-up: the first TensorRT/CUDA calls cost 300-475 ms, longer than the lock's 150 ms frame-gap gate.
        blank = np.full((720, 1280, 3), 127, np.uint8)
        tracker.initialize(blank, (560.0, 280.0, 160.0, 160.0))
        for _ in range(4):
            tracker.track(blank)
        _ENGINE_CACHE[key] = tracker
    return _ENGINE_CACHE[key]


def tracker_mode(backend_factory, min_points, environ=os.environ):
    """(backend_factory, lock_factory, gates) for the configured ROI tracker."""
    if not litetrack_requested(environ):
        return backend_factory, VisualLock, Gates(min_points=min_points)
    engine_dir = Path(environ.get("IDCS_LITETRACK_ENGINES", "/home/idcs/gate1/litetrack-trt"))
    variant = environ.get("IDCS_LITETRACK_VARIANT", "b4")
    score = _env_float("IDCS_LITETRACK_SCORE", 0.3, environ)
    lost = int(_env_float("IDCS_LITETRACK_LOST_FRAMES", 5, environ))
    jump = _env_float("IDCS_LITETRACK_MAX_JUMP", 3.0, environ)
    gates = Gates(min_points=min_points, lost_after_frames=lost)

    def factory(width, height):
        return LiteTrackBackend(backend_factory(width, height), _engine(engine_dir, variant))

    return factory, (lambda g: LiteTrackLock(g, min_score=score, max_jump=jump)), gates
