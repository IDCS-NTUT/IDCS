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
(box-sizes per frame; larger centre jump is rejected),
IDCS_LITETRACK_MAX_GAP_MS=300 (frame-gap gate; ~85 ms/frame here, the stock 150 ms gate drops the lock).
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


class DeviceRGBA:
    """Zero-copy CUDA-array-interface view of the borrowed 1280x720 RGBA pitch-linear surface."""

    def __init__(self, pointer, pitch, width=1280, height=720):
        self.shape = (height, width, 4)
        self.__cuda_array_interface__ = dict(shape=self.shape, typestr="|u1", strides=(int(pitch), 4, 1),
                                             data=(int(pointer), False), version=2)


def sample_gpu(frame, bbox, factor, out_size):
    """GPU twin of litetrack_trt._sample_target + _preprocess (same crop, zero padding, bilinear resize)."""
    import torch
    import torch.nn.functional as F
    x, y, w, h = (float(v) for v in bbox)
    crop_sz = math.ceil(math.sqrt(max(1.0, w * h)) * factor)
    x1 = round(x + 0.5 * w - crop_sz * 0.5)
    x2, y1 = x1 + crop_sz, round(y + 0.5 * h - crop_sz * 0.5)
    y2 = y1 + crop_sz
    height, width = frame.shape[0], frame.shape[1]
    x1p, x2p = max(0, -x1), max(x2 - width + 1, 0)
    y1p, y2p = max(0, -y1), max(y2 - height + 1, 0)
    crop = frame[y1 + y1p:y2 - y2p, x1 + x1p:x2 - x2p, :3]
    if crop.shape[0] < 1 or crop.shape[1] < 1:
        raise RuntimeError("litetrack crop is empty")
    t = F.pad(crop.permute(2, 0, 1)[None].float(), (x1p, x2p, y1p, y2p))
    t = F.interpolate(t, size=(out_size, out_size), mode="bilinear", align_corners=False) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406], device=t.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=t.device).view(1, 3, 1, 1)
    return ((t - mean) / std).contiguous(), out_size / crop_sz


def gpu_tracker(engine_dir, variant):
    from .litetrack_trt import TrtLiteTrack

    class GpuLiteTrack(TrtLiteTrack):
        def _patch(self, frame, bbox, factor, size):
            if isinstance(frame, np.ndarray):
                return super()._patch(frame, bbox, factor, size)
            return sample_gpu(frame, bbox, factor, size)

    return GpuLiteTrack(engine_dir, variant)


class LiteTrackBackend:
    """Backend-protocol adapter (process/commit/discard/release_input/close) around TrtLiteTrack."""

    def __init__(self, inner, tracker):
        self.inner, self.tracker = inner, tracker
        self.width, self.height = inner.width, inner.height
        self.seed_min_points = 8   # set by the session; unused here
        self.last_gray = None
        self.read_gpu = os.environ.get("IDCS_LITETRACK_READ", "gpu") == "gpu"
        self.kind = None
        self.timings = []   # (probe_ms, tracker_ms) per process() call, newest last, bounded

    def _window(self, box, factor):
        """Integer frame window covering LiteTrack's crop (sqrt(w*h)*factor around the box) or None = full frame."""
        x, y, w, h = (float(v) for v in box)
        size = math.ceil(math.sqrt(max(1.0, w * h)) * factor) + 4
        x0 = max(0, int(math.floor(x + w / 2 - size / 2)))
        y0 = max(0, int(math.floor(y + h / 2 - size / 2)))
        x1 = min(self.width, int(math.ceil(x + w / 2 + size / 2)))
        y1 = min(self.height, int(math.ceil(y + h / 2 + size / 2)))
        if x1 - x0 < 16 or y1 - y0 < 16 or (x1 - x0) * (y1 - y0) >= 0.85 * self.width * self.height:
            return None
        return x0, y0, x1 - x0, y1 - y0

    def _probe(self, image, window):
        if getattr(image, "cuda", None) is not None:
            pointer, pitch = image.cuda
            kind = 1
        else:
            pointer, pitch, kind = image.pointer, 0, 2
        self.kind = kind
        x0, y0, w, h = window if window is not None else (0, 0, self.width, self.height)
        refine = self.inner.seed_refine
        self.inner.seed_refine = False
        try:
            _, gray = self.inner._probe_seed(pointer, pitch, kind, (float(x0), float(y0), float(w), float(h)))
            if gray.shape != (h, w) and window is not None:
                # Native cropped differently than asked: fall back to the whole frame for this call.
                x0, y0, w, h = 0, 0, self.width, self.height
                _, gray = self.inner._probe_seed(pointer, pitch, kind, (0., 0., float(w), float(h)))
        finally:
            self.inner.seed_refine = refine
            self.inner.release_input()
        if gray.shape != (h, w):
            raise RuntimeError("litetrack frame probe returned an unexpected size")
        return x0, y0, gray

    def _gray_rgb(self, image, box, factor):
        import cv2
        x0, y0, gray = self._probe(image, self._window(box, factor))
        canvas = np.zeros((self.height, self.width, 3), np.uint8)   # LiteTrack pads outside the frame with 0
        canvas[y0:y0 + gray.shape[0], x0:x0 + gray.shape[1]] = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        self.last_gray = canvas
        return canvas

    def _frame(self, image, box, factor):
        """Frame for the tracker: device RGBA view (default, colour, no copy) or the probed gray window."""
        if self.read_gpu and getattr(image, "cuda", None) is not None:
            import torch
            self.kind = "gpu"
            try:
                return torch.as_tensor(DeviceRGBA(*image.cuda, self.width, self.height), device="cuda")
            except Exception:
                self.read_gpu = False   # fall back for good, never half-way
        return self._gray_rgb(image, box, factor)

    def _finish_frame(self):
        import torch
        torch.cuda.synchronize()    # our reads are done before the borrowed surface is released
        self.inner.release_input()

    def _dump_seed(self, rgb, box):
        folder = os.environ.get("IDCS_LITETRACK_DUMP")
        if not folder:
            return
        import cv2
        if not isinstance(rgb, np.ndarray):
            rgb = rgb[:, :, :3].cpu().numpy()
        shown = np.ascontiguousarray(rgb).copy()
        x, y, w, h = (int(round(v)) for v in box)
        cv2.rectangle(shown, (x, y), (x + w, y + h), (0, 255, 0), 2)
        Path(folder).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(folder) / f"seed-{time.time_ns()}.png"), shown)

    def _note(self, probe_ms, tracker_ms):
        self.timings.append((round(probe_ms, 2), round(tracker_ms, 2)))
        del self.timings[:-600]
        self.calls = getattr(self, "calls", 0) + 1
        if self.calls <= 40 or self.calls % 100 == 0:
            print(f"litetrack call={self.calls} kind={getattr(self, 'kind', None)} probe_ms={probe_ms:.1f} tracker_ms={tracker_ms:.1f}", flush=True)

    def process(self, image, *, seed=None) -> Proposal:
        t0 = time.perf_counter()
        seed_box = tuple(float(v) for v in seed) if seed is not None else None
        self.kind = None
        rgb = None
        try:
            rgb = (self._frame(image, seed_box, 2.0) if seed is not None
                   else self._frame(image, self.tracker.state, 4.0))
            t1 = time.perf_counter()
            empty = np.empty((0, 2))
            if seed is not None:
                self._dump_seed(rgb, seed_box)
                self.tracker.initialize(rgb, seed_box)
                box, score = seed_box, 1.0
            else:
                box, score = self.tracker.track(rgb)
            t2 = time.perf_counter()
        finally:
            if self.kind == "gpu":
                self._finish_frame()   # release the borrowed surface even if the tracker raised
        self._note((t1 - t0) * 1e3, (t2 - t1) * 1e3)
        if seed is not None:
            # seed_features only has to clear the lock's texture gate; there are no corners here.
            return Proposal(seed_box, 0., 1., empty, empty, np.empty(0), (t2 - t0) * 1e3, max(self.seed_min_points, 8))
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
        tracker = gpu_tracker(engine_dir, variant)
        # Warm-up on both input paths: the first TensorRT/CUDA calls cost 300-475 ms.
        import torch
        for blank in (np.full((720, 1280, 3), 127, np.uint8),
                      torch.full((720, 1280, 4), 127, dtype=torch.uint8, device="cuda")):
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
    gap_ms = _env_float("IDCS_LITETRACK_MAX_GAP_MS", 300, environ)
    gates = Gates(min_points=min_points, lost_after_frames=lost, max_gap_ns=int(gap_ms * 1e6))

    def factory(width, height):
        return LiteTrackBackend(backend_factory(width, height), _engine(engine_dir, variant))

    return factory, (lambda g: LiteTrackLock(g, min_score=score, max_jump=jump)), gates
