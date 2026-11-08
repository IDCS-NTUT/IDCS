"""Deterministic quality gates for detector-independent visual lock.

DCF handles appearance/position. Forward-backward checked LK features estimate
translation/scale. Agreement is required: feature flow is not an authority by
itself, and DCF cannot silently reacquire a different object. No depth is inferred
from the operator's arbitrarily sized seed rectangle.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
import math
import os
from collections import deque

import numpy as np

from common.perception import (NormalizedBoxV2, PerceptionFrameV2, PerceptionSnapshotV2,
                               PerceptionTrackV2, TargetSelectionV2)


@dataclass(frozen=True)
class Proposal:
    box: tuple[float, float, float, float]
    psr: float
    peak: float
    before: np.ndarray
    after: np.ndarray
    fb: np.ndarray
    native_ms: float = 0.0
    seed_features: int = 0
    point_ids: np.ndarray | None = None
    input_features: int = 0
    forward_features: int = 0
    backward_features: int = 0
    reference_before: np.ndarray | None = None
    reference_after: np.ndarray | None = None
    reference_fb: np.ndarray | None = None
    seed_report: object | None = None
    seed_gray: np.ndarray | None = None


@dataclass(frozen=True)
class Gates:
    min_points: int = 8
    min_psr: float = 6.0
    max_fb_px: float = 1.0
    max_residual_px: float = 1.5
    min_inlier_fraction: float = .65
    max_disagreement_fraction: float = .15
    min_scale: float = .9
    max_scale: float = 1.1
    max_rotation_rad: float = .25
    acquire_frames: int = 3
    lost_after_frames: int = 3
    max_gap_ns: int = 150_000_000
    max_anchor_residual_px: float = .75
    max_geometry_median_fb_px: float = .5

    def __post_init__(self):
        for name, value in vars(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid gate {name}")
        for name in ("min_points", "acquire_frames", "lost_after_frames", "max_gap_ns"):
            if type(getattr(self,name)) is not int:
                raise ValueError(f"integer gate required: {name}")
        if self.min_points < 3 or self.min_inlier_fraction > 1:
            raise ValueError("invalid feature gates")
        if not self.min_scale <= 1 <= self.max_scale:
            raise ValueError("scale gates must include unity")


@dataclass(frozen=True)
class Decision:
    state: str
    reason: str
    box: tuple[float, float, float, float] | None = None
    inliers: int = 0
    scale: float | None = None
    disagreement_px: float | None = None
    accepted: bool = False
    update_template: bool = False
    retain_mask: int = 0
    geometry_confident: bool = False
    anchor_scale: float | None = None
    anchor_residual_px: float | None = None


# Fusion runs on <=64 points per frame. Per-call NumPy overhead outweighs the
# arithmetic at that size, so the helpers below avoid wrapper layers (np.sum,
# np.mean, np.linalg.norm, np.percentile, np.median) and repeated fancy indexing.
# Every result is bit-identical to the plain NumPy forms they replace: the same
# ufunc reductions in the same order, and NumPy 1.26's exact median/linear
# percentile rules. Replays of recorded calls check this on the Jetson.
_add = np.add.reduce


def _similarity(a: np.ndarray, b: np.ndarray):
    """Least-squares 2D similarity, disallowing reflection."""
    n = len(a)
    a_mean, b_mean = _add(a, axis=0) / n, _add(b, axis=0) / n
    x = a - a_mean
    y = b - b_mean
    denom = float(_add(x*x, axis=None))
    if denom < 1e-8:
        return None
    real = float(_add(x*y, axis=None)) / denom
    imag = float(_add(x[:, 0]*y[:, 1] - x[:, 1]*y[:, 0])) / denom
    matrix = np.array([[real, -imag], [imag, real]])
    offset = b_mean - matrix @ a_mean
    return matrix, offset


def _row_norms(v: np.ndarray) -> np.ndarray:
    """np.linalg.norm(v, axis=1) for real (n, 2) arrays, same operations."""
    return np.sqrt(_add(v*v, axis=1))


def _median(v: np.ndarray) -> float:
    """np.median of a finite 1-D array (middle value or mean of the middle two)."""
    s = np.sort(v)
    n = len(s)
    return float(s[n//2]) if n % 2 else float((s[n//2-1]+s[n//2])/2)


def _percentile90(v: np.ndarray) -> float:
    """np.percentile(v, 90) of a finite 1-D array (NumPy 1.26 'linear' rule)."""
    s = np.sort(v)
    n = len(s)
    virtual = (n-1)*np.true_divide(90, 100)
    if virtual >= n-1:
        return float(s[-1])
    previous = math.floor(virtual)
    gamma = virtual-previous
    low, high = s[previous], s[previous+1]
    diff = high-low
    return float(high-diff*(1-gamma) if gamma >= .5 else low+diff*gamma)


@lru_cache(maxsize=None)
def _spaced_pairs(n):
    """The fixed hypothesis pairs for n points as (first, second) index arrays (read-only)."""
    pairs = list(combinations(range(n), 2))
    if not pairs:
        return None
    pairs = [pairs[i] for i in np.linspace(0, len(pairs)-1, min(96, len(pairs)), dtype=int)]
    first, second = (np.array(column) for column in zip(*pairs))
    first.setflags(write=False)
    second.setflags(write=False)
    return first, second


def robust_similarity(a, b, threshold):
    """Bounded deterministic RANSAC: at most 64 points / 96 spaced pairs."""
    pairs = _spaced_pairs(len(a))
    if pairs is None:
        return None
    first, second = pairs
    # Evaluate the bounded hypothesis set in one pass of column arithmetic.
    # Python loops over tiny fits otherwise dominate GPU tracking time.
    ax, ay, bx, by = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
    a0x, a0y, b0x, b0y = ax[first], ay[first], bx[first], by[first]
    dax, day = ax[second]-a0x, ay[second]-a0y
    dbx, dby = bx[second]-b0x, by[second]-b0y
    # Two-term sums: identical to the row sums of the (k, 2) products.
    denom = dax*dax+day*day
    good = denom >= 36
    if not good.any():
        return None
    if not good.all():
        a0x, a0y, b0x, b0y = a0x[good], a0y[good], b0x[good], b0y[good]
        dax, day, dbx, dby, denom = dax[good], day[good], dbx[good], dby[good], denom[good]
    real = (dax*dbx+day*dby)/denom
    imag = (dax*dby-day*dbx)/denom
    # Apply each [[real,-imag],[imag,real]] hypothesis explicitly: two-term
    # sums are exact in either order, so results equal the matrix form.
    offset_x = b0x-(real*a0x-imag*a0y)
    offset_y = b0y-(imag*a0x+real*a0y)
    real, imag = real[:, None], imag[:, None]
    dx = real*ax-imag*ay+offset_x[:, None]-bx
    dy = imag*ax+real*ay+offset_y[:, None]-by
    masks = np.sqrt(dx*dx+dy*dy) <= threshold
    counts = _add(masks, axis=1)
    best = masks[int(counts.argmax())]
    if int(counts.max()) < 3:
        return None
    matrix, offset = _similarity(a[best], b[best])
    mask = _row_norms(a @ matrix.T + offset - b) <= threshold
    return matrix, offset, mask


DEFAULT_DCF_HOLD = "12,30"
DEFAULT_FEATURE_LEAD = "30"


class VisualLock:
    """One explicit seed, one source session, no automatic detector fallback.

    Frame ordering uses ONLY source timestamps in their named clock domain.
    observed_time_ns is retained for V2 publication, not subtracted from a remote
    source clock. Native backend exceptions must call fail() before propagation.
    """
    def __init__(self, gates: Gates = Gates()):
        self.gates = gates
        # IDCS_VPI_DCF_HOLD="<psr floor>,<max frames>" (default 12,30; "off"
        # disables): while a tracking lock is starved of features (review
        # 2026-10-20: DCF PSR 11-15 at every loss), hold it on the DCF alone for
        # a bounded run of frames, size frozen and no template learning. Floor
        # 10 drifted onto the wrong target on the review set; 14 lost the gain.
        self.hold_psr = self.hold_max = None
        raw = os.environ.get("IDCS_VPI_DCF_HOLD", DEFAULT_DCF_HOLD)
        if raw != "off":
            try:
                psr, frames = raw.split(",")
                self.hold_psr, self.hold_max = float(psr), int(frames)
            except ValueError as exc:
                raise ValueError("IDCS_VPI_DCF_HOLD must be <psr floor>,<max frames>") from exc
            if not (math.isfinite(self.hold_psr) and self.hold_psr >= gates.min_psr and 1 <= self.hold_max <= 600):
                raise ValueError("IDCS_VPI_DCF_HOLD needs psr floor >= min_psr and 1..600 frames")
        # IDCS_VPI_FEATURE_LEAD="<max frames>" (default 30; "off" disables): the
        # mirror of the DCF hold. On a fast target the DCF slid 5-12 px off while
        # every forward/backward-checked feature still followed it (ROI bench,
        # 2026-11-04: at each loss the features were right and the DCF wrong).
        # A tracking lock then follows the features for a bounded run (vetoed when
        # flow from the immutable seed image puts the target elsewhere); the DCF
        # is re-centred there without learning.
        self.lead_max = None
        raw = os.environ.get("IDCS_VPI_FEATURE_LEAD", DEFAULT_FEATURE_LEAD)
        if raw != "off":
            try:
                self.lead_max = int(raw)
            except ValueError as exc:
                raise ValueError("IDCS_VPI_FEATURE_LEAD must be <max frames> or off") from exc
            if not 1 <= self.lead_max <= 600:
                raise ValueError("IDCS_VPI_FEATURE_LEAD needs 1..600 frames")
        self.lead = 0
        self.was_tracking = False  # reached tracking since the seed: the lead may then cover 'uncertain'
        # (source ns, box centre) of the last accepted frames: velocity over this
        # window, so one skipped-then-doubled image step does not halve it.
        self.history = deque(maxlen=8)
        self.box_time_ns = None  # source time of the frame the current box was measured on
        self.previous_time_ns = None
        self.hold = 0
        self.state = "idle"
        self.box = None
        self.frame = None
        self.seed_frame_id = 0
        self.track_id = 0
        self.good = self.bad = self.age = 0
        self.anchors = {}
        self.anchor_matrix = np.eye(2)
        self.anchor_offset = np.zeros(2)
        self.seed_size = None
        self.seed_center = None

    def seed(self, frame: PerceptionFrameV2, box: NormalizedBoxV2, feature_count: int):
        if not frame.tracker_session or not frame.source_identity_verified:
            raise ValueError("visual lock requires verified source/session identity")
        self.track_id += 1
        self.frame = frame
        self.seed_frame_id = frame.frame_id
        self.box = (box.x*frame.width, box.y*frame.height, box.w*frame.width, box.h*frame.height)
        self.good = self.bad = 0
        self.hold = self.lead = 0
        self.was_tracking = False
        self.history = deque([(frame.source_time_ns, self._centre())], maxlen=8)
        self.box_time_ns = frame.source_time_ns
        self.previous_time_ns = frame.source_time_ns
        self.age = 1
        self.anchors = {}
        self.anchor_matrix = np.eye(2)
        self.anchor_offset = np.zeros(2)
        self.seed_size = np.array(self.box[2:])
        self.seed_center = np.array(self.box[:2])+self.seed_size/2
        if min(self.box[2:]) < 12 or feature_count < self.gates.min_points:
            self.state = "lost"
            return Decision("lost", "seed lacks texture or pixel size")
        self.state = "acquiring"
        return Decision(self.state, "operator seed", self.box)

    def fail(self, reason: str) -> Decision:
        self.state = "lost"
        self.good = 0
        return Decision(self.state, reason)

    def _starved(self, p: Proposal, reason: str, indices, **details):
        """Feature starvation: bounded DCF-only hold, otherwise the normal reject."""
        if self.hold_max is None or self.state != "tracking" or self.hold >= self.hold_max or p.psr < self.hold_psr:
            return self._reject(reason, **details)
        size = np.array(self.box[2:])
        center = np.array(self.box[:2]) + size / 2
        dcf_center = np.array(p.box[:2]) + np.array(p.box[2:]) / 2
        jump = float(np.linalg.norm(dcf_center - center))
        if jump > max(3.0, min(size) * self.gates.max_disagreement_fraction):
            return self._reject(reason, **details)
        xy = dcf_center - size / 2
        if np.any(xy < 0) or np.any(xy + size > [self.frame.width, self.frame.height]):
            return self._reject("target reaches image boundary", **details)
        self.box = tuple(float(v) for v in (*xy, *size))
        self._accepted_position()
        self.hold += 1
        # Keep every point that still passed FB so replenishment refills around them.
        return Decision(self.state, "DCF hold: " + reason, self.box, details.get("inliers", 0), None, jump,
                        True, False, sum(1 << int(i) for i in indices), False)

    def _centre(self):
        return np.array(self.box[:2]) + np.array(self.box[2:]) / 2

    def _accepted_position(self):
        self.box_time_ns = self.frame.source_time_ns
        self.history.append((self.box_time_ns, self._centre()))

    @property
    def velocity(self):
        """px/ns of the box centre across the recent accepted frames; None before two."""
        if len(self.history) < 2 or self.history[-1][0] <= self.history[0][0]:
            return None
        (t0, c0), (t1, c1) = self.history[0], self.history[-1]
        return (c1 - c0) / (t1 - t0)

    def _lead(self, p: Proposal, reason: str, flow_center, n: int, scale: float, kept, disagreement,
              dcf_center=None, strong=False):
        """Follow the features, or the DCF, while the two disagree; else None.

        The adjacent features already passed forward/backward, inlier, spread
        and scale gates. Flow from the immutable seed image, when it has enough
        points, arbitrates: the side it puts in the same place leads (the DCF
        also re-found a target the features had drifted 7 px from). It often
        has too few points after the camera has moved (ROI bench, 2026-11-04);
        then the features lead.
        """
        # Once tracking was reached, also while uncertain or re-acquiring: one
        # rejected frame freezes the box, and the next frames then measure a
        # doubled step (live SIM, 2026-11-07).
        if (self.lead_max is None or self.lead >= self.lead_max or not self.was_tracking
                or self.state == "lost"):
            return None
        size = np.array(self.box[2:])
        limit = max(3., min(size) * self.gates.max_disagreement_fraction)
        center, leader = flow_center, "feature"
        decided = False
        if p.reference_before is not None:
            ra, rb, rfb = (np.asarray(v) for v in (p.reference_before, p.reference_after, p.reference_fb))
            if (ra.ndim != 2 or ra.shape[1:] != (2,) or rb.shape != ra.shape or rfb.shape != (len(ra),)
                    or not all(np.isfinite(v).all() for v in (ra, rb, rfb))):
                return None
            valid = (rfb >= 0) & (rfb <= self.gates.max_fb_px)
            fit = (robust_similarity(ra[valid], rb[valid], self.gates.max_residual_px)
                   if valid.sum() >= self.gates.min_points else None)
            if fit is not None:
                matrix, offset, ok = fit
                if int(ok.sum()) >= self.gates.min_points and ok.mean() >= self.gates.min_inlier_fraction:
                    reference_center = matrix @ self.seed_center + offset
                    if np.linalg.norm(reference_center - flow_center) <= limit:
                        center = (reference_center + flow_center) / 2
                    elif dcf_center is not None and np.linalg.norm(reference_center - dcf_center) <= limit:
                        center, leader = (reference_center + dcf_center) / 2, "DCF"
                    if np.linalg.norm(reference_center - center) <= limit:
                        decided = True
                    # Backing neither side: the seed-image flow is the one off
                    # (it spans the whole lock); the target's motion decides.
        if not decided and self.velocity is not None:
            # No seed-image vote: the side whose step matches the target's own
            # recent motion leads (features drifted 6-8 px while the DCF stayed
            # within 2-4 px, bench 2026-11-04); a step matching neither is refused.
            previous = np.array(self.box[:2]) + size / 2
            # From the frame the box was measured on: after a rejected frame the
            # features measure two frames' motion.
            step = self.velocity * (self.frame.source_time_ns - self.box_time_ns)
            expected = previous + step
            flow_off = float(np.linalg.norm(flow_center - expected))
            dcf_off = math.inf if dcf_center is None else float(np.linalg.norm(dcf_center - expected))
            # A following camera's pose reaches the renderer/gimbal unevenly: an
            # image step can be skipped, then doubled or more (live SIM: 1-2 px,
            # then 11-14 px, at 3-7 px/frame; held 1-2 frames, then 13-30 px at
            # once). Choosing between two rivals allows 1.5 steps; features with
            # no rival (DCF weak or marginal) that nearly all pass forward/backward
            # and fit one rigid motion move with the whole patch, as a camera jump
            # does; they are wrong only by slow drift: up to 3 steps or the box's
            # longer side.
            tolerance = max(limit, 1.5 * float(np.linalg.norm(step)))
            if strong and dcf_center is None:
                tolerance = max(tolerance, 3 * float(np.linalg.norm(step)), float(max(size)))
            if min(flow_off, dcf_off) > tolerance:
                return None
            # A confident DCF within tolerance wins a tie: the features only carry
            # forward an offset an earlier lead left (bench fast-manual2: box 6 px
            # off for 6 frames while the DCF sat 2 px from the target, psr ~10).
            confident = dcf_center is not None and p.psr >= 1.5 * self.gates.min_psr
            if dcf_off < flow_off or confident and dcf_off <= tolerance:
                center, leader = dcf_center, "DCF"
        xy = center - size / 2
        if np.any(xy < 0) or np.any(xy + size > [self.frame.width, self.frame.height]):
            return None
        self.box = tuple(float(v) for v in (*xy, *size))
        self._accepted_position()
        self.lead += 1
        self.bad = 0
        return Decision(self.state, f"{leader} lead: {reason}", self.box, n, scale, disagreement,
                        True, False, sum(1 << int(i) for i in kept), False)

    def _reject(self, reason: str, **details):
        self.bad += 1
        self.good = 0
        self.state = "lost" if self.bad >= self.gates.lost_after_frames else "uncertain"
        return Decision(self.state, reason, **details)

    def check_frame(self, frame: PerceptionFrameV2) -> Decision | None:
        """Reject invalid frame identity before spending GPU work on it."""
        if self.state in {"idle", "lost"}:
            return Decision(self.state, "explicit new seed required")
        old = self.frame
        if (not frame.source_identity_verified or frame.tracker_session != old.tracker_session
                or frame.source_clock_domain != old.source_clock_domain
                or (frame.width, frame.height) != (old.width, old.height)):
            return self.fail("source identity/session/geometry changed")
        if frame.frame_id <= old.frame_id or frame.source_time_ns <= old.source_time_ns:
            # Never accept a replayed command/observation, even while acquiring.
            return self.fail("repeated or out-of-order frame")
        if frame.source_time_ns - old.source_time_ns > self.gates.max_gap_ns:
            return self.fail("source frame gap")
        return None

    def evaluate(self, frame: PerceptionFrameV2, p: Proposal) -> Decision:
        invalid = self.check_frame(frame)
        if invalid is not None:
            return invalid
        self.previous_time_ns = self.frame.source_time_ns
        self.frame = frame
        self.age += 1
        arrays = (np.asarray(p.before), np.asarray(p.after), np.asarray(p.fb))
        a, b, fb = arrays
        if (len(p.box) != 4 or a.ndim != 2 or a.shape[1] != 2 or b.shape != a.shape or fb.shape != (len(a),)
                or len(a) > 64 or any(not np.isfinite(x).all() for x in arrays)
                or not all(math.isfinite(x) for x in (*p.box, p.psr, p.peak))):
            return self.fail("invalid backend proposal")
        # A weak DCF response no longer ends the frame here: strong features may lead.
        dcf_weak = p.psr < self.gates.min_psr or p.peak <= 0
        ids = np.arange(len(a),dtype=np.int64) if p.point_ids is None else np.asarray(p.point_ids)
        if (ids.shape != (len(a),) or not np.issubdtype(ids.dtype,np.integer)
                or len(set(ids.tolist())) != len(a) or np.any(ids < 0)):
            return self.fail("invalid backend feature identity")
        valid = (fb >= 0) & (fb <= self.gates.max_fb_px)
        indices = np.flatnonzero(valid)
        a, b = a[valid], b[valid]
        if dcf_weak:
            starved = self._reject  # no DCF to hold on
        else:
            starved = lambda reason, kept, **details: self._starved(p, reason, kept, **details)
        if len(a) < self.gates.min_points:
            return (self._reject("weak DCF response") if dcf_weak else
                    starved("insufficient forward/backward features", indices, inliers=len(a)))
        fit = robust_similarity(a, b, self.gates.max_residual_px)
        if fit is None:
            return self._reject("weak DCF response") if dcf_weak else starved("degenerate feature geometry", indices)
        matrix, offset, mask = fit
        n = int(mask.sum())
        if n < self.gates.min_points or n / len(a) < self.gates.min_inlier_fraction:
            return (self._reject("weak DCF response") if dcf_weak else
                    starved("inconsistent feature motion", indices[mask], inliers=n))
        # Require spatial support rather than eight almost coincident corners.
        inside = a[mask]
        extent = inside.max(axis=0) - inside.min(axis=0)
        if np.any(extent < np.array(self.box[2:]) * .2):
            return (self._reject("weak DCF response") if dcf_weak else
                    starved("insufficient feature spread", indices[mask], inliers=n))
        scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
        rotation = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
        if not self.gates.min_scale <= scale <= self.gates.max_scale or abs(rotation) > self.gates.max_rotation_rad:
            return self._reject("unsupported scale/rotation", inliers=n, scale=scale)
        center = np.array(self.box[:2]) + np.array(self.box[2:]) / 2
        flow_center = matrix @ center + offset
        dcf_center = np.array(p.box[:2]) + np.array(p.box[2:]) / 2
        disagreement = float(np.linalg.norm(flow_center-dcf_center))
        strong = n / len(fb) >= .8  # nearly every tracked feature passed FB and the rigid fit
        if dcf_weak:
            lead = self._lead(p, "weak DCF response", flow_center, n, scale, indices[mask], None, strong=strong)
            return lead if lead is not None else self._reject("weak DCF response")
        if disagreement > max(3.0, min(self.box[2:])*self.gates.max_disagreement_fraction):
            # A marginal DCF peak is no rival for features that nearly all pass
            # forward/backward and fit one rigid motion: features alone may lead.
            marginal = p.psr < 1.5 * self.gates.min_psr and strong
            lead = self._lead(p, "DCF/feature disagreement", flow_center, n, scale, indices[mask], disagreement,
                              None if marginal else dcf_center, strong=strong)
            if lead is not None:
                return lead
            return self._reject("DCF/feature disagreement", inliers=n, scale=scale,
                                disagreement_px=disagreement)
        # Feature scale refines DCF's fixed-size box; agreeing feature centre has
        # subpixel precision whereas the DCF response is sampled on a HOG grid.
        # Persistent identities keep geometry relative to the original trusted
        # reference, not an indefinite product of noisy adjacent-frame scales.
        # New feature anchors may be born only under a supported absolute fit.
        kept = indices[mask]
        known = np.array([int(ids[i]) in self.anchors for i in kept])
        initial = not self.anchors
        anchor_a = (a[mask] if initial else
                    np.array([self.anchors[int(ids[i])] for i in kept[known]]).reshape(-1,2))
        anchor_b = b[mask] if initial else b[mask][known]
        reference_mode = p.reference_before is not None
        reference_fb = None
        if reference_mode:
            ra,rb,rfb = (np.asarray(v) for v in (p.reference_before,p.reference_after,p.reference_fb))
            if (ra.ndim != 2 or ra.shape[1] != 2 or rb.shape != ra.shape or rfb.shape != (len(ra),)
                    or len(ra)>64 or any(not np.isfinite(v).all() for v in (ra,rb,rfb))):
                return self.fail("invalid backend reference proposal")
            valid_ref = (rfb >= 0) & (rfb <= self.gates.max_fb_px)
            anchor_a,anchor_b,reference_fb = ra[valid_ref],rb[valid_ref],rfb[valid_ref]
        absolute = robust_similarity(anchor_a,anchor_b,self.gates.max_residual_px) if len(anchor_a) >= self.gates.min_points else None
        geometry = False
        absolute_scale = residual = None
        anchor_matrix,anchor_offset = self.anchor_matrix,self.anchor_offset
        size = np.array(self.box[2:])
        if absolute is not None:
            am,ao,ok = absolute
            absolute_scale = float(np.hypot(am[0,0],am[1,0]))
            residual = _percentile90(_row_norms(anchor_a[ok] @ am.T+ao-anchor_b[ok]))
            supported = int(ok.sum()) >= self.gates.min_points and ok.mean() >= self.gates.min_inlier_fraction
            spread = supported and np.all(anchor_a[ok].max(axis=0)-anchor_a[ok].min(axis=0) >= self.seed_size*.2)
            # Adjacent flow already enforces rate-of-scale/rotation gates. An
            # immutable reference may legitimately differ substantially after
            # a period of uncertain geometry; do not mistake accumulated true
            # depth change for a one-frame jump.
            ratio = 1. if reference_mode else absolute_scale / float(np.hypot(self.anchor_matrix[0,0],self.anchor_matrix[1,0]))
            geometry_fb = _median(reference_fb[ok]) if reference_mode else _median(fb[kept])
            geometry = bool(spread and residual <= self.gates.max_anchor_residual_px
                            and geometry_fb <= self.gates.max_geometry_median_fb_px
                            and self.gates.min_scale <= ratio <= self.gates.max_scale)
            if reference_mode and spread:
                reference_center = am @ self.seed_center+ao
                reference_disagreement = float(np.linalg.norm(reference_center-dcf_center))
                if reference_disagreement <= max(3.,min(self.box[2:])*self.gates.max_disagreement_fraction):
                    flow_center = reference_center
                else:
                    geometry = False
            if geometry:
                size = self.seed_size*absolute_scale
                anchor_matrix,anchor_offset = am,ao
        if reference_mode and not geometry:
            # Do not integrate noisy adjacent flow indefinitely while its
            # absolute geometry disagrees. DCF anchors appearance position;
            # adjacent flow still has to pass ALL original position gates.
            flow_center = .75*dcf_center+.25*flow_center
        xy = flow_center - size / 2
        if np.any(size < 12) or np.any(xy < 0) or np.any(xy+size > [frame.width, frame.height]):
            return self._reject("target reaches image boundary", inliers=n, scale=scale)
        self.box = tuple(float(v) for v in (*xy, *size))
        self._accepted_position()
        if geometry and not reference_mode:
            # Retain original references. Added features inherit this trusted
            # transform; existing anchors are NEVER replaced every frame.
            inverse = np.linalg.inv(anchor_matrix)
            refs = {}
            for i in kept:
                key = int(ids[i])
                refs[key] = self.anchors.get(key, inverse @ (p.after[i]-anchor_offset))
            self.anchors = refs
            self.anchor_matrix,self.anchor_offset = anchor_matrix,anchor_offset
        elif geometry:
            self.anchor_matrix,self.anchor_offset = anchor_matrix,anchor_offset
        self.bad = 0
        self.hold = self.lead = 0
        self.good += 1
        self.state = "tracking" if self.good >= self.gates.acquire_frames else "acquiring"
        self.was_tracking |= self.state == "tracking"
        return Decision(self.state, "appearance/flow agree" if geometry else "position agrees; scale held",
                        self.box, n, scale, disagreement, True, self.state == "tracking" and geometry,
                        sum(1 << int(i) for i in kept),geometry,absolute_scale,residual)

    def snapshot(self, sequence: int, decision: Decision) -> PerceptionSnapshotV2:
        """Only verified tracking becomes selectable. No fabricated class/depth."""
        tracks = ()
        selection = None
        if decision.accepted and decision.state == "tracking":
            x, y, w, h = decision.box
            box = NormalizedBoxV2(x=x/self.frame.width, y=y/self.frame.height,
                                  w=w/self.frame.width, h=h/self.frame.height)
            tracks = (PerceptionTrackV2(track_id=self.track_id, box=box, class_id="visual",
                                        confidence=1.0, age_frames=self.age, missed_frames=0),)
            selection = TargetSelectionV2(track_id=self.track_id, source_frame_id=self.frame.frame_id,
                applied_frame_id=self.frame.frame_id, selected_time_ns=self.frame.observed_time_ns,
                selection_clock_domain=self.frame.observation_clock_domain, policy="operator_visual_lock")
        return PerceptionSnapshotV2(sequence=sequence, frame=self.frame, tracks=tracks, selection=selection)
