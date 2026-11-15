from dataclasses import replace

import numpy as np
import pytest

from common.perception import NormalizedBoxV2, PerceptionFrameV2, perception_snapshot_from_json
from jetson.visual_lock.fusion import Gates, Proposal, VisualLock


def frame(i=0, **changes):
    args = dict(tracker_session="pixels-A", frame_id=i, source_time_ns=1_000_000_000+i*16_666_667,
                observed_time_ns=5_000_000_000+i*16_666_667, source_clock_domain="pc_monotonic",
                observation_clock_domain="jetson_monotonic", source_identity_verified=True,
                width=320, height=240)
    args.update(changes)
    return PerceptionFrameV2(**args)


def seeded():
    lock = VisualLock()
    d = lock.seed(frame(), NormalizedBoxV2(x=.25, y=.25, w=.25, h=.25), 16)
    assert d.state == "acquiring"
    return lock


def proposal(lock, dx=2., dy=1., scale=1., **changes):
    x, y, w, h = lock.box
    a = np.array([(x+w*u, y+h*v) for u in (.2,.4,.6,.8) for v in (.2,.4,.6,.8)])
    c = np.array([x+w/2, y+h/2])
    b = (a-c)*scale + c + [dx, dy]
    args = dict(box=(x+dx,y+dy,w,h), psr=15., peak=.8, before=a, after=b,
                fb=np.zeros(len(a)))
    args.update(changes)
    return Proposal(**args)


def test_acquisition_v2_and_no_invented_detection_or_depth():
    lock = seeded()
    for i in range(1,4):
        d = lock.evaluate(frame(i), proposal(lock))
        s = lock.snapshot(i, d)
        assert not s.detections and not s.assessments
        assert (s.selection is not None) == (i == 3)
        assert d.update_template == (i == 3)
    assert s.selection.policy == "operator_visual_lock"
    assert s.tracks[0].class_id == "visual"
    assert perception_snapshot_from_json(s.model_dump_json()) == s


def test_scale_from_flow_not_dcf_size():
    lock = seeded()
    d = lock.evaluate(frame(1), proposal(lock, scale=1.02))
    assert d.accepted
    assert d.scale == pytest.approx(1.02)
    assert d.box[2:] == pytest.approx((81.6,61.2))


def test_outliers_removed_deterministically():
    lock = seeded()
    p = proposal(lock)
    b = p.after.copy(); b[:4] += [30,-20]
    d = lock.evaluate(frame(1), replace(p, after=b))
    assert d.accepted and d.inliers == 12


@pytest.mark.parametrize("change,reason", [
    ({"psr":2.},"weak DCF"),
    ({"fb":np.ones(16)*2},"insufficient forward"),
    ({"box":(130.,60.,80.,60.)},"disagreement"),
])
def test_bad_proposal_never_updates_template_and_loss_latches(change,reason):
    lock = seeded(); saved = lock.box
    for i in range(1,4):
        d = lock.evaluate(frame(i), proposal(lock, **change))
        assert reason in d.reason
        assert not d.accepted and not d.update_template
        assert not lock.snapshot(i,d).selection
        assert lock.box == saved
    assert d.state == "lost"
    d = lock.evaluate(frame(4), proposal(lock))
    assert d.state == "lost" and not d.accepted


@pytest.mark.parametrize("change", [
    {"tracker_session":"pixels-B"}, {"source_clock_domain":"other"},
    {"source_identity_verified":False}, {"width":640},
    {"frame_id":0}, {"source_time_ns":1_000_000_000},
    {"source_time_ns":1_300_000_000},
])
def test_namespace_order_and_gap_fail_closed(change):
    lock = seeded()
    assert lock.evaluate(frame(1,**change), proposal(lock)).state == "lost"


@pytest.mark.parametrize("pchange", [
    {"psr":float("nan")}, {"box":(1.,2.,3.,float("inf"))},
    {"after":np.zeros((4,2))}, {"fb":np.ones(16)*float("nan")},
    {"before":np.zeros((65,2)),"after":np.zeros((65,2)),"fb":np.zeros(65)},
])
def test_invalid_backend_result_latches_loss(pchange):
    lock = seeded()
    assert lock.evaluate(frame(1), proposal(lock,**pchange)).state == "lost"


def test_textureless_seed_is_not_accepted():
    lock = VisualLock()
    assert lock.seed(frame(),NormalizedBoxV2(x=.2,y=.2,w=.2,h=.2),0).state == "lost"


def test_requires_verified_source_and_session():
    lock = VisualLock()
    with pytest.raises(ValueError):
        lock.seed(frame(tracker_session=None),NormalizedBoxV2(x=.2,y=.2,w=.2,h=.2),64)


def test_uncertain_recovery_requires_full_acquisition_again():
    lock = seeded()
    for i in range(1,4):
        assert lock.evaluate(frame(i),proposal(lock)).accepted
    assert lock.state == "tracking"
    # Weak DCF and no usable features: nothing can lead (a weak DCF alone is led by features).
    assert lock.evaluate(frame(4),proposal(lock,psr=0.,fb=np.ones(16)*2)).state == "uncertain"
    for i in range(5,8):
        d = lock.evaluate(frame(i),proposal(lock))
        assert (d.state == "tracking") == (i == 7)


def test_spatially_concentrated_features_rejected():
    lock = seeded()
    a = np.array([(100+u,80+v) for u in range(4) for v in range(4)],dtype=float)
    d = lock.evaluate(frame(1),proposal(lock,before=a,after=a+[2,1]))
    assert not d.accepted


def test_remote_observation_clock_not_subtracted_from_source():
    lock = seeded()
    assert lock.evaluate(frame(1,observed_time_ns=0),proposal(lock)).accepted


@pytest.mark.parametrize("kwargs",[{"min_psr":float("nan")},{"acquire_frames":0},{"min_inlier_fraction":1.1}])
def test_bad_gate_values(kwargs):
    with pytest.raises(ValueError):
        Gates(**kwargs)


def test_session_checks_frame_before_gpu_and_closes_on_fault():
    from jetson.visual_lock.session import VisualLockSession
    class Backend:
        closed = 0
        calls = 0
        fault = False
        def process(self,rgba,seed=None):
            self.calls += 1
            if self.fault: raise RuntimeError("injected CUDA error")
            if seed is not None:
                return Proposal(tuple(seed),0.,0.,np.zeros((0,2)),np.zeros((0,2)),np.zeros(0),seed_features=16)
            return proposal(session.lock)
        def close(self): self.closed += 1
        def commit(self,*_,**kwargs): pass
        def discard(self): pass
    back = Backend()
    session = VisualLockSession(lambda w,h: back)
    session.seed(frame(),None,NormalizedBoxV2(x=.25,y=.25,w=.25,h=.25))
    out = session.update(frame(1,tracker_session="new"),None)
    assert out.decision.state == "lost" and out.snapshot.frame.tracker_session == "new"
    assert not out.snapshot.selection and back.calls == 1 and back.closed == 1
    session.seed(frame(2),None,NormalizedBoxV2(x=.25,y=.25,w=.25,h=.25))
    back.fault = True
    out = session.update(frame(3),None)
    assert "injected CUDA" in out.decision.reason
    assert not out.snapshot.selection and back.closed == 2


def test_session_commit_fault_never_publishes_accepted_track():
    from jetson.visual_lock.session import VisualLockSession
    class Backend:
        def process(self,rgba,seed=None):
            if seed is not None:
                return Proposal(tuple(seed),0.,0.,np.zeros((0,2)),np.zeros((0,2)),np.zeros(0),seed_features=16)
            return proposal(session.lock)
        def commit(self,*_,**kwargs): raise RuntimeError("commit failed")
        def close(self): pass
    session = VisualLockSession(lambda w,h: Backend(),Gates(acquire_frames=1))
    session.seed(frame(),None,NormalizedBoxV2(x=.25,y=.25,w=.25,h=.25))
    out = session.update(frame(1),None)
    assert out.decision.state == "lost" and not out.snapshot.tracks and not out.snapshot.selection


def test_session_update_before_seed_is_empty_and_never_creates_backend():
    from jetson.visual_lock.session import VisualLockSession
    session = VisualLockSession(lambda w,h: pytest.fail("must not create backend"))
    out = session.update(frame(),None)
    assert out.decision.state == "idle" and not out.snapshot.selection
    assert out.snapshot.frame == frame()


def test_selection_names_current_observation_not_initial_seed():
    lock = seeded()
    for i in range(1,4): d = lock.evaluate(frame(i),proposal(lock))
    snapshot = lock.snapshot(3,d)
    assert snapshot.selection.source_frame_id == snapshot.frame.frame_id == 3


def _reference_robust_similarity(a, b, threshold):
    """The plain NumPy form the fast fusion helpers must reproduce bit for bit."""
    from itertools import combinations
    pairs = list(combinations(range(len(a)), 2))
    if not pairs:
        return None
    indices = np.asarray([pairs[i] for i in np.linspace(0, len(pairs)-1, min(96, len(pairs)), dtype=int)])
    da, db = a[indices[:, 1]]-a[indices[:, 0]], b[indices[:, 1]]-b[indices[:, 0]]
    good = np.sum(da*da, axis=1) >= 36
    indices, da, db = indices[good], da[good], db[good]
    if not len(indices):
        return None
    denom = np.sum(da*da, axis=1)
    real, imag = np.sum(da*db, axis=1)/denom, (da[:, 0]*db[:, 1]-da[:, 1]*db[:, 0])/denom
    a0 = a[indices[:, 0]]
    ox, oy = b[indices[:, 0], 0]-(real*a0[:, 0]-imag*a0[:, 1]), b[indices[:, 0], 1]-(imag*a0[:, 0]+real*a0[:, 1])
    dx = real[:, None]*a[:, 0]-imag[:, None]*a[:, 1]+ox[:, None]-b[:, 0]
    dy = imag[:, None]*a[:, 0]+real[:, None]*a[:, 1]+oy[:, None]-b[:, 1]
    masks = np.sqrt(dx*dx+dy*dy) <= threshold
    best = masks[int(np.argmax(masks.sum(axis=1)))]
    if best.sum() < 3:
        return None
    x, y = a[best]-a[best].mean(axis=0), b[best]-b[best].mean(axis=0)
    d = float(np.sum(x*x))
    re, im = float(np.sum(x*y))/d, float(np.sum(x[:, 0]*y[:, 1]-x[:, 1]*y[:, 0]))/d
    matrix = np.array([[re, -im], [im, re]])
    offset = b[best].mean(axis=0)-matrix @ a[best].mean(axis=0)
    return matrix, offset, np.linalg.norm(a @ matrix.T + offset - b, axis=1) <= threshold


def test_fast_fusion_helpers_match_plain_numpy_exactly():
    from jetson.visual_lock.fusion import _median, _percentile90, _row_norms, robust_similarity
    rng = np.random.default_rng(11)
    for _ in range(3000):
        n = int(rng.integers(1, 65))
        v = rng.choice([rng.random(n), np.round(rng.random(n), 1)])   # with and without ties
        assert _median(v) == np.median(v) and _percentile90(v) == float(np.percentile(v, 90))
        m = rng.normal(0, 50, (n, 2))
        assert np.array_equal(_row_norms(m), np.linalg.norm(m, axis=1))
    for _ in range(3000):
        n = int(rng.integers(0, 65))
        a = rng.uniform(0, 1280, (n, 2)) * rng.choice([1, .01])
        b = a*rng.normal(1, .05) + rng.normal(0, 20, 2) + rng.normal(0, rng.choice([.1, 1, 5]), (n, 2))
        expected, actual = _reference_robust_similarity(a, b, 1.5), robust_similarity(a, b, 1.5)
        assert (expected is None) == (actual is None)
        if expected is not None:
            assert all(np.array_equal(x, y) and x.dtype == y.dtype for x, y in zip(expected, actual))


def tracking_lock(monkeypatch=None, lead=None):
    if monkeypatch is not None and lead is not None:
        monkeypatch.setenv("IDCS_VPI_FEATURE_LEAD", lead)
    lock = seeded()
    for i in range(1, 4):
        assert lock.evaluate(frame(i), proposal(lock)).accepted
    assert lock.state == "tracking"
    return lock


def reference(lock, shift):
    """Seed-image flow putting the target at the seed position + ``shift``."""
    x, y, w, h = lock.box
    a = np.array([(x+w*u, y+h*v) for u in (.2,.4,.6,.8) for v in (.2,.4,.6,.8)])
    sx, sy = lock.seed_center
    ra = a - [x+w/2, y+h/2] + [sx, sy]
    return dict(reference_before=ra, reference_after=ra+shift, reference_fb=np.zeros(len(ra)))


def test_strong_features_lead_while_the_dcf_is_weak_without_learning():
    lock = tracking_lock()
    before = lock.box
    d = lock.evaluate(frame(4), proposal(lock, psr=2.))
    assert d.accepted and d.state == "tracking" and d.reason == "feature lead: weak DCF response"
    assert not d.update_template and lock.snapshot(4, d).selection is not None
    assert d.box[:2] == pytest.approx((before[0]+2, before[1]+1))  # followed the features
    d = lock.evaluate(frame(5), proposal(lock))
    assert d.accepted and " lead:" not in d.reason and lock.lead == 0  # a normal frame ends the lead


def test_the_lead_is_bounded_and_can_be_switched_off(monkeypatch):
    lock = tracking_lock(monkeypatch, "2")
    reasons = [lock.evaluate(frame(i), proposal(lock, psr=2.)).reason for i in range(4, 7)]
    assert reasons[:2] == ["feature lead: weak DCF response"] * 2 and reasons[2] == "weak DCF response"
    lock = tracking_lock(monkeypatch, "off")
    assert lock.evaluate(frame(4), proposal(lock, psr=2.)).reason == "weak DCF response"


def test_seed_image_flow_decides_which_side_leads_a_disagreement():
    lock = tracking_lock()
    x, y, w, h = lock.box
    dcf_box = (x+12, y, w, h)  # 12 px from the features' +2 px
    shift_to_features = np.array(lock.box[:2]) + np.array(lock.box[2:]) / 2 + [2, 1] - lock.seed_center
    d = lock.evaluate(frame(4), proposal(lock, box=dcf_box, **reference(lock, shift_to_features)))
    assert d.accepted and d.reason == "feature lead: DCF/feature disagreement"
    lock = tracking_lock()
    centre = np.array(lock.box[:2]) + np.array(lock.box[2:]) / 2
    shift_to_dcf = centre + [12, 0] - lock.seed_center
    d = lock.evaluate(frame(4), proposal(lock, box=(lock.box[0]+12, lock.box[1], w, h), **reference(lock, shift_to_dcf)))
    assert d.accepted and d.reason == "DCF lead: DCF/feature disagreement"
    assert d.box[0] == pytest.approx(lock.box[0]) and d.box[0] > x + 8  # moved to the DCF side
    # The seed image backs neither side: the target's motion (+2, +1 per frame) decides.
    lock = tracking_lock()
    centre = np.array(lock.box[:2]) + np.array(lock.box[2:]) / 2
    elsewhere = centre + [0, 30] - lock.seed_center
    d = lock.evaluate(frame(4), proposal(lock, box=(lock.box[0]+12, lock.box[1], w, h), **reference(lock, elsewhere)))
    assert d.accepted and d.reason == "feature lead: DCF/feature disagreement"
    lock = tracking_lock()
    d = lock.evaluate(frame(4), proposal(lock, dx=-10., dy=0., box=(lock.box[0]+12, lock.box[1], w, h),
                                         **reference(lock, elsewhere)))
    assert not d.accepted and d.reason == "DCF/feature disagreement"  # nothing matches anything


def test_without_seed_image_points_the_target_motion_decides():
    # Three normal frames: the target moves (+2, +1) px per frame.
    lock = tracking_lock()
    x, y, w, h = lock.box
    d = lock.evaluate(frame(4), proposal(lock, box=(x+12, y, w, h)))  # DCF jumps, features keep pace
    assert d.accepted and d.reason == "feature lead: DCF/feature disagreement"
    lock = tracking_lock()
    x, y, w, h = lock.box
    d = lock.evaluate(frame(4), proposal(lock, dx=12., dy=0., box=(x+2, y+1, w, h)))  # features jump
    assert d.accepted and d.reason == "DCF lead: DCF/feature disagreement"
    assert d.box[:2] == pytest.approx((x+2, y+1))
    # Weak DCF, features off pace: strong features (all pass FB and the fit) may
    # jump (a camera's uneven pose), up to the box's longer side; weaker ones may not.
    lock = tracking_lock()
    d = lock.evaluate(frame(4), proposal(lock, dx=12., dy=0., psr=2.))
    assert d.accepted and d.reason == "feature lead: weak DCF response"
    lock = tracking_lock()
    d = lock.evaluate(frame(4), proposal(lock, dx=50., dy=0., psr=2.))  # a held pose caught up at once
    assert d.accepted and d.reason == "feature lead: weak DCF response"
    lock = tracking_lock()
    d = lock.evaluate(frame(4), proposal(lock, dx=90., dy=0., psr=2.))  # 90 px > 80 px box
    assert not d.accepted and d.reason == "weak DCF response"
    lock = tracking_lock()
    fb = np.zeros(16); fb[:4] = 2  # 12 of 16 pass: not strong
    d = lock.evaluate(frame(4), proposal(lock, dx=12., dy=0., psr=2., fb=fb))
    assert not d.accepted and d.reason == "weak DCF response"


def test_camera_jerks_follow_strong_features_through_a_weak_dcf():
    # A following camera's uneven pose: the image step skips, then doubles.
    lock = tracking_lock()  # moving (+2, +1) px per frame
    x, y, w, h = lock.box
    d = lock.evaluate(frame(4), proposal(lock, dx=4., dy=2., psr=2.))  # doubled step, DCF lost it
    assert d.accepted and d.reason == "feature lead: weak DCF response"
    assert d.box[:2] == pytest.approx((x+4, y+2))
    # The DCF peak is marginal (psr < 9) and 12 px off: strong features still lead.
    lock = tracking_lock()
    x, y, w, h = lock.box
    d = lock.evaluate(frame(4), proposal(lock, dx=4., dy=2., psr=7., box=(x-8, y, w, h)))
    assert d.accepted and d.reason == "feature lead: DCF/feature disagreement"


def test_after_a_rejected_frame_the_lead_still_follows():
    lock = tracking_lock()
    x, y, w, h = lock.box
    d = lock.evaluate(frame(4), proposal(lock, fb=np.ones(16)*2, psr=2.))  # nothing usable
    assert not d.accepted and lock.state == "uncertain"
    d = lock.evaluate(frame(5), proposal(lock, dx=4., dy=2., psr=2.))  # two frames' motion at once
    assert d.accepted and d.reason == "feature lead: weak DCF response"


def test_a_lock_that_never_tracked_gets_no_lead():
    lock = seeded()
    for i in range(1, 4):
        d = lock.evaluate(frame(i), proposal(lock, psr=2.))
        assert not d.accepted
    assert d.state == "lost"


def test_prepared_backend_is_unseeded_reused_once_and_closed_on_release():
    from unittest.mock import Mock
    from jetson.visual_lock.session import VisualLockSession
    back=Mock()
    back.process.return_value=Proposal((.25,.25,.25,.25),0.,0.,np.zeros((0,2)),np.zeros((0,2)),np.zeros(0),seed_features=16)
    factory=Mock(return_value=back)
    session=VisualLockSession(factory)
    f=frame()
    session.prepare(f.width,f.height);session.prepare(f.width,f.height)
    factory.assert_called_once_with(f.width,f.height)
    back.process.assert_not_called()
    assert session.lock.frame is None
    result=session.seed(f,None,NormalizedBoxV2(x=.25,y=.25,w=.25,h=.25))
    assert result.decision.state=='acquiring'
    assert factory.call_count==back.process.call_count==1
    with pytest.raises(RuntimeError,match='active'):
        session.prepare(f.width,f.height)
    session.close();back.close.assert_called_once()


def test_invalid_explicit_seed_closes_prepared_backend_without_gpu_work():
    from unittest.mock import Mock
    from jetson.visual_lock.session import VisualLockSession
    back=Mock();factory=Mock(return_value=back);session=VisualLockSession(factory)
    f=frame(source_identity_verified=False)
    session.prepare(f.width,f.height)
    with pytest.raises(ValueError,match='verified'):
        session.seed(f,None,NormalizedBoxV2(x=.25,y=.25,w=.25,h=.25))
    back.process.assert_not_called();back.close.assert_called_once()
    assert factory.call_count==1
