"""SIM HIL calculated render pose (jetson.motion.render_model), 2026-11-24."""
import pytest

from jetson.motion.render_model import RenderPoseModel, predict

MS = 1_000_000


def model(**kw):
    return RenderPoseModel(accel_rad_s2=kw.pop('accel', 2.0), horizon_ns=kw.pop('horizon', 80 * MS),
                           max_error_rad=kw.pop('max_error', .01), **kw)


def test_predict_ramps_from_measured_to_commanded_rate_then_holds():
    p, v = predict((0, 0., 0.), .2, 50 * MS, 2.0)        # ramp 0.1 s: still ramping at 50 ms
    assert v == pytest.approx(.1) and p == pytest.approx(.5 * 2.0 * .05 ** 2)
    p, v = predict((0, 1., .2), .2, 40 * MS, 2.0)         # already at speed
    assert v == pytest.approx(.2) and p == pytest.approx(1. + .2 * .04)
    p, v = predict((0, 0., .3), 0., 300 * MS, 2.0)        # stop: decelerates, then holds
    assert v == 0. and p == pytest.approx(.3 * .15 - .5 * 2.0 * .15 ** 2)


def test_pose_follows_commanded_motion_between_step_reads():
    m = model()
    m.observe('yaw', 0, .5, .2, .2); m.observe('pitch', 0, -.1, 0., 0.)
    yaw, pitch, yaw_rate, pitch_rate = m.pose(25 * MS, (.2, 0.))
    assert yaw == pytest.approx(.5 + .2 * .025) and pitch == pytest.approx(-.1)
    assert (yaw_rate, pitch_rate) == (pytest.approx(.2), 0.)


def test_no_pose_past_the_horizon_or_before_both_axes_are_read():
    m = model()
    m.observe('yaw', 0, 0., 0., 0.)
    assert m.pose(5 * MS, (0., 0.)) is None
    m.observe('pitch', 0, 0., 0., 0.)
    assert m.pose(80 * MS, (0., 0.)) is not None and m.pose(81 * MS, (0., 0.)) is None


def test_reads_check_the_prediction_and_three_misses_switch_it_off():
    m = model()
    for axis in ('yaw', 'pitch'):
        m.observe(axis, 0, 0., .2, .2)
    assert m.observe('yaw', 20 * MS, .004, .2, .2) == pytest.approx(0., abs=1e-9)   # on prediction
    assert m.enabled and m.consecutive == 0
    t = 20
    for i in range(3):          # reads 60 ms apart, the position stuck: each misses the 12 mrad predicted move
        t += 60
        m.observe('yaw', t * MS, m.anchors['yaw'][1], .2, .2)
    assert not m.enabled and 'yaw prediction error' in m.disabled_reason
    assert m.pose((t + 1) * MS, (.2, 0.)) is None
    assert m.stats()['checks'] == 4


def test_one_miss_does_not_switch_it_off():
    m = model()
    m.observe('yaw', 0, 0., 0., 0.)
    m.observe('yaw', 20 * MS, .05, 0., 0.)               # one bad read
    m.observe('yaw', 40 * MS, .05, 0., 0.)               # back on prediction
    assert m.enabled and m.consecutive == 0


def test_older_or_repeated_samples_are_ignored():
    m = model()
    m.observe('yaw', 10 * MS, 0., 0., 0.)
    assert m.observe('yaw', 10 * MS, 1., 0., 0.) is None and m.anchors['yaw'][1] == 0.
    with pytest.raises(ValueError):
        m.observe('roll', 0, 0., 0., 0.)


def _real_pose(now=1_000_000_000):
    from common.runtime_state import MotionPose
    from common.schemas import CamState
    from tests.test_resident_motion import token
    return MotionPose(token=token(backend='real'), state=CamState(frame_id=1, src_ts_ms=0, state_monotonic_ns=now,
        pan_sample_monotonic_ns=now - 20 * MS, tilt_sample_monotonic_ns=now - 30 * MS, pan=.1, tilt=.2,
        pan_rate=.3, tilt_rate=0., home_pan=0., home_tilt=0., hardware_available=True))


def test_modelled_flag_is_real_backend_only():
    from pydantic import ValidationError
    from common.runtime_state import MotionPose
    from tests.test_resident_motion import token
    pose = _real_pose()
    assert MotionPose.model_validate_json(pose.model_copy(update={'modelled': True}).model_dump_json()).modelled
    soft = pose.model_dump(); soft['token'] = token().model_dump(); soft['modelled'] = True
    soft['state']['hardware_available'] = False
    with pytest.raises(ValidationError, match='modelled'):
        MotionPose.model_validate(soft)


def test_controller_refuses_a_modelled_pose():
    from jetson.control.resident import ResidentControlProfile, ResidentController
    from tests.test_resident_motion import control_config
    pose = _real_pose().model_copy(update={'modelled': True})
    session = ResidentController(pose.token, control_config(), ResidentControlProfile(), active=True)
    assert session.pose(pose, now_ns=1_000_000_000) is False


def test_bridge_render_sample_is_calculated_in_hil_and_measured_otherwise():
    from types import SimpleNamespace
    from jetson.motion.bridge import ResidentMotionBridge
    pose = _real_pose()
    bridge = ResidentMotionBridge()
    bridge.backend = SimpleNamespace(kind='real', render_pose=lambda now: (.5, .25, .2, 0.))
    out = bridge.render_sample(pose, now_ns=1_000_000_000)
    assert out.modelled and out.state.pan == .5 and out.state.tilt == .25
    assert out.state.pan_sample_monotonic_ns == out.state.tilt_sample_monotonic_ns == 1_000_000_000
    assert pose.modelled is False and pose.state.pan == .1            # the measured pose is untouched
    bridge.backend = SimpleNamespace(kind='real', render_pose=lambda now: None)     # model off
    assert bridge.render_sample(pose, now_ns=1_000_000_000) is pose
    bridge.backend = SimpleNamespace(kind='simulated')
    assert bridge.render_sample(pose, now_ns=1_000_000_000) is pose
