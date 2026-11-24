"""Deterministic camera/controller/bridge tests; no socket, GPU or device."""
import math
import subprocess
import sys
from dataclasses import replace

import pytest
from pydantic import ValidationError
from common.control import AxisPair, ControlConfig, LaserAimingControlConfig
from common.perception import PerceptionFrameV2, PerceptionSnapshotV2, PerceptionTrackV2, TargetSelectionV2
from common.runtime_state import MotionIntent, MotionPose, RuntimeSelection, RuntimeToken
from common.schemas import CamState, ControlIntent, ManualControlState
from jetson.control.resident import ResidentControlProfile, ResidentController
from jetson.motion.backends import SimulatedBackend, StopEvidence
from jetson.motion.bridge import ResidentMotionBridge


def token(profile=None, **updates):
    profile = profile or ResidentControlProfile()
    return RuntimeToken(coordinator_session='coordinator', source_session='camera-session',
        source_generation=1, tracking_revision=0, backend_epoch=updates.pop('backend_epoch', 1),
        backend=updates.pop('backend', 'simulated'), profile_digest=profile.digest, **updates)


def command(tok, now=1_000_000_000, sequence=1, **changes):
    values = dict(sequence=sequence, observation_sequence=sequence, issued_monotonic_ns=now,
        valid_until_monotonic_ns=now+50_000_000, mode='live', yaw_rate_rad_s=.2,
        pitch_rate_rad_s=.1, reason='tracking')
    values.update(changes)
    return MotionIntent(token=tok, intent=ControlIntent(**values))


def control_config():
    return ControlConfig(fx_px=1000., fy_px=1000., cx_px=640., cy_px=360.,
        aim_mode='camera_center', rate_limits=AxisPair(.8,.8), accel_limits=AxisPair(4.,4.),
        yaw_sign=1., pitch_sign=-1., frame_size=(1280,720), fov_deg=None,
        laser=LaserAimingControlConfig(1.,'infinite',10.))


def panel(**changes):
    values = dict(src_ts_ms=0, source='isolated_fixture', active=False, emergency=False,
        control_cmd_enabled=True, control_cmd_valid=True, joystick_raw=(0,0), joystick_rate_cmd=(0.,0.))
    values.update(changes)
    return ManualControlState(**values)


def snapshot(tok, now, sequence, yaw=0., pitch=0.):
    cx = .5+math.tan(.2-yaw)*1000/1280
    cy = .5-math.tan(.1-pitch)*1000/720
    return PerceptionSnapshotV2(sequence=sequence, frame=PerceptionFrameV2(
        tracker_session=tok.source_session, frame_id=sequence, source_time_ns=now-20_000_000,
        received_time_ns=now-5_000_000, observed_time_ns=now-2_000_000,
        source_clock_domain='jetson_monotonic', receive_clock_domain='jetson_monotonic',
        observation_clock_domain='jetson_monotonic', source_identity_verified=True,width=1280,height=720),
        tracks=(PerceptionTrackV2(track_id=1, class_id='drone', confidence=.9, missed_frames=0,
            box=dict(x=cx-.04,y=cy-.04,w=.08,h=.08)),),
        selection=TargetSelectionV2(track_id=1,source_frame_id=sequence,applied_frame_id=sequence,
            selected_time_ns=now-2_000_000,selection_clock_domain='jetson_monotonic',policy='fixture'))


def test_fake_path_imports_no_hardware_driver():
    code = '''import builtins
original=builtins.__import__
def guarded(name,*args,**kwargs):
    if name=='serial' or name.startswith('serial.') or name in ('smbus','smbus2'):
        raise AssertionError('hardware import '+name)
    return original(name,*args,**kwargs)
builtins.__import__=guarded
from jetson.motion.bridge import ResidentMotionBridge
from jetson.motion.backends import SimulatedBackend
from jetson.control.resident import ResidentController
'''
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stderr


def test_strict_runtime_contracts():
    assert RuntimeSelection().backend=='disabled'
    for values in (dict(source='none',backend='real'),dict(backend='disabled',execution='active'),dict(extra=1)):
        with pytest.raises(ValidationError):RuntimeSelection(**values)
    with pytest.raises(ValidationError):token(backend_epoch=True)
    with pytest.raises(ValidationError):command(token(),valid_until_monotonic_ns=1_051_000_000)
    with pytest.raises(ValidationError):command(token(),yaw_rate_rad_s=math.nan)
    with pytest.raises(ValidationError):MotionPose(token=token(),state=CamState(
        frame_id=1,src_ts_ms=0,pan=0.,tilt=0.,hardware_available=True))


def test_simulated_dynamics_and_expiry_are_poll_rate_independent():
    tok=token();a=SimulatedBackend();b=SimulatedBackend()
    for backend in (a,b):backend.prepare(tok,1_000_000_000);backend.apply(command(tok),1_000_000_000)
    for now in range(1_001_000_000,1_200_000_001,1_000_000):a.sample(now)
    expected=b.sample(1_200_000_000)
    assert a.position==pytest.approx((expected.yaw,expected.pitch),abs=1e-12)
    assert expected.yaw<.011  # lease, not 200ms of continued .2rad/s demand
    assert not expected.hardware_available
    with pytest.raises(ValueError,match='regressed'):a.sample(1)


def test_bridge_fences_epoch_and_expiry_and_reports_only_simulated_activity():
    tok=token();bridge=ResidentMotionBridge();backend=SimulatedBackend()
    bridge.switch(tok,backend,now_ns=1_000_000_000)
    assert bridge.apply(command(tok),now_ns=1_000_000_000).accepted
    state=bridge.sample(now_ns=1_020_000_000)
    assert state.state.pan>0 and not state.state.hardware_available
    assert state.state.control_activity.backend=='sim' and state.state.control_activity.applied
    assert not bridge.apply(command(tok),now_ns=1_020_000_000).accepted
    assert bridge.sample(now_ns=1_020_000_000).state.pan_rate==0
    next_token=tok.model_copy(update={'backend_epoch':2})
    bridge.switch(next_token,backend,now_ns=1_020_000_000)
    assert not bridge.apply(command(tok,sequence=2),now_ns=1_020_000_000).accepted
    assert bridge.apply(command(next_token,now=1_020_000_000,sequence=1),now_ns=1_020_000_000).accepted
    assert bridge.sample(now_ns=1_080_000_000).state.pan_rate==0
    with pytest.raises(ValueError,match='epoch'):bridge.switch(tok,backend,now_ns=1_080_000_000)


def test_unconfirmed_stop_never_switches_to_fake():
    class Faulty(SimulatedBackend):
        def stop(self,now_ns):return StopEvidence(False,'unknown physical state')
    bridge=ResidentMotionBridge();bridge.backend=Faulty()
    with pytest.raises(RuntimeError,match='unconfirmed'):bridge.switch(token(),SimulatedBackend(),now_ns=1)
    assert bridge.token is None and bridge.fault


def test_real_backend_needs_explicit_permission_before_preparation():
    class Real(SimulatedBackend):
        kind='real'
        def prepare(self,*args):raise AssertionError('must not prepare without permission')
    with pytest.raises(ValueError,match='permission'):
        ResidentMotionBridge().switch(token(backend='real'),Real(),now_ns=1)


def test_normal_camera_controller_bridge_closes_loop_and_obeys_panel():
    profile=ResidentControlProfile();tok=token(profile);bridge=ResidentMotionBridge()
    bridge.switch(tok,SimulatedBackend(),now_ns=1_000_000_000)
    session=ResidentController(tok,control_config(),profile,active=True)
    errors=[];applied=[]
    for tick in range(300):
        now=1_000_000_000+tick*20_000_000
        pose=bridge.sample(now_ns=now)
        assert session.pose(pose,now_ns=now)
        frame=snapshot(tok,now,tick,pose.state.pan,pose.state.tilt)
        assert session.observe(frame,now_ns=now)
        permitted=not 100<=tick<125 and not 150<=tick<175
        session.panel(panel(emergency=100<=tick<125,control_cmd_enabled=not 150<=tick<175),now_ns=now)
        cmd,decision=session.tick(now_ns=now)
        assert bridge.apply(cmd,now_ns=now).accepted
        if not permitted:
            assert cmd.intent.yaw_rate_rad_s==cmd.intent.pitch_rate_rad_s==0
        errors.append(math.hypot(.2-pose.state.pan,.1-pose.state.tilt))
        applied.append(cmd.intent.reason)
    assert errors[-1]<.001 and errors[0]>.2
    assert 'tracking' in applied and 'safety_hold' in applied
    # Same camera timestamp is not new evidence, nor is a foreign source session.
    assert not session.observe(frame,now_ns=now)
    foreign=frame.model_copy(update={'frame':frame.frame.model_copy(update={'tracker_session':'foreign'})})
    assert not session.observe(foreign,now_ns=now)
    # Stop receiving panel/frames: normal core safety/freshness expires, not fake authority.
    cmd,_=session.tick(now_ns=now+800_000_000)
    assert cmd.intent.yaw_rate_rad_s==cmd.intent.pitch_rate_rad_s==0


def test_sim_profile_has_no_hardware_quantization_floor_or_bench_gain_import():
    profile=replace(ResidentControlProfile(),rate_limit=.01)
    assert profile.core(active=True).policy.max_travel_rad==3.
    with pytest.raises(ValueError,match='profile mismatch'):
        ResidentController(token(),control_config(),profile)


@pytest.mark.parametrize('manual',[False,True])
@pytest.mark.parametrize('enabled,readable',[(False,True),(True,False),(False,False)])
def test_fire_ctrl_withdrawal_stops_sim_mount_manual_and_auto(manual,enabled,readable):
    profile=ResidentControlProfile();tok=token(profile);bridge=ResidentMotionBridge()
    bridge.switch(tok,SimulatedBackend(),now_ns=1_000_000_000)
    session=ResidentController(tok,control_config(),profile,active=True)
    moving=False
    for tick in range(12):
        now=1_000_000_000+tick*20_000_000
        pose=bridge.sample(now_ns=now);assert session.pose(pose,now_ns=now)
        assert session.observe(snapshot(tok,now,tick,pose.state.pan,pose.state.tilt),now_ns=now)
        session.panel(panel(active=manual,control_cmd_enabled=True if tick<6 else enabled,
            control_cmd_valid=True if tick<6 else readable,joystick_rate_cmd=(.3,.2)),now_ns=now)
        intent,_=session.tick(now_ns=now)
        if tick<6:moving |= bool(intent.intent.yaw_rate_rad_s or intent.intent.pitch_rate_rad_s)
        else:assert (intent.intent.yaw_rate_rad_s,intent.intent.pitch_rate_rad_s)==(0.,0.)
        assert bridge.apply(intent,now_ns=now).accepted
    assert moving  # the denied segment follows real simulated movement
    assert bridge.backend.demand == [0., 0.]
    # A zero demand follows the versioned first-order SIM dynamics; do not
    # mistake its bounded deceleration for newly permitted motion.
    stopped=bridge.sample(now_ns=now+500_000_000).state
    assert abs(stopped.pan_rate)<1e-4 and abs(stopped.tilt_rate)<1e-4


def test_absolute_travel_holds_each_axis_at_its_own_bound_and_leaves_yaw_free():
    """User 2026-11-24: yaw free, pitch -10..45 deg, wherever the session started."""
    from types import SimpleNamespace
    from jetson.control.resident import ResidentControlProfile
    data = dict(controller=dict(yaw_kp=2, pitch_kp=2, rate_limit_rad_s=1., max_travel_rad=.15, travel_absolute=True),
                gimbal=dict(yaw_min_rad=None, yaw_max_rad=None, pitch_min_rad=-0.174533, pitch_max_rad=0.785398))
    profile = ResidentControlProfile.from_config(data, source_clock='jetson_monotonic')
    assert profile.travel_absolute and profile.yaw_max_rad is None and profile.pitch_min_rad == -0.174533
    core = profile.core(active=True)
    held = core._travel_held
    assert held(SimpleNamespace(yaw_rad=25.0, pitch_rad=0.0), (1.0, 0.0)) == (False, False)     # yaw: no bound
    assert held(SimpleNamespace(yaw_rad=0.0, pitch_rad=0.784), (0.0, 0.5)) == (False, True)     # pitch at 45
    assert held(SimpleNamespace(yaw_rad=0.0, pitch_rad=0.784), (0.0, -0.5)) == (False, False)   # back is fine
    assert held(SimpleNamespace(yaw_rad=0.0, pitch_rad=-0.174), (0.0, -0.5)) == (False, True)   # pitch at -10
    radius = ResidentControlProfile.from_config(dict(controller=dict(data['controller'], travel_absolute=False)),
                                                source_clock='jetson_monotonic')
    assert not radius.travel_absolute and radius.core(active=True).policy.travel_bounds_rad is None
