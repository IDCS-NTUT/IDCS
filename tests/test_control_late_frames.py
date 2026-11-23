"""Deterministic admission/coast contracts. No devices, GPU, network or clocks."""
from dataclasses import replace

import pytest

from common.schemas import (CamState, ControlObservation, ControlTargetObservation,
    ControlGimbalObservation, ControlSafetyObservation, ControlTransportObservation)
from common.runtime_state import MotionPose
from jetson.control.pid import AxisPIDConfig, BasicPID
from jetson.control.timing import ClockBounds, TimingVerdict, TimeInterval
from jetson.control.video_controller import VideoControllerCore, VideoControllerPolicy
from jetson.control.resident import ResidentController, ResidentControlProfile
from tests.test_resident_motion import token, control_config, panel, snapshot

MS = 1_000_000


def observation(sequence, now, *, source=None, frame=None, track=1, error=.1):
    return ControlObservation(sequence=sequence, created_monotonic_ns=now,
        source_frame_id=sequence if frame is None else frame,
        source_time_ns=now-50*MS if source is None else source,
        source_clock_domain='pc_monotonic', source_identity_verified=True,
        frame_received_time_ns=now-10*MS, frame_receive_clock_domain='jetson_monotonic',
        frame_observed_time_ns=now-5*MS, frame_observation_clock_domain='jetson_monotonic',
        target=ControlTargetObservation(valid=True,track_id=track,
            bearing_error_rad=(error,0.),target_center_px=(640.,360.),
            aim_reference_px=(640.,360.),pixel_error=(0.,0.)),
        gimbal=ControlGimbalObservation(valid=True,yaw_rad=0.,pitch_rad=0.,
            yaw_rate_rad_s=0.,pitch_rate_rad_s=0.,sample_age_ms=0.),
        safety=ControlSafetyObservation(valid=True,auto_allowed=True,manual_active=False,
            emergency_active=False,sample_age_ms=0.),transport=ControlTransportObservation())


def ready_core():
    axis=AxisPIDConfig(2.,0.,0.,0.,.8,3.5)
    core=VideoControllerCore(BasicPID(axis,axis),VideoControllerPolicy(
        live_authorized=True,max_travel_rad=1.,coast_ns=500*MS))
    for index in range(12):
        now=1_000_000_000+index*20*MS;obs=observation(index+1,now)
        for offset in (-MS,MS):
            stamp=obs.source_time_ns+offset
            assert core.observe_cam_state(CamState(frame_id=index*2+(offset>0),src_ts_ms=0,
                state_monotonic_ns=stamp,pan_sample_monotonic_ns=stamp,
                tilt_sample_monotonic_ns=stamp,pan=0.,tilt=0.))
        result=core.decide(obs,ClockBounds.identity(now))
    assert result.feedforward.valid and result.intent.reason=='tracking'
    return core,obs,result


def test_late_valid_target_coasts_last_on_time_prediction_then_holds():
    core,last,tracking=ready_core();previous=tracking
    for index,delta in enumerate([160,200,400,500]):
        late=observation(20+index,last.created_monotonic_ns+delta*MS,
            source=last.source_time_ns+(index+1)*MS,track=99,error=-.8)
        result=core.decide(late,ClockBounds.identity(late.created_monotonic_ns))
        assert result.intent.reason=='coasting' and result.intent.yaw_rate_rad_s>0
        assert core.pid.track_id==1  # late target cannot replace or poison the prediction
        assert not result.feedforward.valid
        from jetson.control.diagnostics import build_diagnostics
        diagnostics=build_diagnostics(late,result,feedforward_scale=0.,
            created_monotonic_ns=late.created_monotonic_ns)
        assert diagnostics.timing.source_frame_age_ms==pytest.approx(
            (late.created_monotonic_ns-late.source_time_ns)/1e6)
        assert diagnostics.timing.source_frame_age_ms>150
        assert abs(result.intent.yaw_rate_rad_s-previous.intent.yaw_rate_rad_s)<=3.5*(result.intent.issued_monotonic_ns-previous.intent.issued_monotonic_ns)/1e9+1e-9
        previous=result
    expired=observation(30,last.created_monotonic_ns+500*MS+1,
        source=last.source_time_ns+5*MS,track=99,error=-.8)
    result=core.decide(expired,ClockBounds.identity(expired.created_monotonic_ns))
    assert result.intent.reason=='capture_age_out_of_bounds'
    assert result.intent.yaw_rate_rad_s==result.intent.pitch_rate_rad_s==0.
    fresh=observation(31,expired.created_monotonic_ns+20*MS)
    assert core.decide(fresh,ClockBounds.identity(fresh.created_monotonic_ns)).intent.reason=='tracking'


def test_duplicate_on_time_frame_does_not_extend_the_coast_deadline():
    core,last,_=ready_core()
    repeated=observation(20,last.created_monotonic_ns+90*MS,
        source=last.source_time_ns,frame=last.source_frame_id)
    assert core.decide(repeated,ClockBounds.identity(repeated.created_monotonic_ns)).intent.reason=='tracking'
    late=observation(21,last.created_monotonic_ns+500*MS+1,source=last.source_time_ns+MS)
    result=core.decide(late,ClockBounds.identity(late.created_monotonic_ns))
    assert result.intent.reason=='capture_age_out_of_bounds' and result.intent.yaw_rate_rad_s==0.


def test_no_on_time_prediction_means_late_frame_holds():
    core,_,_=ready_core();core.reset()
    late=observation(50,3_000_000_000,source=2_000_000_000)
    result=core.decide(late,ClockBounds.identity(late.created_monotonic_ns))
    assert result.intent.reason=='capture_age_out_of_bounds' and result.intent.yaw_rate_rad_s==0.


@pytest.mark.parametrize('fault,reason',[
    ('emergency','safety_hold'),('auto_off','safety_hold'),('stale_panel','safety_hold'),
    ('gimbal','gimbal_invalid'),('stale_pose','gimbal_invalid'),
    ('identity','frame_identity_unverified'),('clock','clock_unavailable'),
    ('clock_stale','clock_sample_stale'),('regression','source_frame_regressed'),
    ('sequence','observation_sequence_nonmonotonic'),('local_order','local_timestamps_out_of_order')])
def test_late_coast_never_waives_other_gates(fault,reason):
    core,last,_=ready_core();late=observation(20,last.created_monotonic_ns+160*MS,source=last.source_time_ns+MS)
    clock=ClockBounds.identity(late.created_monotonic_ns)
    if fault=='emergency':late=late.model_copy(update={'safety':late.safety.model_copy(update={'emergency_active':True})})
    if fault=='auto_off':late=late.model_copy(update={'safety':late.safety.model_copy(update={'auto_allowed':False})})
    if fault=='stale_panel':late=late.model_copy(update={'safety':late.safety.model_copy(update={'sample_age_ms':751.})})
    if fault=='gimbal':late=late.model_copy(update={'gimbal':late.gimbal.model_copy(update={'valid':False})})
    if fault=='stale_pose':late=late.model_copy(update={'gimbal':late.gimbal.model_copy(update={'sample_age_ms':101.})})
    if fault=='identity':late=late.model_copy(update={'source_identity_verified':False})
    if fault=='clock':clock=None
    if fault=='clock_stale':clock=ClockBounds.identity(late.created_monotonic_ns-151*MS)
    if fault=='regression':late=late.model_copy(update={'source_frame_id':1})
    if fault=='sequence':late=late.model_copy(update={'sequence':last.sequence})
    if fault=='local_order':late=late.model_copy(update={'frame_observed_time_ns':late.created_monotonic_ns+1})
    result=core.decide(late,clock)
    assert result.intent.reason==reason and result.intent.yaw_rate_rad_s==result.intent.pitch_rate_rad_s==0.


def test_future_capture_is_not_lateness():
    assert not TimingVerdict(False,'capture_age_out_of_bounds',TimeInterval(-MS,MS)).capture_too_old


def ready_hil(source_clock='jetson_monotonic',coast=.5):
    profile=ResidentControlProfile(source_clock=source_clock,coast_s=coast)
    session=ResidentController(token(profile,backend='real'),control_config(),profile,active=True)
    now=2_000_000_000
    hil_tick(session,now,1)
    assert session.hil_ready and session.hil_fault is None
    return session,now


def hil_tick(session,now,sequence,*,source=None,clock=True,pose=True):
    if pose:
        state=CamState(frame_id=sequence,src_ts_ms=0,state_monotonic_ns=now,
            pan_sample_monotonic_ns=now,tilt_sample_monotonic_ns=now,
            pan=0.,tilt=0.,pan_rate=0.,tilt_rate=0.,hardware_available=True)
        assert session.pose(MotionPose(token=session.token,state=state),now_ns=now)
    value=snapshot(session.token,now,sequence)
    value=value.model_copy(update={'frame':value.frame.model_copy(update={
        'source_clock_domain':session.profile.source_clock,
        'source_time_ns':value.frame.source_time_ns if source is None else source})})
    assert session.observe(value,now_ns=now)
    session.panel(panel(),now_ns=now)
    return session.tick(now_ns=now,clock=ClockBounds.identity(now) if clock else None,allow_pose_clock=False)[0]


@pytest.mark.parametrize('source_clock',['jetson_monotonic','pc_monotonic'])
def test_hil_isolated_late_frame_recovers_but_persistent_lateness_latches(source_clock):
    session,start=ready_hil(source_clock)
    hil_tick(session,start+160*MS,2,source=start-19*MS)
    assert session.hil_fault is None
    hil_tick(session,start+180*MS,3)
    assert session.hil_fault is None and session.hil_ready
    # The recovery is the new anchor; fresh-looking late arrivals cannot renew it.
    hil_tick(session,start+680*MS,4,source=start+161*MS)
    assert session.hil_fault is None
    stopped=hil_tick(session,start+680*MS+1,5,source=start+162*MS)
    assert session.hil_fault=='capture_age_out_of_bounds'
    assert stopped.intent.reason=='hil_source_fault' and stopped.intent.yaw_rate_rad_s==stopped.intent.pitch_rate_rad_s==0.
    hil_tick(session,start+700*MS,6)
    assert session.hil_fault=='capture_age_out_of_bounds'  # explicit new session required


def test_hil_clock_loss_and_pose_loss_still_latch_immediately():
    session,start=ready_hil('pc_monotonic')
    value=hil_tick(session,start+160*MS,2,source=start-19*MS,clock=False)
    assert session.hil_fault=='clock_unavailable' and value.intent.reason=='hil_source_fault'
    session,start=ready_hil()
    value=hil_tick(session,start+160*MS,2,pose=False)
    # Pose loss holds at zero for up to HIL_HOLD_GRACE_NS (a pause's bus block, rehearsal 2026-11-23), then latches.
    assert session.hil_fault is None and value.intent.reason=='hil_source_hold'
    assert (value.intent.yaw_rate_rad_s,value.intent.pitch_rate_rad_s)==(0.,0.)
    value=hil_tick(session,start+160*MS+session.HIL_HOLD_GRACE_NS+20*MS,3,pose=False)
    assert session.hil_fault and value.intent.reason=='hil_source_fault'


def test_hil_without_coasting_keeps_immediate_late_fault():
    session,start=ready_hil(coast=None)
    value=hil_tick(session,start+160*MS,2,source=start-19*MS)
    assert session.hil_fault=='capture_age_out_of_bounds' and value.intent.reason=='hil_source_fault'


def test_hil_repeated_on_time_frame_cannot_extend_lateness_grace():
    session,start=ready_hil()
    now=start+90*MS
    state=CamState(frame_id=2,src_ts_ms=0,state_monotonic_ns=now,
        pan_sample_monotonic_ns=now,tilt_sample_monotonic_ns=now,
        pan=0.,tilt=0.,hardware_available=True)
    assert session.pose(MotionPose(token=session.token,state=state),now_ns=now)
    session.panel(panel(),now_ns=now)
    session.tick(now_ns=now)
    assert session.hil_fault is None
    value=hil_tick(session,start+500*MS+1,2,source=start-19*MS)
    assert session.hil_fault=='capture_age_out_of_bounds' and value.intent.reason=='hil_source_fault'


def test_coasted_old_track_cannot_engage_a_different_late_target():
    from jetson.control.engagement import EngagementMonitor
    core,last,_=ready_core()
    late=observation(20,last.created_monotonic_ns+160*MS,
        source=last.source_time_ns+MS,track=99,error=-.8)
    late=late.model_copy(update={'safety':late.safety.model_copy(update={'fire':True,'fire_arm':True})})
    result=core.decide(late,ClockBounds.identity(late.created_monotonic_ns))
    record=EngagementMonitor().update(late,result.intent,steering_track_id=core.pid.track_id)
    assert result.intent.reason=='coasting' and core.pid.track_id==1
    assert record['type']=='engage_refused' and record['why']=='coasted_track_mismatch'


def test_hil_late_frame_with_other_timing_fault_has_no_grace():
    session,start=ready_hil()
    now=start+160*MS
    state=CamState(frame_id=2,src_ts_ms=0,state_monotonic_ns=now,
        pan_sample_monotonic_ns=now,tilt_sample_monotonic_ns=now,
        pan=0.,tilt=0.,hardware_available=True)
    assert session.pose(MotionPose(token=session.token,state=state),now_ns=now)
    value=snapshot(session.token,now,2)
    value=value.model_copy(update={'frame':value.frame.model_copy(update={
        'source_time_ns':start-19*MS,'frame_id':0})})
    assert session.observe(value,now_ns=now)
    session.panel(panel(),now_ns=now)
    stopped,_=session.tick(now_ns=now)
    assert session.hil_fault and stopped.intent.reason=='hil_source_fault'
