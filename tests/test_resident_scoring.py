"""Frozen-frame scoring; synthetic selections never enter a controller."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

from common.perception import PerceptionSnapshotV2
from common.runtime_state import RuntimePerception
from common.control_activity import AppliedControlActivity
from common.sim_score import ScoreResetRequest
from pc.sim_camera import PlannerScoreSample
from tests.test_resident_sim import renderer,commit,pose,posed


def snapshot(token,frame_id,stamp,*,selected=True):
    return PerceptionSnapshotV2.model_validate(dict(sequence=frame_id,
        frame=dict(tracker_session=token.source_session,frame_id=frame_id,source_time_ns=stamp,
            received_time_ns=1_000_000_000,observed_time_ns=1_000_000_001,
            source_clock_domain='pc_monotonic',receive_clock_domain='jetson_monotonic',
            observation_clock_domain='jetson_monotonic',source_identity_verified=True,width=160,height=90),
        tracks=[dict(track_id=8,class_id='drone',confidence=1.,missed_frames=0,
            box=dict(x=.45,y=.45,w=.1,h=.1))],
        selection=None if not selected else dict(track_id=8,source_frame_id=frame_id,applied_frame_id=frame_id,
            selected_time_ns=1_000_000_001,selection_clock_domain='jetson_monotonic',policy='fixture')))


def test_scoring_uses_frozen_geometry_and_applied_tracking_not_current_pose():
    owner=renderer();token=commit(owner,1,scene='swarm')
    camera=owner.camera;scenario=camera._planner_eval
    scenario.active=[NS(target_id=99,aim_dwell_s=0.,last_aim_frame_id=None)]
    scenario.engage_dwell_s=10.
    sample=PlannerScoreSample(1,((99,(80.,45.),True),),True)
    # Force all current-frame projection attempts to fail: scoring must not use
    # today's camera pose/target positions to assess yesterday's actual frame.
    camera._project_planner_eval_targets=Mock(side_effect=AssertionError('current projection consulted'))
    camera._laser_miss_px=Mock(side_effect=AssertionError('current laser projection consulted'))
    camera.apply_cam_state(pan=1.,tilt=.5)
    assert camera.apply_score_sample(snapshot(token,1,2_000_000_000),sample)
    target=scenario.active[0]
    assert target.aim_dwell_s>0
    assert camera.get_pose()['pan']==1.
    paused=PlannerScoreSample(2,sample.projected,False)
    assert camera.apply_score_sample(snapshot(token,2,2_016_000_000),paused)
    assert target.aim_dwell_s==0.  # Panel-gated applied activity matters.
    assert not camera.apply_score_sample(snapshot(token,3,2_032_000_000,selected=False),sample)


def test_resident_feedback_requires_exact_recent_frame_token_and_no_replay():
    owner=renderer();token=commit(owner,1,scene='swarm')
    assert posed(owner,token,1_000_000_000,2_010_000_000)
    frame_id,stamp,_=owner.frame(now_ns=2_011_000_000)
    score=Mock(return_value=True);owner.camera.apply_score_sample=score
    message=RuntimePerception(token=token,snapshot=snapshot(token,frame_id,stamp))
    assert not owner.feedback(message,now_ns=stamp-1)
    wrong=message.model_copy(update={'snapshot':message.snapshot.model_copy(update={
        'frame':message.snapshot.frame.model_copy(update={'source_time_ns':stamp+1})})})
    assert not owner.feedback(wrong,now_ns=stamp+20_000_000)
    assert owner.feedback(message,now_ns=stamp+20_000_000)
    assert not owner.feedback(message,now_ns=stamp+21_000_000)
    score.assert_called_once()
    assert posed(owner,token,1_020_000_000,2_030_000_000)
    next_id,next_stamp,_=owner.frame(now_ns=2_031_000_000)
    late=RuntimePerception(token=token,snapshot=snapshot(token,next_id,next_stamp))
    assert not owner.feedback(late,now_ns=next_stamp+250_000_001)
    reset=ScoreResetRequest(source_session=token.source_session,client_session='test',request_id=1)
    assert owner.clear_score(reset.model_dump_json())['ok']
    assert not owner.score_frames and not owner.feedback(late,now_ns=next_stamp+10_000_000)
    new=commit(owner,2,scene='swarm')
    assert new!=token and not owner.feedback(message,now_ns=stamp+30_000_000)


def test_scoring_applied_tracking_is_clock_qualified_not_held_forever_with_pose():
    owner=renderer();token=commit(owner,1,scene='swarm')
    state=pose(token,1_000_000_000)
    activity=AppliedControlActivity(backend='sim',session='sink',sequence=1,
        created_monotonic_ns=1_000_000_000,mode='live',reason='tracking',applied=True)
    state=state.model_copy(update={'state':state.state.model_copy(update={'control_activity':activity})})
    assert owner.pose(pose(token,985_000_000),now_ns=1_995_000_000)
    assert owner.pose(state,now_ns=2_010_000_000)
    frame_id,_,_=owner.frame(now_ns=2_011_000_000)
    assert owner.score_frames[frame_id][1].tracking_applied
    # Pose remains within100ms but applied tracking evidence is over50ms old.
    later=state.model_copy(update={'state':state.state.model_copy(update={
        'pan_sample_monotonic_ns':1_060_000_000,'tilt_sample_monotonic_ns':1_060_000_000,
        'state_monotonic_ns':1_060_000_000})})
    assert owner.pose(later,now_ns=2_070_000_000)
    frame_id,_,_=owner.frame(now_ns=2_080_000_000)
    assert not owner.score_frames[frame_id][1].tracking_applied
