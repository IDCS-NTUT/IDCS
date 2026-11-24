from dataclasses import replace
import uuid
import pytest

from common.runtime_ipc import OwnerCommand
from common.runtime_state import MotionPose,RuntimeClockMapping,RuntimeSelection,RuntimeToken
from common.schemas import CamState
from jetson.control.resident import ResidentControlProfile
from pc.resident_sim import ResidentSimRenderer,pose_age_bounds
from pc.sim_camera import SimCamera


def renderer():
    camera=SimCamera(160,90,renderer_name='cpu',fps_hz=60)
    scenes=dict(single=dict(mode='static_targets',targets=[dict(sprite='drone',width=.35,
        ground=[0.,-2.],ground_y=1.)],cubes=[],buildings=[]),
        swarm=dict(mode='planner_eval',planner_eval=dict(seed=11,max_active_targets=2),buildings=[],cubes=[]))
    return ResidentSimRenderer(camera,scenes)


def test_status_exposes_applied_selection_for_read_only_parked_proof():
    owner=renderer()
    first=owner.handle(OwnerCommand(request_id='status1',phase='status'),now_ns=1)
    assert first['selection'] is None and first['token'] is None
    commit(owner,1)
    second=owner.handle(OwnerCommand(request_id='status2',phase='status'),now_ns=1_000_000_002)
    assert second['selection']['source']=='sim' and second['token']['backend']=='simulated'


def commit(owner,epoch,scene='single',processing='yolo',source='sim'):
    profile=ResidentControlProfile(source_clock='pc_monotonic')
    token=RuntimeToken(coordinator_session='test',source_session='source'+str(epoch),source_generation=epoch,
        tracking_revision=0,backend_epoch=epoch,backend='simulated',profile_digest=profile.digest)
    request=str(uuid.uuid4())
    owner.handle(OwnerCommand(request_id=request,phase='prepare',token=token,
        selection=RuntimeSelection(source=source,scene=scene,processing=processing,
            backend='simulated',execution='active')),now_ns=1_000_000_000)
    owner.handle(OwnerCommand(request_id=request,phase='commit',token=token),now_ns=1_000_000_001)
    return token


def pose(token,now,yaw=.1):
    return MotionPose(token=token,state=CamState(frame_id=1,src_ts_ms=0,state_monotonic_ns=now,
        pan_sample_monotonic_ns=now,tilt_sample_monotonic_ns=now,pan=yaw,tilt=.2,
        pan_rate=.3,tilt_rate=.1,hardware_available=False),
        clock_mapping=RuntimeClockMapping(offset_min_ns=999_000_000,offset_max_ns=1_001_000_000,
            observed_jetson_ns=now,max_drift_ppm=1500.))


def posed(owner,token,jetson_ns,receipt_ns,yaw=.1):
    """A pose and one 25 ms before it (refused if not newer than the last): a
    frame instant needs a sample on each side."""
    owner.pose(pose(token,jetson_ns-25_000_000,yaw),now_ns=receipt_ns-25_000_000)
    return owner.pose(pose(token,jetson_ns,yaw),now_ns=receipt_ns)


def test_scene_and_processing_switch_preserve_renderer_context_pose_and_wire_frame_counter():
    owner=renderer();gpu=owner.camera._renderer
    token=commit(owner,1)
    assert owner.frame(now_ns=2_010_000_000) is None
    assert posed(owner,token,1_000_000_000,2_010_000_000)
    first=owner.frame(now_ns=2_011_000_000)
    scene_generation=owner.camera.scene_generation
    token2=commit(owner,2,processing='roi')
    assert owner.camera.scene_generation==scene_generation
    assert not owner.pose(pose(token,1_020_000_000),now_ns=2_030_000_000)
    assert posed(owner,token2,1_020_000_000,2_030_000_000,.2)
    second=owner.frame(now_ns=2_031_000_000)
    assert second[0]==first[0]+1
    assert owner.camera.get_pose()['pan']==pytest.approx(.2)
    token3=commit(owner,3,scene='swarm')
    assert owner.camera.scene_generation==scene_generation+1
    assert owner.camera._renderer is gpu and owner.camera.planner_eval_enabled()
    assert posed(owner,token3,1_040_000_000,2_050_000_000,.3)
    third=owner.frame(now_ns=2_051_000_000)
    assert third[0]==second[0]+1 and owner.camera._frame_id==1
    commit(owner,4,source='camera')
    assert owner.frame(now_ns=2_060_000_000) is None
    assert owner.camera._renderer is gpu


def test_stale_mapping_and_pose_hold_no_local_prediction_or_fallback():
    owner=renderer();token=commit(owner,1)
    sample=pose(token,1_000_000_000)
    assert owner.pose(sample,now_ns=2_010_000_000)
    before=owner.camera.get_pose()
    assert owner.frame(now_ns=2_200_000_000) is None
    assert owner.camera.get_pose()==before
    assert owner.video_holds=={'pose clock mapping stale/future':1}
    assert owner.frame_ids.frames_sent==0  # No counter/PTS inflation from a held image.
    status=owner.handle(OwnerCommand(request_id='held-status',phase='status'),now_ns=2_200_000_001)
    assert status['video_holds']==dict(owner.video_holds)
    status['video_holds'].clear()
    assert owner.video_holds['pose clock mapping stale/future']==1
    assert not owner.pose(sample.model_copy(update={'clock_mapping':None}),now_ns=2_020_000_000)
    with pytest.raises(ValueError,match='stale/future'):
        pose_age_bounds(sample,pc_now_ns=1_500_000_000)


def test_causal_receipt_qualifies_a_fresh_pose_when_mapping_straddles_receive_time():
    owner=renderer();token=commit(owner,1)
    sample=pose(token,1_000_000_000)
    # Clock interval maps this sample to [1.999,2.001] seconds. A real message
    # received at2.000 supplies an additional causal upper bound of2.000.
    with pytest.raises(ValueError,match='stale/future'):
        pose_age_bounds(sample,pc_now_ns=2_000_000_000)
    low,high=pose_age_bounds(sample,pc_now_ns=2_000_000_000,received_pc_ns=2_000_000_000)
    assert low==0 and 1_000_000<=high<1_100_000
    assert owner.pose(pose(token,975_000_000),now_ns=1_975_000_000)
    assert owner.pose(sample,now_ns=2_000_000_000)
    assert owner.frame(now_ns=2_001_000_000) is not None
    later=pose_age_bounds(sample,pc_now_ns=2_020_000_000,received_pc_ns=2_000_000_000)
    assert later[0]==20_000_000 and later[1]>high


def test_duplicate_pose_cannot_refresh_its_original_causal_receipt_or_sample_age():
    owner=renderer();token=commit(owner,1);sample=pose(token,1_000_000_000)
    assert owner.pose(sample,now_ns=2_000_000_000)
    assert not owner.pose(sample,now_ns=2_050_000_000)
    assert owner.last_pose_received_ns==2_000_000_000
    assert owner.frame(now_ns=2_101_000_000) is None


def test_causal_receipt_cannot_hide_definitely_future_or_stale_samples():
    owner=renderer();token=commit(owner,1);sample=pose(token,1_000_000_000)
    assert not owner.pose(sample,now_ns=1_990_000_000)
    assert not owner.pose(sample,now_ns=2_101_000_000)
    with pytest.raises(ValueError,match='receipt'):
        pose_age_bounds(sample,pc_now_ns=2_000_000_000,received_pc_ns=2_001_000_000)


def test_invalid_scene_preparation_does_not_mutate_live_world():
    owner=renderer();commit(owner,1)
    specs=owner.camera._billboard_specs;generation=owner.camera.scene_generation
    with pytest.raises(ValueError):owner.camera.prepare_scene(dict(targets='wrong'))
    assert owner.camera._billboard_specs is specs and owner.camera.scene_generation==generation


def test_abort_after_applied_commit_stops_render_until_a_new_commit():
    owner=renderer();token=commit(owner,1)
    assert posed(owner,token,1_000_000_000,2_010_000_000)
    assert owner.frame(now_ns=2_011_000_000) is not None
    request=owner.committed_request
    owner.handle(OwnerCommand(request_id=request,phase='abort'),now_ns=2_012_000_000)
    before=owner.frame_ids.frames_sent
    assert owner.render_inhibited and owner.frame(now_ns=2_013_000_000) is None
    assert owner.frame_ids.frames_sent==before
    assert not owner.pose(pose(token,1_020_000_000),now_ns=2_030_000_000)
    # An idempotent replay of the old commit cannot resume its aborted output.
    owner.handle(OwnerCommand(request_id=request,phase='commit',token=token),now_ns=2_031_000_000)
    assert owner.render_inhibited
    fresh=commit(owner,2)
    owner.handle(OwnerCommand(request_id=request,phase='abort'),now_ns=2_032_000_000)
    assert not owner.render_inhibited  # A late old abort cannot stop the new epoch.
    assert posed(owner,fresh,1_040_000_000,2_050_000_000)
    assert owner.frame(now_ns=2_051_000_000) is not None


def test_aborting_only_a_preparation_preserves_the_committed_video():
    owner=renderer();token=commit(owner,1)
    request='next-scene'
    owner.handle(OwnerCommand(request_id=request,phase='prepare',token=token,
        selection=owner.selection),now_ns=2_000_000_000)
    owner.handle(OwnerCommand(request_id=request,phase='abort'),now_ns=2_001_000_000)
    assert owner.prepared is None and not owner.render_inhibited


def _commit_session(owner,epoch,session,processing):
    profile=ResidentControlProfile(source_clock='pc_monotonic')
    token=RuntimeToken(coordinator_session='test',source_session=session,source_generation=1,
        tracking_revision=epoch,backend_epoch=1,backend='simulated',profile_digest=profile.digest)
    request=str(uuid.uuid4())
    owner.handle(OwnerCommand(request_id=request,phase='prepare',token=token,
        selection=RuntimeSelection(source='sim',scene='single',processing=processing,
            backend='simulated',execution='active')),now_ns=1_000_000_000)
    owner.handle(OwnerCommand(request_id=request,phase='commit',token=token),now_ns=1_000_000_001)
    return token


def test_processing_only_switch_keeps_rendering_with_the_retained_fresh_pose():
    owner=renderer()
    token=_commit_session(owner,1,'same','yolo')
    assert posed(owner,token,1_000_000_000,2_010_000_000)
    first=owner.frame(now_ns=2_011_000_000)
    _commit_session(owner,2,'same','roi')          # same SIM session/scene/backend
    second=owner.frame(now_ns=2_012_000_000)        # no wait for a new-epoch pose
    assert second is not None and second[0]==first[0]+1


def test_session_change_still_waits_for_a_current_epoch_pose():
    owner=renderer()
    token=_commit_session(owner,1,'a','yolo')
    assert posed(owner,token,1_000_000_000,2_010_000_000)
    owner.frame(now_ns=2_011_000_000)
    _commit_session(owner,2,'b','roi')
    assert owner.frame(now_ns=2_012_000_000) is None


def test_seed_truth_names_the_rendered_frame_and_its_target_ids():
    owner=renderer();token=commit(owner,1)
    assert posed(owner,token,1_000_000_000,2_010_000_000)
    frame_id,source_ns,_=owner.frame(now_ns=2_011_000_000)
    truth=owner.seed_truth(frame_id,source_ns)
    assert truth['type']=='sim_seed_truth_v1' and truth['source_session']==token.source_session
    assert (truth['frame_id'],truth['source_time_ns'],truth['scene'])==(frame_id,source_ns,'single')
    assert len(truth['boxes'])==1 and all(0<=v<=1 for v in truth['boxes'][0])
    assert truth['scene_frame']==owner.camera._frame_id and truth['pose']==pytest.approx([.1,.2])
    # Only the frame just rendered: an older identity would pair a box with the wrong image.
    assert owner.seed_truth(frame_id-1,source_ns) is None
    assert owner.seed_truth(frame_id,source_ns+1) is None
    token2=commit(owner,2,scene='swarm')
    assert posed(owner,token2,1_020_000_000,2_030_000_000)
    frame_id,source_ns,_=owner.frame(now_ns=2_031_000_000)
    swarm=owner.seed_truth(frame_id,source_ns)
    # Swarm truth scores track retention per drone (tools.swarm_track_probe).
    assert swarm['scene']=='swarm' and len(swarm['ids'])==len(swarm['boxes'])


def test_seed_truth_endpoint_is_loopback_only():
    from pc.sim_runtime import main
    with pytest.raises(SystemExit):
        main(['--headers','tcp://127.0.0.1:1','--port','5000','--seed-truth-bind','tcp://0.0.0.0:25573','--check'])


def test_frame_shows_the_mount_interpolated_at_its_own_earlier_capture_time():
    owner=renderer();token=commit(owner,1)
    assert owner.pose(pose(token,1_000_000_000,.1),now_ns=2_000_000_000)
    assert owner.pose(pose(token,1_020_000_000,.2),now_ns=2_020_000_000)
    frame_id,source_ns,_=owner.frame(now_ns=2_010_000_000+owner.pose_delay_ns)
    assert source_ns==2_010_000_000
    state=owner.camera.get_pose()
    assert state['pan']==pytest.approx(.15) and state['pan_rate']==pytest.approx(5.)
    assert state['tilt']==pytest.approx(.2) and state['tilt_rate']==pytest.approx(0.)
    # No sample after the frame instant yet: hold, never extrapolate.
    assert owner.frame(now_ns=2_040_000_000) is None
    assert owner.video_holds['pose not bracketing frame time']==1
    assert owner.camera.get_pose()['pan']==pytest.approx(.15)


def test_sample_time_is_receipt_minus_the_exact_jetson_publication_interval():
    owner=renderer();token=commit(owner,1)
    late=pose(token,1_000_000_000)
    late=late.model_copy(update={'state':late.state.model_copy(update={'state_monotonic_ns':1_004_000_000})})
    # Drained at 2.009 s, received by the socket at 2.006 s, published 4 ms after sampling.
    assert owner.pose(late,now_ns=2_009_000_000,received_ns=2_006_000_000)
    assert owner.pose_samples[-1][0]==2_002_000_000 and owner.last_pose_received_ns==2_006_000_000


def test_uplink_capture_command_only_names_a_new_directory_under_its_root(tmp_path):
    from pc.sim_runtime import uplink_capture
    class Writer:
        def __init__(self):self.started=[]
        def start_capture(self,path):self.started.append(path);return dict(path=str(path))
        def stop_capture(self):return dict(frames=3)
    writer=Writer()
    reply=uplink_capture(writer,tmp_path,dict(type='SimUplinkCapture',on=True,name='run-lock-000'))
    assert reply['ok'] and writer.started==[tmp_path/'run-lock-000']
    for name in ('../escape','a/b','',' x','x'*81):
        assert not uplink_capture(writer,tmp_path,dict(on=True,name=name))['ok']
    assert uplink_capture(writer,tmp_path,dict(on=False))['summary']==dict(frames=3)


def _hil_stream(owner,token,*,gap_ns=40_000_000,frame_ns=24_000_000,span_ns=1_000_000_000):
    """Motor-feedback poses every ``gap_ns`` (SIM HIL), frames every ``frame_ns``; count rendered frames."""
    start=2_000_000_000;next_pose=start;rendered=0;t=start
    while t<start+span_ns:
        while next_pose<=t:
            owner.pose(pose(token,next_pose-1_000_000_000,.1+next_pose/1e12),now_ns=next_pose);next_pose+=gap_ns
        if owner.frame(now_ns=t) is not None:rendered+=1
        t+=frame_ns
    return rendered


def _as_real(owner):
    sel=owner.selection
    owner.selection=sel.model_copy(update=dict(backend='real')) if hasattr(sel,'model_copy') else replace(sel,backend='real')


def test_sim_hil_uses_its_own_render_delay_and_keeps_frames_flowing_on_feedback_rate_poses():
    """Rehearsal 2026-11-24: HIL poses 20-47 ms apart with the 18 ms software-SIM delay held most frames (~3 fps)."""
    owner=ResidentSimRenderer(renderer().camera,renderer().scenes,hil_pose_delay_ns=70_000_000)
    token=commit(owner,1)
    assert owner.current_pose_delay_ns()==owner.pose_delay_ns==18_000_000
    _as_real(owner)
    assert owner.current_pose_delay_ns()==70_000_000
    rendered=_hil_stream(owner,token)
    assert rendered>=38, rendered  # ~41 frame instants in 1 s, minus the first 70 ms before a bracket exists


def test_software_delay_on_feedback_rate_poses_starves_frames():
    owner=renderer();token=commit(owner,1)
    owner.hil_pose_delay_ns=owner.pose_delay_ns;_as_real(owner)
    assert _hil_stream(owner,token)<=25  # the HIL failure: most frame instants unbracketed and held


def test_hil_pose_delay_defaults_to_the_timing_tuning_and_is_bounded():
    from common import hil_timing
    owner=renderer()
    assert owner.hil_pose_delay_ns==hil_timing.tuning().ns('sim_hil_pose_delay_ms')
    with pytest.raises(ValueError,match='HIL pose delay'):
        ResidentSimRenderer(owner.camera,owner.scenes,hil_pose_delay_ns=150_000_000)


def test_modelled_render_pose_uses_the_software_sim_delay_and_measured_falls_back():
    owner=ResidentSimRenderer(renderer().camera,renderer().scenes,hil_pose_delay_ns=70_000_000)
    commit(owner,1);_as_real(owner)
    assert owner.current_pose_delay_ns()==70_000_000
    owner.last_pose=type('P',(),{'modelled':True})()
    assert owner.current_pose_delay_ns()==owner.pose_delay_ns==18_000_000
    owner.last_pose=type('P',(),{'modelled':False})()
    assert owner.current_pose_delay_ns()==70_000_000
