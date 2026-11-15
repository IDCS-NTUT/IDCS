"""Display cohort/age tests, no GPU/GPIO/clock assumptions or motor services."""
import copy
import json
import time

import pytest
import zmq

from common.runtime_display import RuntimeDisplayState
from common.runtime_state import RuntimePerception, RuntimeSelection
from common.runtime_status_reader import RuntimeStatusReader
from common.runtime_telemetry import RuntimeSceneTelemetry
from common.sim_score import SwarmScore
from jetson.motion.backends import SimulatedBackend
from jetson.motion.bridge import ResidentMotionBridge
from tests.test_resident_telemetry import session
from tests.test_resident_motion import snapshot


def fixture(*,sim=False):
    owner, now = session(pc=sim)
    owner.tick(now_ns=now)
    telemetry = owner.last_telemetry
    bridge = ResidentMotionBridge()
    bridge.switch(owner.token, SimulatedBackend(), now_ns=now)
    pose = bridge.sample(now_ns=now)
    perception = snapshot(owner.token, now, 1)
    if sim:
        perception = perception.model_copy(update={'frame':perception.frame.model_copy(update={
            'source_clock_domain':'pc_monotonic', 'source_time_ns':10_000_000_000})})
    perception = RuntimePerception(token=owner.token, snapshot=perception)
    state = dict(runtime=dict(token=owner.token.model_dump(), revision=1,
        selection=RuntimeSelection(source='sim' if sim else 'camera', backend='simulated',
            execution='active').model_dump()))
    return state, dict(pose=pose, diagnostics=telemetry, perception=perception)


@pytest.mark.parametrize('sim',[False,True])
def test_applied_cohort_is_required_and_ages_never_subtract_remote_clocks(sim):
    state, messages = fixture(sim=sim)
    display = RuntimeDisplayState()
    assert not display.receive('pose',messages['pose'].model_dump_json(),900000.)
    assert display.on_agent(state,900000.)
    for name,message in messages.items():assert display.receive(name,message.model_dump_json(),900000.)
    view = display.view(900000.01)
    assert view.source==('SIM-ONLY' if sim else 'CAMERA')
    assert view.pose['pan']==0 and view.pose_age_s==pytest.approx(.01)
    assert view.diagnostics['reason']=='tracking' and view.perception['tracks']
    assert 'transit unknown' in view.age_basis and 'not frame-joined' in view.age_basis
    assert display.view(900000.26).pose is None
    assert display.view(900000.01,video_live=False).source=='UNAVAILABLE'


def test_duplicate_or_relabelled_frozen_samples_cannot_renew_receipt_age():
    state,messages = fixture();display = RuntimeDisplayState();display.on_agent(state,100.)
    for name,message in messages.items():
        assert display.receive(name,message.model_dump_json(),100.)
        assert not display.receive(name,message.model_dump_json(),100.2)
    frozen=messages['perception'].model_dump(mode='json')
    frozen['snapshot']['sequence']+=1
    assert not display.receive('perception',json.dumps(frozen),100.2)
    assert display.on_agent(state,100.2)
    assert all(display.current(name,100.26)[0] is None for name in messages)


def test_pose_age_includes_actual_axis_sample_lag_not_just_publication_age():
    state,messages = fixture();display = RuntimeDisplayState();display.on_agent(state,10.)
    pose=messages['pose']
    pose=pose.model_copy(update={'state':pose.state.model_copy(update={
        'pan_sample_monotonic_ns':pose.state.state_monotonic_ns-200_000_000})})
    assert display.receive('pose',pose.model_dump_json(),10.)
    assert display.view(10.03).pose_age_s==pytest.approx(.23)
    assert display.view(10.06).pose is None


@pytest.mark.parametrize('dimension',['tracking_revision','backend_epoch','source_session'])
def test_new_applied_epoch_clears_every_old_value_even_with_same_source(dimension):
    state,messages = fixture();display = RuntimeDisplayState();display.on_agent(state,10.)
    for name,message in messages.items():display.receive(name,message.model_dump_json(),10.)
    new=copy.deepcopy(state);token=new['runtime']['token']
    token[dimension]=token[dimension]+1 if dimension!='source_session' else 'new-source'
    new['runtime']['revision']+=1
    # Requested state, even if entirely different, never chooses a cohort.
    requested=copy.deepcopy(state);requested['runtime']['requested']=new['runtime']['selection']
    assert display.on_agent(requested,10.01) and display.view(10.01).pose is not None
    assert display.on_agent(new,10.02) and not display.samples
    assert not display.on_agent(state,10.03)
    for name,message in messages.items():assert not display.receive(name,message.model_dump_json(),10.03)


def test_new_coordinator_retires_old_status_and_does_not_inherit_data():
    state,messages=fixture();display=RuntimeDisplayState();display.on_agent(state,10.)
    display.receive('pose',messages['pose'].model_dump_json(),10.)
    new=copy.deepcopy(state);new['runtime']['token']['coordinator_session']='replacement'
    new['runtime']['revision']=0
    assert display.on_agent(new,10.1) and not display.samples
    assert not display.on_agent(state,10.2)
    assert display.view(15.2).source=='UNAVAILABLE'


def test_legacy_unknown_malformed_conflicting_status_and_cross_source_inputs_refused():
    state,messages=fixture();display=RuntimeDisplayState()
    assert not display.on_agent({},10.)
    assert display.on_agent(state,10.)
    bad=copy.deepcopy(state);bad['runtime']['revision']=True
    assert not display.on_agent(bad,10.)
    bad=copy.deepcopy(state);bad['runtime']['token']['tracking_revision']+=1
    assert not display.on_agent(bad,10.)  # same revision cannot describe another token.
    wrong=messages['perception'].model_dump(mode='json')
    wrong['snapshot']['frame']['source_clock_domain']='pc_monotonic'
    assert not display.receive('perception',json.dumps(wrong),10.)
    with pytest.raises(ValueError):display.receive('pose',messages['pose'].state.model_dump_json(),10.)
    with pytest.raises(ValueError):display.receive('pose',' ' * 262145,10.)
    assert not display.receive('pose',messages['pose'].model_dump_json(),float('nan'))


def test_standby_retires_visible_samples_without_fabricated_zero_pose():
    state,messages=fixture();display=RuntimeDisplayState();display.on_agent(state,10.)
    display.receive('pose',messages['pose'].model_dump_json(),10.)
    standby=copy.deepcopy(state);standby['runtime'].update(revision=2,selection=RuntimeSelection().model_dump())
    standby['runtime']['token'].update(backend_epoch=2,backend='disabled')
    assert display.on_agent(standby,10.01)
    assert display.view(10.01).source=='UNAVAILABLE' and display.view(10.01).pose is None


def test_scene_counters_are_token_scoped_and_relay_cannot_refresh_frozen_samples():
    state,messages=fixture(sim=True);state['runtime']['selection']['scene']='swarm'
    display=RuntimeDisplayState();display.on_agent(state,10.)
    display.receive('pose',messages['pose'].model_dump_json(),10.)
    score=SwarmScore(epoch=0,active=2,spawned=3,eliminated=1,breached=0)
    scene=RuntimeSceneTelemetry(token=messages['pose'].token,frame_id=10,source_time_ns=900000000000,
        scene='swarm',score=score,relay_age_ns=200_000_000)
    assert display.receive('scene',scene.model_dump_json(),10.)
    assert display.view(10.01).pose['swarm_score']['eliminated']==1
    repeated=scene.model_copy(update={'relay_age_ns':240_000_000})
    assert not display.receive('scene',repeated.model_dump_json(),10.04)
    assert display.view(10.06).pose['swarm_score'] is None
    wrong=scene.model_copy(update={'scene':'single','score':None,'frame_id':11})
    assert not display.receive('scene',wrong.model_dump_json(),10.07)
    new=copy.deepcopy(state);new['runtime']['revision']+=1
    new['runtime']['selection']['processing']='roi';new['runtime']['token']['tracking_revision']+=1
    assert display.on_agent(new,10.08)
    assert display.view(10.08).processing_mode=='roi' and display.view(10.08).pose is None
    assert not display.receive('scene',scene.model_dump_json(),10.09)


def test_scene_producer_only_labels_an_actual_rendered_frame_without_truth_targets():
    from tests.test_resident_sim import renderer,commit,posed
    owner=renderer();token=commit(owner,1,scene='swarm')
    assert owner.scene_telemetry(1,2_000_000_000) is None
    posed(owner,token,1_000_000_000,2_010_000_000)
    frame_id,stamp,_image=owner.frame(now_ns=2_011_000_000)
    message=owner.scene_telemetry(frame_id,stamp)
    assert message.token==token and message.score.active>0
    assert not {'pose','targets','target_catalog','observation','intent'}&message.model_dump().keys()
    assert owner.scene_telemetry(frame_id+1,stamp) is None
    commit(owner,2,processing='roi')
    assert owner.scene_telemetry(frame_id,stamp) is None


def test_pi_hud_uses_current_resident_sim_pose_without_hardware_or_legacy_relay():
    pytest.importorskip('cairo')
    from rpi.display.hud import PanelHudState,PiHudRenderer
    state,messages=fixture(sim=True);hud=PanelHudState(resident=True)
    hud.resident.on_agent(state,10.)
    for name,message in messages.items():hud.resident.receive(name,message.model_dump_json(),10.)
    view=hud.view(10.01,mode='sim',source_session='ignored-old-legacy-session')
    assert view.pose['hardware_available'] is False
    renderer=PiHudRenderer();renderer.render(1280,720,view)
    assert {'attitude','tracking_error','feedforward_indicator','source_status'}<=set(renderer.elements)
    assert renderer.reticle_mode=='YOLO'
    new=copy.deepcopy(state);new['runtime']['revision']+=1
    new['runtime']['selection']['processing']='roi';new['runtime']['token']['tracking_revision']+=1
    hud.resident.on_agent(new,10.02)
    renderer.render(1280,720,hud.view(10.03,mode='sim'))
    assert renderer.reticle_mode=='ROI' and 'attitude' not in renderer.elements


def test_pc_hud_renders_same_applied_mode_and_sim_metrics():
    pytest.importorskip('PIL')
    import numpy as np
    from pc.v2_hud import V2HudRenderer
    from common.schemas import CamState
    state,messages=fixture(sim=True);display=RuntimeDisplayState();display.on_agent(state,10.)
    for name,message in messages.items():display.receive(name,message.model_dump_json(),10.)
    view=display.view(10.01)
    renderer=V2HudRenderer(hfov_deg=135,vfov_deg=73,authority_label=view.source)
    frame=np.zeros((720,1280,3),dtype=np.uint8)
    report=renderer.render(frame,snapshot=messages['perception'].snapshot,
        cam_state=CamState.model_validate(view.pose),control_cmd=None,
        control_diagnostics=messages['diagnostics'].diagnostics,cam_state_age_s=view.pose_age_s,
        diagnostics_age_s=view.diagnostics_age_s,perception_age_s=view.perception_age_s,
        processing_mode=view.processing_mode)
    assert report.reticle_mode=='YOLO' and {'attitude','tracking_error'}<=set(report.elements)
    report=renderer.render(frame,snapshot=None,cam_state=None,control_cmd=None,processing_mode='roi')
    assert report.reticle_mode=='ROI' and 'attitude' not in report.elements


def test_pi_applied_switch_retires_old_status_rows_without_resetting_physical_panel():
    pytest.importorskip('gi');pytest.importorskip('cairo')
    from types import SimpleNamespace as NS
    from rpi.operator_display import OperatorDisplay
    from rpi.display.hud import PanelHudState
    from rpi.display.status import SystemStatus
    state,messages=fixture();app=OperatorDisplay.__new__(OperatorDisplay)
    app.hud_state=PanelHudState(resident=True);app.status=SystemStatus();app._agent_message=None
    app.status.on_panel(dict(manual_active=True),10.)
    reply=NS(state=state,ok=True,command='status',config=None)
    app._on_reply(reply,10.)
    app.status.on_snapshot(messages['perception'].snapshot.model_dump(mode='json'),10.)
    app.status.on_diagnostics(messages['diagnostics'].diagnostics.model_dump(mode='json'),10.)
    assert app.status.tracks and app.status.controller_reason=='tracking'
    new=copy.deepcopy(state);new['runtime']['revision']+=1
    new['runtime']['token']['tracking_revision']+=1
    app._on_reply(NS(state=new,ok=True,command='status',config=None),10.01)
    assert not app.status.tracks and app.status.controller_reason is None
    assert app.status.panel_state['manual_active']
    app._on_reply(reply,10.02)
    assert app.status.agent_state['runtime']['revision']==2


def test_status_reader_sends_only_status_and_recovers_without_blocking():
    context=zmq.Context();server=context.socket(zmq.REP);server.setsockopt(zmq.LINGER,0)
    port=server.bind_to_random_port('tcp://127.0.0.1')
    reader=RuntimeStatusReader(context,f'tcp://127.0.0.1:{port}')
    state,_=fixture()
    try:
        assert reader.poll(1.) is None
        assert server.poll(1000)
        assert server.recv_json()==dict(type='OperatorCommand',command='status')
        server.send_json(dict(ok=True,state=state))
        deadline=time.monotonic()+1;received=None
        while received is None and time.monotonic()<deadline:
            received=reader.poll(1.01);time.sleep(.001)
        assert received==state
        reader.poll(1.3);assert server.poll(1000);server.recv()
        reader.poll(2.)  # abandon this unanswered request, never block display.
        server.send_json(dict(ok=True,state={'wrong':'late'}))
        reader.poll(2.01)
        assert server.poll(1000)
        assert server.recv_json()['command']=='status'
        server.send_json(dict(ok=False,state=state))
        assert reader.poll(2.02) is None
        assert not hasattr(reader,'submit')
    finally:
        reader.close();server.close(0);context.term()


def test_all_applied_scene_names_reach_display_pose_without_binary_inference():
    for name in ('single','fast','swarm'):
        state,messages=fixture(sim=True)
        state['runtime']['selection']['scene']=name
        display=RuntimeDisplayState();assert display.on_agent(state,10.)
        assert display.receive('pose',messages['pose'].model_dump_json(),10.)
        assert display.view(10.01).pose['sim_scene']==name
