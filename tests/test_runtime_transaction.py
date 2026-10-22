from dataclasses import replace
import uuid
import pytest

from common.config import load_config_bundle,resolve_config_paths
from common.control import ControlConfig
from common.runtime_ipc import OwnerCommand
from common.runtime_state import RuntimeSelection
from jetson.control.resident import ResidentControlProfile
from jetson.control.resident_runtime import SoftwareControllerOwner
from jetson.deepstream.runtime_session import ResidentPerceptionSession
from jetson.motion.runtime import SoftwareMotionOwner
from jetson.runtime_transaction import RuntimeTransaction


def fixture():
    now=[10_000_000_000]
    config=load_config_bundle(resolve_config_paths('configs/base')).mutable_copy()
    owners={'bridge':SoftwareMotionOwner(),
        'controller':SoftwareControllerOwner(ControlConfig.from_raw_config(config,(1280,720))),
        'perception':ResidentPerceptionSession(lambda selection,token:selection,lambda prepared,token:None)}
    calls=[]
    def call(name,command):
        calls.append((name,command.phase))
        return owners[name].handle(command,now_ns=now[0])
    transaction=RuntimeTransaction(call,clock=lambda:now[0])
    return transaction,owners,now,calls


def start(transaction,profile=None,processing='yolo'):
    return transaction.transition(str(uuid.uuid4()),transaction.coordinator.revision,
        RuntimeSelection(source='camera',backend='simulated',execution='active',processing=processing),
        profile or ResidentControlProfile(),expected_session=transaction.coordinator.session)


def test_all_commits_precede_permit_and_expiry_requires_new_transition():
    transaction,owners,now,calls=fixture()
    result=start(transaction)
    assert not result['inhibited'] and not owners['bridge'].inhibited
    permit=calls.index(('bridge','permit'))
    assert all(calls.index((name,'commit'))<permit for name in owners)
    now[0]+=100_000_000
    owners['bridge'].poll(now[0])
    assert owners['bridge'].inhibited
    transaction.maintain()
    assert transaction.coordinator.inhibited and transaction.error
    assert not owners['bridge'].permit_allowed
    result=start(transaction,processing='roi')
    assert not result['inhibited'] and not owners['bridge'].inhibited
    assert result['revision']==2


def test_partial_commit_failure_cannot_enable_motion_and_abort_clears_preparation():
    transaction,owners,now,calls=fixture()
    original=transaction.call
    def fail(name,command):
        if name=='perception' and command.phase=='commit':raise TimeoutError('source commit unavailable')
        return original(name,command)
    transaction.call=fail
    result=start(transaction)
    assert result['inhibited'] and result['revision']==0
    assert owners['bridge'].inhibited and owners['controller'].inhibited
    assert ('bridge','permit') not in calls
    assert all(owner.prepared is None for owner in owners.values())
    transaction.call=original
    assert not start(transaction)['inhibited']


def test_role_restart_or_wrong_token_revokes_coordinator_lease():
    transaction,owners,now,calls=fixture()
    start(transaction)
    original=transaction.call
    def restarted(name,command):
        reply=original(name,command)
        if name=='perception' and command.phase=='status':reply=dict(reply,pid=reply['pid']+1)
        return reply
    transaction.call=restarted
    transaction.maintain()
    assert transaction.coordinator.inhibited and owners['bridge'].inhibited
    assert 'restarted' in transaction.error


def test_shadow_camera_owner_health_is_monitored_without_granting_motion():
    transaction,owners,now,calls=fixture()
    result=transaction.transition(str(uuid.uuid4()),0,RuntimeSelection(source='camera'),
        ResidentControlProfile(),expected_session=transaction.coordinator.session)
    assert result['inhibited'] and transaction.error is None
    assert ('perception','status') in calls and ('bridge','permit') not in calls
    original=transaction.call
    def restarted(role,command):
        reply=original(role,command)
        if role=='perception':reply=dict(reply,pid=reply['pid']+1)
        return reply
    transaction.call=restarted
    now[0]+=100_000_000
    transaction.maintain()
    assert 'restarted' in transaction.error
    assert owners['controller'].inhibited and owners['bridge'].inhibited
    assert ('bridge','permit') not in calls


def test_remote_process_session_change_is_not_hidden_by_same_numeric_pid():
    from tests.test_resident_sim import renderer
    transaction,owners,now,calls=fixture()
    owners['renderer']=renderer()
    origin=['PC-process-A'];original=transaction.call
    def call(role,command):
        reply=original(role,command)
        return dict(reply,peer_session=origin[0]) if role=='renderer' else reply
    transaction.call=call
    transaction.transition(str(uuid.uuid4()),0,
        RuntimeSelection(source='sim',backend='simulated',execution='active'),
        ResidentControlProfile(source_clock='pc_monotonic'),expected_session=transaction.coordinator.session)
    assert transaction.owner_sessions['renderer']=='PC-process-A'
    origin[0]='PC-process-B';now[0]+=20_000_000
    transaction.maintain()
    assert 'process session changed' in transaction.error
    assert transaction.coordinator.inhibited and owners['bridge'].inhibited


def test_config_profile_matches_established_defaults_and_rejects_nonfinite():
    config=load_config_bundle(resolve_config_paths('configs/base')).mutable_copy()
    profile=ResidentControlProfile.from_config(config,source_clock='jetson_monotonic')
    assert profile.acceleration_limit==3.5 and profile.coast_s==.5 and profile.idle_return_s==1
    assert profile.feedforward_scale==.5 and profile.yaw_kp==5.9
    for patch in ({'yaw_kp':float('nan')},{'rate_limit':0},{'predict':2},{'coast_s':-1}):
        with pytest.raises(ValueError):replace(profile,**patch)


def test_perception_inflight_work_cannot_cross_tracking_epoch():
    from common.perception import PerceptionSnapshotV2
    transaction,owners,now,calls=fixture()
    start(transaction)
    perception=owners['perception']
    token=perception.token
    ticket=perception.admit('camera',frame_id=1,source_time_ns=now[0]-10_000_000,
        source_clock_domain='jetson_monotonic',identity_verified=True)
    assert ticket is not None
    assert perception.admit('sim',frame_id=2,source_time_ns=now[0],
        source_clock_domain='pc_monotonic',identity_verified=True) is None
    message=PerceptionSnapshotV2.model_validate(dict(type='PerceptionSnapshot',version=2,sequence=1,
        frame=dict(tracker_session='native-process',frame_id=1,source_time_ns=ticket.source_time_ns,
            received_time_ns=now[0]-5_000_000,observed_time_ns=now[0]-1_000_000,
            source_clock_domain='jetson_monotonic',receive_clock_domain='jetson_monotonic',
            observation_clock_domain='jetson_monotonic',source_identity_verified=True,width=1280,height=720),
        tracks=[],selection=None))
    completed=perception.complete(ticket,message)
    assert completed.token==token and completed.snapshot.frame.tracker_session==token.source_session
    assert completed.snapshot.frame.source_time_ns==message.frame.source_time_ns
    ticket2=perception.admit('camera',frame_id=2,source_time_ns=now[0]-1,
        source_clock_domain='jetson_monotonic',identity_verified=True)
    now[0]+=20_000_000
    start(transaction,processing='roi')
    assert perception.complete(ticket2,message.model_copy(update={'frame':message.frame.model_copy(
        update={'frame_id':2,'source_time_ns':ticket2.source_time_ns})})) is None


def test_leaving_sim_and_entering_standby_commits_outgoing_owners_too():
    from pc.resident_sim import ResidentSimRenderer
    from pc.sim_camera import SimCamera
    transaction,owners,now,calls=fixture()
    owners['renderer']=ResidentSimRenderer(SimCamera(160,90,renderer_name='cpu'),
        dict(single={},swarm=dict(mode='planner_eval')))
    profile=ResidentControlProfile(source_clock='pc_monotonic')
    result=transaction.transition(str(uuid.uuid4()),0,
        RuntimeSelection(source='sim',backend='simulated',execution='active'),profile,
        expected_session=transaction.coordinator.session)
    assert not result['inhibited'] and owners['renderer'].selection.source=='sim'
    commits=[name for name,phase in calls if phase=='commit']
    assert commits==['bridge','renderer','perception','controller']
    now[0]+=20_000_000
    result=start(transaction)
    assert result['revision']==2 and owners['renderer'].selection.source=='camera'
    now[0]+=20_000_000
    result=transaction.transition(str(uuid.uuid4()),2,RuntimeSelection(),ResidentControlProfile(),
        expected_session=transaction.coordinator.session)
    assert result['inhibited'] and result['selection']['source']=='none'
    assert owners['perception'].selection.source=='none'
    assert owners['bridge'].bridge.backend.kind=='disabled'
    assert owners['bridge'].inhibited and not owners['bridge'].permit_allowed


def test_native_commit_never_holds_the_streaming_admission_lock():
    import threading
    transaction,owners,now,calls=fixture()
    session=owners['perception'];finished=threading.Event();results=[]
    def native_apply(prepared,token):
        def old_output():
            results.append(session.admit('camera',frame_id=1,source_time_ns=now[0]-1,
                source_clock_domain='jetson_monotonic',identity_verified=True))
            finished.set()
        worker=threading.Thread(target=old_output,daemon=True);worker.start()
        assert finished.wait(.5),'native output blocked by session commit lock'
        worker.join(timeout=.5)
    session._apply_source=native_apply
    assert not start(transaction)['inhibited']
    assert results==[None] and session.fault is None


def test_failed_native_application_withholds_old_source_until_explicit_recovery():
    transaction,owners,now,calls=fixture();start(transaction)
    session=owners['perception']
    def fail(prepared,token):raise RuntimeError('native source application failed')
    session._apply_source=fail
    now[0]+=20_000_000
    result=start(transaction,processing='roi')
    assert result['inhibited'] and result['revision']==1
    assert session.fault and not session.applying and owners['bridge'].inhibited
    assert session.admit('camera',frame_id=2,source_time_ns=now[0]-1,
        source_clock_domain='jetson_monotonic',identity_verified=True) is None
    session._apply_source=lambda prepared,token:None
    now[0]+=20_000_000
    assert not start(transaction,processing='roi')['inhibited']
    assert session.fault is None
