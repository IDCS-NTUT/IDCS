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
    from common.runtime_ipc import permit_lease_ns
    now[0]+=permit_lease_ns(transaction.coordinator.token.backend)
    owners['bridge'].poll(now[0])
    assert owners['bridge'].inhibited
    transaction.maintain()
    assert transaction.coordinator.inhibited and transaction.error
    assert not owners['bridge'].permit_allowed
    result=start(transaction,processing='roi')
    assert not result['inhibited'] and not owners['bridge'].inhibited
    assert result['revision']==2


def test_health_status_queries_run_concurrently_before_unchanged_short_permit():
    import threading
    transaction,owners,now,calls=fixture();start(transaction)
    original=transaction.call;barrier=threading.Barrier(3);entered=[]
    def overlapping(name,command):
        if command.phase=='status':
            entered.append(name);barrier.wait(timeout=1)
        return original(name,command)
    transaction.call=overlapping
    try:
        now[0]+=20_000_000;transaction.maintain()
        assert transaction.error is None and sorted(entered)==sorted(owners)
        from common.runtime_ipc import permit_lease_ns
        lease=permit_lease_ns(transaction.coordinator.token.backend)
        assert owners['bridge'].permit_until_ns==now[0]+lease
        assert transaction.status()['rpc_timing']['bridge/permit']['count']==2
        now[0]+=lease;owners['bridge'].poll(now[0])
        assert owners['bridge'].inhibited and not owners['bridge'].permit_allowed
    finally:transaction.close()


def test_parallel_status_failure_is_drained_and_inhibits_without_renewal():
    import threading
    transaction,owners,now,calls=fixture();start(transaction)
    original=transaction.call;barrier=threading.Barrier(3);finished=[];calls.clear()
    def failing(name,command):
        if command.phase=='status':
            barrier.wait(timeout=1);finished.append(name)
            if name=='perception':raise TimeoutError('native status unavailable')
        if command.phase=='stop':assert sorted(finished)==sorted(owners)
        return original(name,command)
    transaction.call=failing
    try:
        now[0]+=20_000_000;transaction.maintain()
        assert transaction.coordinator.inhibited and owners['bridge'].inhibited
        assert ('bridge','permit') not in calls
        assert transaction.status()['rpc_timing']['perception/status']['failures']==1
    finally:transaction.close()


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


@pytest.mark.parametrize('failed_owner',['renderer','perception'])
@pytest.mark.parametrize('destination',['camera','none'])
def test_failed_incoming_sim_renderer_is_reconciled_when_returning_to_previous_source(failed_owner,destination):
    from tests.test_resident_sim import renderer
    transaction,owners,now,calls=fixture();owners['renderer']=renderer()
    camera=RuntimeSelection(source='camera')
    transaction.transition(str(uuid.uuid4()),0,camera,ResidentControlProfile(),
        expected_session=transaction.coordinator.session)
    original=transaction.call
    def fail(name,command):
        reply=original(name,command)
        if name==failed_owner and command.phase=='commit':raise TimeoutError('commit receipt lost')
        return reply
    transaction.call=fail;now[0]+=20_000_000
    failed=transaction.transition(str(uuid.uuid4()),1,
        RuntimeSelection(source='sim',backend='simulated',execution='active'),
        ResidentControlProfile(source_clock='pc_monotonic'),expected_session=transaction.coordinator.session)
    assert failed['error'] and failed['selection']['source']=='camera'
    assert failed['unreconciled_renderer'] is not None
    assert owners['renderer'].selection.source=='sim' and owners['renderer'].render_inhibited
    transaction.call=original;now[0]+=20_000_000;calls.clear()
    recovered=transaction.transition(str(uuid.uuid4()),1,RuntimeSelection(source=destination),
        ResidentControlProfile(),expected_session=transaction.coordinator.session)
    assert recovered['error'] is None and recovered['unreconciled_renderer'] is None
    assert ('renderer','commit') in calls and ('bridge','permit') not in calls
    assert owners['renderer'].selection.source==destination
    assert owners['renderer'].token.model_dump()==recovered['token']
    assert owners['renderer'].frame(now_ns=now[0]) is None
    transaction.close()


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


@pytest.mark.parametrize('role',['controller','bridge','perception'])
def test_explicit_software_retry_rebinds_restarted_owner_after_confirmed_stop(role):
    transaction,owners,now,calls=fixture();start(transaction)
    previous=transaction.coordinator.token;original=transaction.call
    def restarted(name,command):
        reply=original(name,command)
        return dict(reply,pid=reply['pid']+123) if name==role else reply
    transaction.call=restarted;now[0]+=20_000_000;transaction.maintain()
    assert transaction.coordinator.inhibited and transaction.error
    assert owners['bridge'].inhibited
    calls.clear()
    result=start(transaction,processing='roi')
    assert result['revision']==2 and not result['inhibited'] and result['error'] is None
    assert result['token']['backend_epoch']>previous.backend_epoch
    assert result['recovery']['software_only'] and result['owners'][role]>0
    first_prepare=next(i for i,item in enumerate(calls) if item[1]=='prepare')
    assert ('controller','stop') in calls[:first_prepare] and ('bridge','stop') in calls[:first_prepare]
    assert not owners['bridge'].inhibited


def test_recovery_rejects_unproven_real_capable_owner_before_any_write():
    transaction,owners,now,calls=fixture();start(transaction)
    transaction.error='lost owner';transaction.coordinator.inhibited=True
    original=transaction.call
    def unknown(name,command):
        reply=original(name,command)
        return dict(reply,real_capable=True) if name=='bridge' else reply
    transaction.call=unknown;calls.clear()
    result=start(transaction,processing='roi')
    assert 'not a proven software-only' in result['error'] and result['inhibited']
    assert all(phase=='status' for _,phase in calls)


def test_departed_pc_loss_does_not_inhibit_healthy_camera_owners():
    from tests.test_resident_sim import renderer
    transaction,owners,now,calls=fixture();owners['renderer']=renderer()
    transaction.transition(str(uuid.uuid4()),0,RuntimeSelection(source='sim',backend='simulated',execution='active'),
        ResidentControlProfile(source_clock='pc_monotonic'),expected_session=transaction.coordinator.session)
    now[0]+=20_000_000;start(transaction)
    original=transaction.call
    def offline(name,command):
        if name=='renderer':raise TimeoutError('optional PC offline')
        return original(name,command)
    transaction.call=offline;now[0]+=20_000_000;transaction.maintain()
    assert transaction.error is None and not transaction.coordinator.inhibited
    assert not owners['bridge'].inhibited


def test_restarted_inactive_pc_may_join_new_sim_prepare_without_stale_identity_lockout():
    from tests.test_resident_sim import renderer
    transaction,owners,now,calls=fixture();owners['renderer']=renderer()
    peer=['first'];original=transaction.call
    def scoped(name,command):
        reply=original(name,command)
        return dict(reply,peer_session=peer[0]) if name=='renderer' else reply
    transaction.call=scoped
    sim=RuntimeSelection(source='sim',backend='simulated',execution='active')
    profile=ResidentControlProfile(source_clock='pc_monotonic')
    transaction.transition(str(uuid.uuid4()),0,sim,profile,expected_session=transaction.coordinator.session)
    now[0]+=20_000_000;start(transaction)
    peer[0]='replacement';owners['renderer']=renderer();now[0]+=20_000_000
    result=transaction.transition(str(uuid.uuid4()),2,sim,profile,expected_session=transaction.coordinator.session)
    assert result['revision']==3 and result['error'] is None and not result['inhibited']
    assert transaction.owner_sessions['renderer']=='replacement'


@pytest.mark.parametrize('destination',['camera','none'])
def test_offline_outgoing_pc_can_be_quarantined_only_after_confirmed_fake_stop(destination):
    from tests.test_resident_sim import renderer
    transaction,owners,now,calls=fixture();owners['renderer']=renderer()
    sim=RuntimeSelection(source='sim',backend='simulated',execution='active')
    profile=ResidentControlProfile(source_clock='pc_monotonic')
    transaction.transition(str(uuid.uuid4()),0,sim,profile,expected_session=transaction.coordinator.session)
    original=transaction.call
    def offline(name,command):
        if name=='renderer':raise TimeoutError('PC unavailable')
        return original(name,command)
    transaction.call=offline;now[0]+=20_000_000;calls.clear()
    result=transaction.transition(str(uuid.uuid4()),1,RuntimeSelection(source=destination),
        ResidentControlProfile(),expected_session=transaction.coordinator.session)
    assert result['error'] is None and result['revision']==2 and result['inhibited']
    assert result['selection']['source']==destination and owners['bridge'].bridge.backend.kind=='disabled'
    assert 'renderer' not in result['owners']
    departure=result['unconfirmed_departures']['renderer']
    operation=transaction.coordinator.history[departure['request_id']]
    assert operation.retired=={'renderer':'PC unavailable'}
    assert 'renderer' not in operation.prepared and 'renderer' not in operation.applied
    assert ('bridge','permit') not in calls
    assert owners['bridge'].inhibited and owners['controller'].session.token==transaction.coordinator.token


def test_quarantined_pc_late_prepare_is_aborted_by_exact_id_before_new_sim():
    from tests.test_resident_sim import renderer
    transaction,owners,now,calls=fixture();owners['renderer']=renderer()
    sim=RuntimeSelection(source='sim',backend='simulated',execution='active')
    profile=ResidentControlProfile(source_clock='pc_monotonic')
    transaction.transition(str(uuid.uuid4()),0,sim,profile,expected_session=transaction.coordinator.session)
    original=transaction.call;late=[]
    def delayed(name,command):
        if name=='renderer' and command.phase=='prepare':
            late.append(command);raise TimeoutError('receipt missing')
        return original(name,command)
    transaction.call=delayed;now[0]+=20_000_000
    result=transaction.transition(str(uuid.uuid4()),1,RuntimeSelection(source='camera'),
        ResidentControlProfile(),expected_session=transaction.coordinator.session)
    assert result['error'] is None and len(late)==1
    owners['renderer'].handle(late[0],now_ns=now[0])  # The timed-out prepare finally runs.
    assert owners['renderer'].prepared is not None
    transaction.call=original;now[0]+=20_000_000
    result=transaction.transition(str(uuid.uuid4()),2,sim,profile,expected_session=transaction.coordinator.session)
    assert result['error'] is None and result['revision']==3 and not result['inhibited']
    assert owners['renderer'].selection.source=='sim' and not result['unconfirmed_departures']


def test_active_incoming_sim_cannot_omit_its_missing_renderer():
    transaction,owners,now,calls=fixture()
    original=transaction.call
    def no_pc(name,command):
        if name=='renderer':raise TimeoutError('absent')
        return original(name,command)
    transaction.call=no_pc
    result=transaction.transition(str(uuid.uuid4()),0,
        RuntimeSelection(source='sim',backend='simulated',execution='active'),
        ResidentControlProfile(source_clock='pc_monotonic'),expected_session=transaction.coordinator.session)
    assert result['error'] and result['revision']==0 and result['inhibited']
    assert not result['unconfirmed_departures'] and ('bridge','permit') not in calls


def test_renderer_retirement_cannot_infer_cleanup_authority_to_unknown_replacement():
    from tests.test_resident_sim import renderer
    transaction,owners,now,calls=fixture();owners['renderer']=renderer()
    transaction.transition(str(uuid.uuid4()),0,
        RuntimeSelection(source='sim',backend='simulated',execution='active'),
        ResidentControlProfile(source_clock='pc_monotonic'),expected_session=transaction.coordinator.session)
    original=transaction.call
    def unknown(name,command):
        if name=='renderer':raise TimeoutError('PC unavailable')
        reply=original(name,command)
        if name=='bridge' and command.phase=='status':return dict(reply,real_capable=True)
        return reply
    transaction.call=unknown;calls.clear();now[0]+=20_000_000
    result=transaction.transition(str(uuid.uuid4()),1,RuntimeSelection(source='camera'),
        ResidentControlProfile(),expected_session=transaction.coordinator.session)
    assert result['inhibited'] and result['revision']==1 and result['error']
    assert not result['unconfirmed_departures']
    assert not any(phase in ('stop','abort','commit','permit') for _,phase in calls)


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
    assert profile.acceleration_limit==2.0 and profile.coast_s==.5 and profile.idle_return_s==1
    assert profile.feedforward_scale==0.5 and profile.yaw_kp==1.2  # bench 2026-11-24 camera lock; FF 0.5 since 2026-11-25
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


def test_permit_lease_is_300ms_for_simulated_and_real_backends():
    """User decision 2026-11-23: real hardware uses the SIM permit length; only a frozen coordinator is bounded by it."""
    from common.runtime_ipc import permit_lease_ns
    assert permit_lease_ns('simulated')==permit_lease_ns('real')==300_000_000
    assert permit_lease_ns('disabled')==100_000_000
