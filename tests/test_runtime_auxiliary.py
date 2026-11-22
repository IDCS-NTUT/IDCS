"""Independent console I/O; deterministic recorder/scene owners, no devices."""
import threading
import time

import pytest

from common.recording import RecordingCommand
from common.recording import apply_confirmed_recording
from common.runtime_pc import PcRuntimeTask
from common.sim_score import ScoreResetRequest
from jetson.runtime_auxiliary import RuntimeAuxiliary
from jetson.runtime_pc_channel import RuntimePcChannel
from jetson.runtime_pc_server import RuntimePcServer
from pc.runtime_pc_agent import RuntimePcAgent
from pc.runtime_pc_worker import RuntimePcWorker
from tests.test_resident_recorder import owner as recorder
from tests.test_resident_sim import renderer,commit
from tests.test_runtime_menu import runtime_fixture,wait_for
from tests.test_runtime_pc_transport import endpoint
from tests.test_managed_visual_lock import display_module


def test_recorder_commands_and_score_run_without_hiding_active_runtime(tmp_path):
    runtime,transaction,owners,calls=runtime_fixture()
    transaction.clock=time.monotonic_ns
    transaction.call=lambda role,command:owners[role].handle(command,now_ns=time.monotonic_ns())
    left,right=recorder(tmp_path/'jetson'),recorder(tmp_path/'pc')
    entered,release=threading.Event(),threading.Event()
    def remote(command):
        entered.set();assert release.wait(1)
        return right.command(command)
    aux=RuntimeAuxiliary(runtime,left.command,remote)
    aux.next_check=float('inf')  # no background status query: remote() is held on purpose
    try:
        runtime.start();assert runtime.request('sim','swarm')[0]
        wait_for(lambda:runtime.status()['revision']==1)
        aux.start();assert aux.request('recording',on=True)[0];assert entered.wait(1)
        # Hold ancillary work across several coordinator renewal periods.
        time.sleep(.15)
        assert runtime.status()['error'] is None and runtime.status()['busy'] is None
        assert not owners['bridge'].inhibited
        assert owners['bridge'].permit_until_ns>time.monotonic_ns()
        assert aux.status()['busy']=='recording'
        assert not aux.request('recording',on=False)[0]
        release.set();wait_for(lambda:aux.status()['busy'] is None)
        assert aux.status()['recording'] is True
        assert left.status()['recording'] and right.status()['recording']
        assert aux.request('recording',on=False)[0]
        wait_for(lambda:aux.status()['busy'] is None)
        assert aux.status()['recording'] is False
    finally:release.set();aux.close();runtime.close();left.close();right.close()


def test_recorder_state_is_confirmed_at_start_and_rechecked_without_commands(tmp_path):
    runtime,transaction,owners,calls=runtime_fixture()
    left,right=recorder(tmp_path/'jetson'),recorder(tmp_path/'pc')
    aux=RuntimeAuxiliary(runtime,left.command,right.command)
    aux.CHECK_S=aux.UNCONFIRMED_CHECK_S=.05
    try:
        revisions=left.status()['revision'],right.status()['revision']
        aux.start()
        wait_for(lambda:aux.status()['recording'] is False)  # off, confirmed by both, no command
        assert (left.status()['revision'],right.status()['revision'])==revisions  # status only
        assert aux.status()['message']=='recording confirmed off'
        assert aux.request('recording',on=True)[0]
        wait_for(lambda:aux.status()['recording'] is True)
        revision=right.status()['revision']  # the PC recorder stops by itself (e.g. restarted)
        assert right.command(RecordingCommand(request_id='x',on=False,expected_revision=revision))['ok']
        wait_for(lambda:aux.status()['recording'] is None)
        state=aux.status()
        assert state['hosts']['jetson']['recording'] is True and state['hosts']['pc']['recording'] is False
        assert state['message']=='recorders disagree/unconfirmed: jetson on, pc off'
    finally:aux.close();left.close();right.close()


def test_an_offline_pc_leaves_recording_unconfirmed(tmp_path):
    runtime,transaction,owners,calls=runtime_fixture()
    left=recorder(tmp_path)
    def never(command):raise AssertionError('offline PC must not be called')
    aux=RuntimeAuxiliary(runtime,left.command,never,remote_ready=lambda:False)
    aux.UNCONFIRMED_CHECK_S=.05
    try:
        aux.start();wait_for(lambda:'pc' in aux.status()['hosts'])
        state=aux.status()
        assert state['recording'] is None and state['hosts']['jetson']['recording'] is False
        assert state['hosts']['pc']['error']=='PC offline'
    finally:aux.close();left.close()


def test_partial_recording_is_reported_as_unconfirmed_not_rolled_back(tmp_path):
    runtime,transaction,owners,calls=runtime_fixture()
    left=recorder(tmp_path)
    def unavailable(command):raise TimeoutError('PC receipt absent')
    aux=RuntimeAuxiliary(runtime,left.command,unavailable)
    try:
        aux.start();assert aux.request('recording',on=True)[0]
        wait_for(lambda:aux.status()['busy'] is None)
        state=aux.status()
        assert state['recording'] is None and state['hosts']['jetson']['recording'] is True
        assert state['hosts']['pc']['recording'] is None
        assert 'partial/unconfirmed' in state['message'] and left.status()['recording']
        assert not aux.request('score',source_session='unknown')[0]
    finally:aux.close();left.close()


def test_console_can_stop_and_restart_a_faulted_recorder_without_guessing_state(tmp_path,monkeypatch):
    runtime,transaction,owners,calls=runtime_fixture()
    left,right=recorder(tmp_path/'jetson'),recorder(tmp_path/'pc')
    aux=RuntimeAuxiliary(runtime,left.command,right.command)
    try:
        aux.recording(True)
        def disk_full(*args,**kwargs):raise OSError('fixture disk full')
        monkeypatch.setattr(left.writer,'write',disk_full)
        assert not left.append('perception',None,{},now_ns=1,wall_ns=1)
        message=aux.recording(False)
        state=aux.status()
        assert state['recording'] is False and state['hosts']['jetson']['healthy'] is False
        assert 'disk full' in message and state['hosts']['jetson']['error']
        assert aux.recording(True)=='recording on'
        assert aux.status()['recording'] is True
        assert aux.status()['hosts']['jetson']['healthy'] is True
        assert left.status()['recording'] and right.status()['recording']
    finally:aux.close();left.close();right.close()


def test_renderer_clear_score_is_scene_scoped_and_idempotent():
    scene=renderer();token=commit(scene,1,scene='swarm')
    request=ScoreResetRequest(source_session=token.source_session,client_session='console',request_id=1)
    first=scene.clear_score(request.model_dump_json())
    assert first['ok'] and first['epoch']==1
    assert scene.clear_score(request.model_dump_json())==first
    commit(scene,2,scene='single')
    assert not scene.clear_score(request.model_dump_json())['ok']
    commit(scene,3,scene='swarm')
    assert not scene.clear_score(request.model_dump_json())['ok']


def test_independent_outbound_lanes_allow_clock_during_slow_recording():
    core=RuntimePcChannel();aux=RuntimePcChannel(allowed_roles={'recording','score'})
    core_server=RuntimePcServer(core,endpoint());aux_server=RuntimePcServer(aux,endpoint())
    entered,release=threading.Event(),threading.Event();results=[]
    def slow(role,command,**kwargs):
        entered.set();assert release.wait(1)
        return dict(ok=True,recording=True)
    core_agent=RuntimePcAgent(core_server.endpoint,endpoint())
    aux_agent=RuntimePcAgent(aux_server.endpoint,endpoint(),call=slow,allowed_roles={'recording','score'})
    caller=threading.Thread(target=lambda:results.append(aux.call('recording',
        auxiliary=RecordingCommand(request_id='start',on=True,expected_revision=0),timeout_s=1)))
    try:
        core_server.start();aux_server.start();core_agent.start();aux_agent.start()
        wait_for(lambda:core.online() and aux.online())
        caller.start();assert entered.wait(1)
        for _ in range(3):
            stamp=time.monotonic_ns()
            reply=core.call('clock',jetson_send_ns=stamp,timeout_s=.2)
            assert reply['jetson_send_ns']==stamp and reply['pc_send_ns']>=reply['pc_receive_ns']
        assert not results
        release.set();caller.join(1)
        assert results==[dict(ok=True,recording=True)]
    finally:
        release.set()
        if caller.ident is not None:caller.join(1)
        core_agent.close();aux_agent.close();core_server.close();aux_server.close()


def test_auxiliary_commands_cannot_enter_core_or_mismatched_role_lane():
    with pytest.raises(ValueError,match='separate'):RuntimePcChannel(allowed_roles={'clock','score'})
    with pytest.raises(ValueError,match='not allowed'):
        RuntimePcChannel().call('recording',auxiliary=RecordingCommand(request_id='a'))
    with pytest.raises(ValueError,match='separate'):RuntimePcWorker(lambda *_:None,allowed_roles={'renderer','score'})
    with pytest.raises(ValueError,match='matching'):
        PcRuntimeTask(task_id='a',peer_session='b',role='score',ttl_ms=500,
            auxiliary=RecordingCommand(request_id='a'))


def test_unknown_recording_receipt_cannot_stop_existing_return_tap():
    calls=[]
    from types import SimpleNamespace
    tap=SimpleNamespace(set_recording=calls.append)
    assert apply_confirmed_recording(tap,True)
    assert not apply_confirmed_recording(tap,None)
    assert not apply_confirmed_recording(tap,'off')
    assert not apply_confirmed_recording(tap,0)
    assert calls==[True]
    assert apply_confirmed_recording(tap,False) and calls==[True,False]


def test_console_unknown_recording_offers_explicit_choices_not_a_false_off_toggle(display_module):
    from types import SimpleNamespace
    from rpi.display.status import SystemStatus
    from rpi.display.menu import Settings,Page
    from rpi.display.roi_editor import ROI_SETTINGS
    status=SystemStatus();sent=[]
    status.agent_state=dict(recording=None,auxiliary=dict(hosts={
        'jetson':dict(recording=True),'pc':dict(recording=None)},message='PC receipt absent'))
    menu=display_module.build_menu(status,Settings(ROI_SETTINGS,None),SimpleNamespace(),sent.append)
    operations=menu.root.current_items()[1]
    recording=operations.current_items()[1]
    assert isinstance(recording,Page) and 'unconfirmed' in recording.title
    choices=recording.current_items()
    choices[0].run();choices[1].run()
    assert [command.on for command in sent]==[True,False]
    assert 'jetson: on' in choices[2].lines() and 'pc: unconfirmed' in choices[2].lines()
    status.agent_state['recording']=True
    toggle=operations.current_items()[1]
    assert toggle.value=='on'
    toggle.run();assert sent[-1].on is False


def test_standalone_uses_local_recorder_until_pc_joins(tmp_path):
    from common.pc_host import PC_OFFLINE

    runtime, transaction, owners, calls = runtime_fixture()
    left, right = recorder(tmp_path/'jetson'), recorder(tmp_path/'pc')
    connected = [False]
    aux = RuntimeAuxiliary(runtime,left.command,right.command,
        remote_ready=lambda:connected[0],pc_connected=lambda:connected[0])
    try:
        aux.query()
        status = aux.status()
        assert status['recording'] is False
        assert status['hosts']['pc'] == dict(available=False, recording=None, reason=PC_OFFLINE)
        assert aux.recording(True) == 'recording on'
        assert left.status()['recording'] and not right.status()['recording']
        connected[0] = True
        aux.query()
        assert aux.status()['recording'] is None
        assert aux.status()['hosts']['pc']['recording'] is False
    finally:
        aux.close()
        left.close()
        right.close()
