from dataclasses import replace
import threading
import time
from types import SimpleNamespace as NS

from common.operator_commands import OperatorCommand
from jetson.control.resident import ResidentControlProfile
from jetson.runtime_menu import RuntimeMenuActions
from jetson.resident_operator import ResidentOperatorAgent
from pc.resident_sim import ResidentSimRenderer
from pc.sim_camera import SimCamera
from tests.test_runtime_transaction import fixture
from tests.test_operator_agent import config,_snapshot


def wait_for(predicate):
    end=time.monotonic()+2
    while not predicate() and time.monotonic()<end:time.sleep(.002)
    assert predicate(),'bounded console wait expired'


def runtime_fixture():
    transaction,owners,now,calls=fixture()
    owners['renderer']=ResidentSimRenderer(SimCamera(160,90,renderer_name='cpu'),dict(single={},fast={},swarm={}))
    runtime=RuntimeMenuActions(transaction,camera_profile=replace(ResidentControlProfile(),yaw_kp=9.))
    return runtime,transaction,owners,calls


def test_sim_profile_from_config_reaches_the_controller():
    transaction,owners,now,calls=fixture()
    owners['renderer']=ResidentSimRenderer(SimCamera(160,90,renderer_name='cpu'),dict(single={},fast={},swarm={}))
    sim=ResidentControlProfile(source_clock='pc_monotonic',yaw_kp=5.9,pitch_kp=5.9,feedforward_scale=.5,predict=.5)
    runtime=RuntimeMenuActions(transaction,sim_profile=sim)
    try:
        runtime.start()
        assert runtime.request('sim','single')[0]
        wait_for(lambda:runtime.status()['revision']==1 and runtime.status()['busy'] is None)
        assert owners['controller'].session.profile==sim
    finally:
        runtime.close()


def test_console_actor_reuses_owners_and_separates_sim_profile_from_camera_gains():
    runtime,transaction,owners,calls=runtime_fixture()
    try:
        runtime.start()
        assert runtime.request('sim','single')[0]
        wait_for(lambda:runtime.status()['revision']==1 and runtime.status()['busy'] is None)
        first=owners['controller'].session
        assert first.profile.yaw_kp==2.5 and first.profile.source_clock=='pc_monotonic'
        assert owners['bridge'].bridge.backend.kind=='simulated'
        assert runtime.request('sim','swarm',processing='roi')[0]
        wait_for(lambda:runtime.status()['revision']==2)
        assert runtime.status()['selection']['scene']=='swarm'
        assert runtime.request('camera')[0]
        wait_for(lambda:runtime.status()['revision']==3)
        assert owners['controller'].session.profile.yaw_kp==9.
        assert owners['bridge'].bridge.backend.kind=='disabled'
        assert runtime.request('camera')[0]
        assert runtime.status()['revision']==3 and runtime.status()['busy'] is None
        assert runtime.request('standby')[0]
        wait_for(lambda:runtime.status()['revision']==4)
        assert runtime.status()['inhibited'] and runtime.status()['selection']['source']=='none'
        assert not runtime.request('hil')[0]
    finally:runtime.close()
    assert not runtime.thread.is_alive() and owners['controller'].inhibited and owners['bridge'].inhibited


def test_pending_console_request_is_visible_and_rejects_concurrent_mutation():
    runtime,transaction,owners,calls=runtime_fixture()
    entered,release=threading.Event(),threading.Event()
    original=transaction.call
    def slow(role,command):
        if command.phase=='prepare':entered.set();assert release.wait(1)
        return original(role,command)
    transaction.call=slow
    try:
        runtime.start();assert runtime.request('camera')[0];assert entered.wait(1)
        assert runtime.status()['busy'] and runtime.status()['requested']['source']=='camera'
        assert runtime.status()['selection']['source']=='none'
        assert not runtime.request('sim')[0]
        release.set();wait_for(lambda:runtime.status()['revision']==1)
        # The request is no longer pending, but it stays known (a refused one can be retried).
        assert runtime.status()['requested'] is None and runtime.status()['last_requested']['source']=='camera'
    finally:release.set();runtime.close()


def test_existing_console_adapter_sends_runtime_requests_not_service_actions(config):
    runtime,transaction,owners,calls=runtime_fixture()
    peer=NS(online=lambda:True,connected=lambda:True,pending=None)
    agent=ResidentOperatorAgent(config,runtime,peer)
    try:
        runtime.start()
        assert agent.handle(OperatorCommand('set_mode',mode='sim',scene='swarm'))[0]
        wait_for(lambda:runtime.status()['revision']==1)
        agent.refresh_units()
        assert agent.current_mode()=='sim_swarm' and agent.perception_source()=='sim'
        assert agent.state()['runtime']['selection']['backend']=='simulated'
        assert agent.active_units==frozenset() and not agent.motors_live()
        assert not agent.handle(OperatorCommand('set_mode',mode='hil'))[0]
        assert not agent.handle(OperatorCommand('recording',on=True))[0]
        # Only current logical sessions can contribute to the console catalog.
        snapshot=_snapshot([]).model_dump(mode='json')
        snapshot['frame']['tracker_session']='retired'
        agent.on_snapshot(snapshot)
        assert agent.active_catalog() is None
    finally:runtime.close()


def test_applied_scene_label_is_not_inferred_from_the_legacy_service_mode(config):
    runtime,transaction,owners,calls=runtime_fixture()
    agent=ResidentOperatorAgent(config,runtime,NS(online=lambda:True,connected=lambda:True,pending=None))
    try:
        runtime.start()
        for revision,scene in enumerate(('single','fast','swarm'),start=1):
            assert agent.handle(OperatorCommand('set_mode',mode='sim',scene=scene))[0]
            wait_for(lambda:runtime.status()['revision']==revision and runtime.status()['busy'] is None)
            state=agent.state()
            assert state['mode']=='sim' and state['sim_scene']==scene
            assert state['runtime']['selection']['scene']==scene
        for revision,mode in enumerate(('camera','standby'),start=4):
            assert agent.handle(OperatorCommand('set_mode',mode=mode))[0]
            wait_for(lambda:runtime.status()['revision']==revision and runtime.status()['busy'] is None)
            assert agent.state()['sim_scene'] is None
    finally:runtime.close()


def test_standalone_later_pc_join_and_active_sim_peer_loss(config, caplog):
    from common.pc_host import PC_OFFLINE
    from common.runtime_pc import PcRuntimePoll
    from jetson.resident_operator import sim_unavailable
    from jetson.runtime_pc_channel import RuntimePcChannel
    import uuid

    runtime, transaction, owners, calls = runtime_fixture()
    peer_time = [0.]
    peer = RuntimePcChannel(clock=lambda: peer_time[0], allowed_roles={'renderer'})
    runtime.sim_unavailable = lambda: sim_unavailable(peer)
    original = transaction.call

    def call(role, command):
        if role == 'renderer' and not peer.online():
            raise RuntimeError('resident PC is offline/unready')
        return original(role, command)

    transaction.call = call
    agent = ResidentOperatorAgent(config, runtime, peer)
    with caplog.at_level('INFO', logger='jetson.resident_operator'):
        try:
            runtime.start()
            assert runtime.request('standby')[0]
            wait_for(lambda:runtime.status()['revision']==1)
            for _ in range(3):
                state = agent.state()
                assert state['sim_unavailable'] == PC_OFFLINE
                assert state['runtime']['error'] is None
                assert agent.handle(OperatorCommand('set_mode', mode='sim')) == (False, PC_OFFLINE)
            assert [record.message for record in caplog.records].count(PC_OFFLINE) == 1
            assert runtime.request('camera')[0]
            wait_for(lambda:runtime.status()['revision']==2)
            assert agent.state()['runtime']['error'] is None
            assert all(role != 'renderer' for role, _ in calls)

            peer.poll(PcRuntimePoll(peer_session=uuid.uuid4().hex, sequence=0,
                                    renderer_capable=True, config_ready=True))
            assert agent.state()['sim_unavailable'] is None
            assert runtime.request('sim')[0]
            wait_for(lambda:runtime.status()['revision']==3)
            assert not runtime.status()['inhibited']
            peer_time[0] = 2.
            wait_for(lambda:bool(runtime.status()['error']))
            assert runtime.status()['inhibited'] and owners['bridge'].inhibited
        finally:
            runtime.close()
