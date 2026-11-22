"""Resident entry-point and read-only transport checks, without devices."""
import json
import sys
from types import SimpleNamespace as NS

import pytest

from common.runtime_ipc import network_host,tcp_endpoint,loopback_endpoint
from jetson.resident_operator import ResidentOperatorAgent
from tests.test_operator_agent import config
from tests.test_runtime_menu import runtime_fixture,wait_for


@pytest.mark.parametrize('value',['tcp://host:0','tcp://host:5/path','tcp://user@host:5',
    'tcp://host:5?x','tcp://0.0.0.0:5','tcp://host:5#x','udp://host:5'])
def test_telemetry_endpoint_requires_unambiguous_explicit_destination(value):
    with pytest.raises(ValueError):tcp_endpoint(value)


def test_lan_telemetry_does_not_relax_private_owner_endpoints():
    assert tcp_endpoint('tcp://192.168.0.5:25568')=='tcp://192.168.0.5:25568'
    assert tcp_endpoint('tcp://0.0.0.0:25568',bind=True)=='tcp://0.0.0.0:25568'
    assert network_host('idcs-jetson')=='idcs-jetson'
    for value in ('host ! fakesink','host port=1','host/evil','host;command'):
        with pytest.raises(ValueError):network_host(value)
    with pytest.raises(ValueError,match='loopback'):loopback_endpoint('tcp://192.168.0.5:25560')


def test_resident_pc_viewer_does_not_regress_to_fixed_pc_receive_identity():
    from pathlib import Path
    from common.live_config import unit_stacks,runtime_bundle
    root=Path(__file__).resolve().parents[1]
    stack=unit_stacks(root,'pc',topology='resident')['pc/idcs-ui.service']
    assert root/'configs/pc/operator_local.yaml' in stack['paths']
    assert runtime_bundle(stack['paths'],overlay={}).data['net']['pc_bind_ip'] is None


def test_jetson_recorder_has_managed_user_writable_directory_matching_config():
    from pathlib import Path
    from common.live_config import unit_stacks,runtime_bundle
    root=Path(__file__).resolve().parents[1]
    text=(root/'deploy/resident-systemd/jetson/idcs-recorder.service').read_text()
    directory=next(line.split('=',1)[1] for line in text.splitlines() if line.startswith('LogsDirectory='))
    stack=unit_stacks(root,'jetson',topology='resident')['jetson/idcs-recorder.service']
    config=runtime_bundle(stack['paths'],overlay={})
    assert config.data['recorder']['root']=='/var/log/'+directory
    assert 'User=idcs' in text


def test_entry_checks_do_not_start_runtime_or_legacy_service_actions(monkeypatch,capsys):
    from jetson import resident_operator
    from jetson.runtime_pc_server import RuntimePcServer
    from pc import mode_agent,sim_runtime
    from jetson.motion import runtime as bridge
    def forbidden(*args,**kwargs):raise AssertionError('check cannot start owners or probe legacy units')
    monkeypatch.setattr(RuntimePcServer,'start',forbidden)
    monkeypatch.setattr(mode_agent,'active_units',forbidden)
    monkeypatch.setitem(sys.modules,'pc.video_writer',None)
    assert resident_operator.main(['--check'])==0
    assert json.loads(capsys.readouterr().out)['initial_source']=='standby'
    assert mode_agent.main(['--resident','--check'])==0
    assert json.loads(capsys.readouterr().out)['actions']==[]
    assert sim_runtime.main(['--check','--pose','tcp://192.168.0.5:25568',
        '--headers','tcp://192.168.0.5:5555','--host','192.168.0.5','--port','5000'])==0
    assert json.loads(capsys.readouterr().out)['private_control']
    assert bridge.main(['--check','--pose-export','tcp://192.168.0.5:25568'])==0
    assert json.loads(capsys.readouterr().out)['device_access'] is False


def test_resident_activity_accepts_only_applied_current_token_bridge_samples(config):
    runtime,transaction,owners,calls=runtime_fixture()
    peer=NS(online=lambda:True,connected=lambda:True,pending=None)
    agent=ResidentOperatorAgent(config,runtime,peer,clock=lambda:10.)
    try:
        runtime.start();assert runtime.request('sim')[0]
        wait_for(lambda:runtime.status()['revision']==1)
        pose=owners['bridge'].bridge.sample(now_ns=10_000_000_000)
        assert pose.state.hardware_available is False
        assert agent.on_motion_pose(pose.model_dump_json())
        assert not agent.pc.activity.forward(10.).activity.applied
        assert not agent.on_motion_pose(pose.model_dump_json())  # replay cannot refresh lamps
        assert runtime.request('camera')[0]
        wait_for(lambda:runtime.status()['revision']==2)
        assert not agent.on_motion_pose(pose.model_dump_json())
        assert not agent.pc.activity.fresh(10.)
        with agent.config_restart_guard() as refusal:assert 'migration' in refusal
    finally:runtime.close()


def test_resident_console_rejects_old_tracking_envelope_even_if_source_session_is_unchanged(config):
    from common.runtime_state import RuntimePerception
    from tests.test_resident_motion import snapshot
    runtime,transaction,owners,calls=runtime_fixture()
    peer=NS(online=lambda:True,connected=lambda:True,pending=None)
    agent=ResidentOperatorAgent(config,runtime,peer,clock=lambda:10.)
    try:
        runtime.start();assert runtime.request('camera')[0]
        wait_for(lambda:runtime.status()['revision']==1)
        token=transaction.coordinator.token
        message=RuntimePerception(token=token,snapshot=snapshot(token,10_000_000_000,1))
        assert agent.on_runtime_snapshot(message.model_dump(mode='json'))
        assert not agent.on_runtime_snapshot(message.snapshot.model_dump(mode='json'))
        # Apply an actual tracking transition while retaining source identity.
        assert runtime.request('camera',processing='roi')[0]
        wait_for(lambda:runtime.status()['revision']==2)
        assert runtime.status()['token']['source_session']==token.source_session
        assert not agent.on_runtime_snapshot(message.model_dump(mode='json'))
    finally:runtime.close()


def test_resident_status_reports_cached_process_identity_without_mutable_alias(config,monkeypatch):
    import common.config_presence as presence
    identity=dict(pid=123,start_ticks=1,boot_id='fixture',module='jetson.resident_operator',source_root='/fixture')
    monkeypatch.setattr(presence,'receipt_owner',lambda module,root:dict(identity))
    runtime,transaction,owners,calls=runtime_fixture()
    peer=NS(online=lambda:True,connected=lambda:True,pending=None)
    agent=ResidentOperatorAgent(config,runtime,peer,clock=lambda:10.)
    try:
        state=agent.state();assert state['runtime_process_owner']==identity
        state['runtime_process_owner']['pid']=0
        assert agent.state()['runtime_process_owner']['pid']==123
    finally:runtime.close()
