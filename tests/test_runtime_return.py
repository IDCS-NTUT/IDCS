"""Return routing only: no GPU/video, panel, motion or physical service."""
from types import SimpleNamespace as NS
from unittest.mock import Mock
import socket
import time

import pytest

from common.return_rtp import NativeReturnRoutes,sender_tail
from common.runtime_return import ReturnReceiver,ReturnRouteOwner,ReturnRouteUpdate
from common.runtime_pc import PcRuntimePoll
from common.runtime_rpc import LocalOwnerRpc
from jetson.runtime_pc_channel import RuntimePcChannel
from jetson.runtime_pc_server import RuntimePcServer
from pc.runtime_pc_agent import RuntimePcAgent,local_return_receiver


def receiver(host='127.0.0.1',port=16002):
    return ReturnReceiver(host=host,rtp_port=port,report_port=port+2)


def command(sequence=1,now=1_000_000_000,owner='coordinator',value=None):
    return ReturnRouteUpdate(owner_session=owner,peer_session='pc',sequence=sequence,
        issued_ns=now,expires_ns=now+100_000_000,receiver=value)


def endpoint():
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));return f'tcp://127.0.0.1:{sock.getsockname()[1]}'


def wait_for(predicate):
    deadline=time.monotonic()+1.5
    while not predicate() and time.monotonic()<deadline:time.sleep(.005)
    assert predicate(),'bounded return-route wait expired'


def test_receivers_are_literal_unicast_and_must_match_actual_tcp_peer():
    for host in ('0.0.0.0','::','224.1.2.3','ff02::1','255.255.255.255','pc.example','127.0.0.1 ! fakesink'):
        with pytest.raises(ValueError):receiver(host)
    channel=RuntimePcChannel(allowed_roles={'renderer'})
    poll=PcRuntimePoll(peer_session='pc',sequence=1,return_receiver=receiver())
    for address in (None,'127.0.0.2'):
        with pytest.raises(ValueError,match='actual TCP peer'):channel.poll(poll,peer_host=address)
    assert channel.peer_session is None
    channel.poll(poll,peer_host='127.0.0.1')
    assert channel.registered_return()==('pc',receiver())
    with pytest.raises(ValueError):ReturnReceiver(host='127.0.0.1',rtp_port=True,report_port=1)
    with pytest.raises(ValueError):ReturnReceiver(host='127.0.0.1',rtp_port=1,report_port=1)


def test_retired_pc_process_cannot_reclaim_registration_after_later_timeout():
    now=[0.];channel=RuntimePcChannel(clock=lambda:now[0],allowed_roles={'renderer'})
    channel.poll(PcRuntimePoll(peer_session='old',sequence=1,return_receiver=receiver()),peer_host='127.0.0.1')
    now[0]=2.
    assert channel.registered_return()==('old',None)
    channel.poll(PcRuntimePoll(peer_session='new',sequence=1,return_receiver=receiver()),peer_host='127.0.0.1')
    now[0]=4.
    with pytest.raises(ValueError,match='retired'):
        channel.poll(PcRuntimePoll(peer_session='old',sequence=2,return_receiver=receiver()),peer_host='127.0.0.1')


def test_duplicate_and_stale_route_updates_cannot_extend_lease_or_revive_old_owner():
    apply=Mock();owner=ReturnRouteOwner(apply);first=command(value=receiver())
    assert owner.update(first,now_ns=first.issued_ns)['receiver']==receiver().model_dump()
    owner.update(first,now_ns=first.issued_ns+50_000_000)
    assert apply.call_count==1
    changed=first.model_copy(update={'expires_ns':first.expires_ns+1})
    with pytest.raises(ValueError,match='revision/body'):owner.update(changed,now_ns=first.issued_ns+1)
    with pytest.raises(ValueError,match='lease remains'):
        owner.update(command(owner='replacement',value=receiver()),now_ns=first.issued_ns+1)
    owner.poll(first.expires_ns)
    assert apply.call_args.args==(None,) and owner.receiver is None
    with pytest.raises(ValueError,match='stale/future'):owner.update(first,now_ns=first.expires_ns)
    second=command(owner='replacement',now=first.expires_ns,value=receiver(port=17002))
    owner.update(second,now_ns=second.issued_ns)
    with pytest.raises(ValueError,match='retired'):
        owner.update(command(sequence=2,now=second.issued_ns,value=receiver()),now_ns=second.issued_ns)


class Sink:
    def __init__(self,port):self.values={('192.168.0.3',port)};self.actions=[]
    def get_property(self,name):
        assert name=='clients'
        return ','.join(f'{host}:{port}' for host,port in sorted(self.values))
    def emit(self,action,host,port):
        self.actions.append((action,host,port))
        if action=='add':self.values.add((host,port))
        elif action=='remove':self.values.remove((host,port))
        else:raise AssertionError('no clear/rebuild action')


def native_routes():
    sinks=dict(return_udp=Sink(5002),return_reports=Sink(5004))
    pipeline=NS(get_by_name=lambda name:sinks[name])
    routes=NativeReturnRoutes(pipeline,static_hosts=('192.168.0.3',),rtp_port=5002,report_port=5004)
    return routes,sinks


def test_native_client_deltas_preserve_pi_and_never_clear_or_rebuild_encoder():
    routes,sinks=native_routes()
    routes.apply(receiver('192.168.0.11',5002));routes.apply(receiver('192.168.0.12',5002))
    routes.apply(None)
    for name,sink in sinks.items():
        assert len(sink.values)==1 and next(iter(sink.values))[0]=='192.168.0.3'
        assert not any(action=='remove' and host=='192.168.0.3' for action,host,port in sink.actions)
    # Registering exactly the static endpoint cannot duplicate/remove its route.
    previous={name:list(sink.actions) for name,sink in sinks.items()}
    routes.apply(receiver('192.168.0.3',5002));routes.apply(None)
    assert previous=={name:sink.actions for name,sink in sinks.items()}
    assert 'clients=""' in sender_tail((),5002,pay_name='pay',allow_empty=True)
    with pytest.raises(ValueError):sender_tail((),5002,pay_name='pay')


def test_optional_route_fault_is_explicit_not_an_encoder_or_control_recovery_action():
    apply=Mock();owner=ReturnRouteOwner(apply);first=command(value=receiver())
    owner.update(first,now_ns=first.issued_ns)
    apply.side_effect=RuntimeError('sink unavailable')
    with pytest.raises(RuntimeError):owner.poll(first.expires_ns)
    assert owner.status()['fault']=='sink unavailable' and not owner.status()['ok']
    apply.side_effect=None;owner.poll(first.expires_ns+1)
    assert owner.receiver is None


def test_actual_outbound_tcp_registration_needs_no_fixed_pc_address_or_owner_call():
    wire=endpoint();channel=RuntimePcChannel(allowed_roles={'renderer'})
    server=RuntimePcServer(channel,wire);call=Mock(side_effect=AssertionError('no owner command'))
    address=local_return_receiver(wire,16002,16004)
    assert address.host=='127.0.0.1'
    agent=RuntimePcAgent(wire,endpoint(),call=call,allowed_roles={'renderer'},return_receiver=address)
    try:
        server.start();agent.start()
        wait_for(lambda:channel.registered_return()[1]==address)
        assert not call.called and channel.online() and not server.errors
    finally:agent.close();server.close()


def test_native_private_rpc_applies_and_expires_data_route_without_source_commit():
    from tests.test_resident_ingest_owner import setup
    routes,sinks=native_routes();owner,native,stats,selector=setup()
    native.close=Mock();owner.return_routes=ReturnRouteOwner(routes.apply)
    wire=endpoint();rpc=LocalOwnerRpc(dict(perception=wire))
    try:
        owner.start(wire)
        now=time.monotonic_ns();request=command(now=now,value=receiver('192.168.0.11',5002))
        reply=rpc('perception',request,timeout_s=.2)
        assert reply['ok'] and reply['receiver']['host']=='192.168.0.11'
        wait_for(lambda:owner.return_routes.receiver is None)
        assert not native.switch.called and owner.session.token is None
        assert all(len(sink.values)==1 for sink in sinks.values())
    finally:owner.close()


def test_registered_runtime_profile_does_not_require_or_send_a_fixed_pc_host():
    from pathlib import Path
    from common.config import load_config_bundle,resolve_config_paths
    from jetson.deepstream.runtime import load_settings,build_pipeline_argv
    root=Path(__file__).resolve().parents[1]
    paths=resolve_config_paths(root/'configs/base',[root/'configs/resident/perception.yaml'])
    raw=load_config_bundle(paths).mutable_copy();raw['net'].pop('return_ip')
    settings=load_settings(raw,base_dir=root)
    assert settings.return_host is None and settings.resident_return_register
    args=build_pipeline_argv(settings,paths)
    assert '--return-udp-host' not in args and '--resident-return-register' in args
    from jetson.deepstream.pipeline import _pipeline_description
    text=_pipeline_description(input_file=None,rtp_input_port=5000,live_argus=True,
        argus_sensor_id=0,argus_sensor_mode=4,argus_width=1280,argus_height=720,argus_fps=60,
        nvinfer_config=settings.nvinfer_config,paced=False,tracker='nvdcf',gpu_osd=True,
        return_h264=True,return_udp_host='old-fixed-pc.invalid',return_udp_port=5002,
        return_h264_file=None,return_mirror_hosts=('192.168.0.3',),resident_sources=True,
        resident_return_register=True)
    assert 'old-fixed-pc.invalid' not in text and '192.168.0.3:5002' in text
    assert text.count('nvv4l2h264enc')==1 and text.count('name=return_udp')==1


def test_embedded_renewal_actor_withdraws_lost_pc_without_source_or_motion_commands():
    from jetson.runtime_return import RuntimeReturnRoutes
    channel=Mock();channel.registered_return.return_value=('pc',receiver())
    apply=Mock();owner=ReturnRouteOwner(apply)
    calls=[]
    def call(role,value,**kwargs):
        assert role=='perception' and isinstance(value,ReturnRouteUpdate)
        calls.append(value)
        return owner.update(value,now_ns=time.monotonic_ns())
    actor=RuntimeReturnRoutes(channel,call,'coordinator')
    try:
        actor.start();wait_for(lambda:owner.receiver==receiver())
        channel.registered_return.return_value=('pc',None)
        wait_for(lambda:len(calls)>1 and owner.receiver is None)
        assert actor.status()['error'] is None and all(value.owner_session=='coordinator' for value in calls)
        assert all(value.expires_ns-value.issued_ns==500_000_000 for value in calls)
    finally:actor.close()
