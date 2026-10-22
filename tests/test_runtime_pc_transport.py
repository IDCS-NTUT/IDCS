import socket
import threading
import time

from common.runtime_ipc import OwnerCommand
from jetson.runtime_pc_channel import RuntimePcChannel
from jetson.runtime_pc_server import RuntimePcServer
from pc.runtime_pc_agent import RuntimePcAgent


def endpoint():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',0))
        return 'tcp://127.0.0.1:'+str(probe.getsockname()[1])


def wait_for(predicate):
    end=time.monotonic()+2
    while not predicate() and time.monotonic()<end:time.sleep(.002)
    assert predicate(),'bounded transport wait expired'


def test_actual_outbound_roundtrip_and_clock_proxy_have_no_inbound_pc_owner():
    from jetson.control.clock_poller import exchange_clock
    import zmq
    peer,clock=endpoint(),endpoint()
    channel=RuntimePcChannel();server=RuntimePcServer(channel,peer,clock_endpoint=clock)
    calls=[]
    def call(role,command,**kwargs):
        calls.append((role,command.phase))
        return dict(ok=True,owner=role,phase=command.phase,request_id=command.request_id,pid=123)
    agent=RuntimePcAgent(peer,endpoint(),call=call)
    context=zmq.Context()
    try:
        server.start();agent.start();wait_for(channel.online)
        result=channel.call('renderer',OwnerCommand(request_id='probe',phase='status'))
        assert result['pid']==123 and calls==[('renderer','status')]
        mapping=None
        # A cold TCP handshake is allowed to miss the existing50ms policy;
        # real ClockPoller also retries instead of inventing an offset.
        deadline=time.monotonic()+1
        while mapping is None and time.monotonic()<deadline:
            mapping=exchange_clock(context,clock)
        assert mapping is not None and mapping.offset_min_ns<=0<=mapping.offset_max_ns
        assert mapping.offset_max_ns-mapping.offset_min_ns<50_000_000
        assert not server.errors
    finally:agent.close();server.close();context.term()
    assert not agent.thread.is_alive() and all(not t.is_alive() for t in server.threads)


def test_poll_loop_keeps_receiving_during_slow_local_renderer_call():
    entered,release=threading.Event(),threading.Event()
    def call(*args,**kwargs):
        entered.set();assert release.wait(1)
        return dict(ok=True)
    channel=RuntimePcChannel();server=RuntimePcServer(channel,endpoint())
    agent=RuntimePcAgent(server.endpoint,endpoint(),call=call)
    replies=[]
    thread=None
    try:
        server.start();agent.start();wait_for(channel.online)
        thread=threading.Thread(target=lambda:replies.append(channel.call('renderer',
            OwnerCommand(request_id='slow',phase='status'),timeout_s=1)))
        thread.start();assert entered.wait(1)
        sequence=channel.last_sequence
        wait_for(lambda:channel.last_sequence>=sequence+3)
        assert not replies
        release.set();thread.join(1)
        assert replies==[dict(ok=True)] and not agent.error
    finally:
        release.set()
        if thread is not None:thread.join(1)
        agent.close();server.close()


def test_private_owner_rpc_has_a_bounded_deadline_and_no_lan_owner_endpoint():
    import pytest
    from common.runtime_rpc import LocalOwnerRpc
    with pytest.raises(ValueError):LocalOwnerRpc(dict(renderer='tcp://192.168.0.1:25562'))
    rpc=LocalOwnerRpc(dict(renderer=endpoint()))
    started=time.monotonic()
    with pytest.raises(TimeoutError):rpc('renderer',OwnerCommand(request_id='absent',phase='status'),timeout_s=.02)
    assert time.monotonic()-started<.5
