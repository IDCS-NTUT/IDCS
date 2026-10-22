import queue
import threading
from types import SimpleNamespace as NS
import pytest
import zmq

from common.runtime_frame_tags import CapturedFrameTags
from pc.runtime_header_sender import RuntimeHeaderSender
from tests.test_runtime_frame_tags import header
from tests.test_resident_ingest_owner import token


def fixture(*,send_error=None):
    pending=queue.Queue();sent=[];identities=[];done=threading.Event()
    def wait(timeout):
        try:return pending.get(timeout=timeout)
        except queue.Empty:return None
    def note():identities.append(threading.get_ident())
    def send(value,**kwargs):
        note()
        try:
            if send_error is not None:raise send_error
            sent.append(value)
        finally:done.set()
    def context():
        note()
        socket=NS(setsockopt=lambda *args:note(),connect=lambda address:note(),
            send_json=send,close=lambda linger:note())
        return NS(socket=lambda kind:socket,term=note)
    tags=CapturedFrameTags()
    sender=RuntimeHeaderSender(NS(wait_identity_header=wait),tags,'tcp://127.0.0.1:16991',context_factory=context)
    return sender,tags,pending,sent,identities,done


def test_encoded_headers_dispatch_without_render_loop_and_keep_captured_epoch():
    sender,tags,pending,sent,identities,done=fixture()
    old,new=token(),token(2,'new')
    tags.remember(1,100,old);tags.remember(2,200,new)
    try:
        sender.start();pending.put(header())
        assert done.wait(2),'worker must not need render/RPC loop polling'
        assert sent[0]['runtime_token']==old.model_dump()
    finally:sender.close()
    assert sender.status()==dict(sent=1,dropped=0,discarded=0,error=None)
    assert not sender.thread.is_alive()
    assert set(identities)=={sender.thread.ident} and sender.thread.ident!=threading.get_ident()


@pytest.mark.parametrize('failure',[zmq.Again(),RuntimeError('transport failed')])
def test_sender_transport_faults_are_counted_or_exposed_without_retagging(failure):
    sender,tags,pending,sent,identities,done=fixture(send_error=failure)
    tags.remember(1,100,token())
    try:
        sender.start();pending.put(header());assert done.wait(2)
    finally:sender.close()
    status=sender.status()
    assert not sent and status['sent']==0
    if isinstance(failure,zmq.Again):assert status['dropped']==1 and status['error'] is None
    else:assert status['error']=='transport failed'


def test_unbound_or_mismatched_encoder_identity_is_discarded_not_repaired():
    sender,tags,pending,sent,identities,done=fixture()
    tags.remember(1,100,None)
    try:
        sender.start();pending.put(header());pending.put(header(2,200))
        # A following valid header is a deterministic queue-drain barrier.
        tags.remember(3,300,token());pending.put(header(3,300));assert done.wait(2)
    finally:sender.close()
    assert sender.status()['discarded']==2 and sender.status()['sent']==1
