import threading
import time
from unittest.mock import Mock

import pytest

from common.runtime_ipc import OwnerCommand
from common.runtime_pc import PcRuntimeTask,PcRuntimePoll
from jetson.runtime_pc_channel import RuntimePcChannel
from pc.runtime_pc_worker import RuntimePcWorker


def wait_for(predicate):
    deadline=time.monotonic()+1
    while not predicate() and time.monotonic()<deadline:time.sleep(.001)
    assert predicate(),'bounded test wait expired'


def command():return OwnerCommand(request_id='test',phase='status')


def test_protocol_cannot_dispatch_services_motor_permission_or_foreign_receipts():
    with pytest.raises(ValueError):PcRuntimeTask(task_id='a',peer_session='p',role='serial',ttl_ms=100,command=command())
    with pytest.raises(ValueError):PcRuntimeTask(task_id='a',peer_session='p',role='renderer',ttl_ms=100,
        command=OwnerCommand(request_id='x',phase='stop'),jetson_send_ns=1)
    with pytest.raises(ValueError):PcRuntimePoll(peer_session='a',sequence=1,
        receipt=dict(task_id='x',peer_session='b',reply={}))


def test_roundtrip_keeps_one_worker_and_duplicate_task_does_not_repeat_owner_call():
    call=Mock(return_value=dict(ok=True,owner='renderer',phase='status',request_id='test',pid=123))
    worker=RuntimePcWorker(call,session='pc-A')
    channel=RuntimePcChannel();result=[]
    try:
        assert channel.poll(worker.poll()) is None
        thread=threading.Thread(target=lambda:result.append(channel.call('renderer',command())))
        thread.start();wait_for(lambda:channel.pending is not None)
        task=channel.poll(worker.poll());worker.accept(task)
        wait_for(lambda:worker.future.done())
        worker.accept(task)
        assert channel.poll(worker.poll()) is None
        thread.join(1)
        assert result==[call.return_value] and not thread.is_alive()
        assert call.call_count==1
        worker.accept(task)
        assert call.call_count==1 and worker.receipt.reply['pid']==123
    finally:worker.close()


def test_timeout_cancels_before_dispatch_and_blocks_overtaking_until_receipt():
    call=Mock()
    worker=RuntimePcWorker(call,session='pc-A')
    channel=RuntimePcChannel();channel.poll(worker.poll())
    try:
        with pytest.raises(TimeoutError):channel.call('renderer',command(),timeout_s=.01)
        with pytest.raises(RuntimeError,match='acknowledgement still pending'):
            channel.call('renderer',command())
        cancellation=channel.poll(worker.poll())
        assert cancellation.cancel
        worker.accept(cancellation)
        channel.poll(worker.poll())
        assert channel.pending is None and call.call_count==0
    finally:worker.close()


def test_inflight_cancellation_acknowledges_uncertainty_not_fake_rollback():
    entered,finish=threading.Event(),threading.Event()
    def slow(*_,**kw):
        entered.set();assert finish.wait(1)
        return dict(ok=True,token='already applied')
    worker=RuntimePcWorker(slow,session='pc-A')
    task=PcRuntimeTask(task_id='1',peer_session='pc-A',role='renderer',command=command(),ttl_ms=100)
    try:
        worker.accept(task);assert entered.wait(1)
        worker.accept(task.model_copy(update={'cancel':True}))
        finish.set();wait_for(lambda:worker.future.done())
        receipt=worker.poll().receipt
        assert receipt.reply['ok'] is False and 'reconcile' in receipt.reply['error']
    finally:finish.set();worker.close()


def test_peer_restart_fails_waiter_and_never_replays_into_new_process():
    now=[10.]
    channel=RuntimePcChannel(clock=lambda:now[0])
    channel.poll(PcRuntimePoll(peer_session='pc-A',sequence=1))
    result=[]
    thread=threading.Thread(target=lambda:result.append(channel.call('renderer',command())))
    thread.start();wait_for(lambda:channel.pending is not None)
    with pytest.raises(ValueError,match='still connected'):
        channel.poll(PcRuntimePoll(peer_session='pc-B',sequence=1))
    now[0]+=1.1
    assert channel.poll(PcRuntimePoll(peer_session='pc-B',sequence=1)) is None
    thread.join(1)
    assert result[0]['ok'] is False and 'session changed' in result[0]['error']
    assert channel.pending is None and not thread.is_alive()


def test_clock_timestamps_are_actual_pc_service_times_not_assumed_offsets():
    now=iter((1000,1010))
    worker=RuntimePcWorker(Mock(side_effect=AssertionError('owner call forbidden')),
        session='pc-A',clock=lambda:next(now))
    try:
        worker.accept(PcRuntimeTask(task_id='clock',peer_session='pc-A',role='clock',ttl_ms=50,jetson_send_ns=500))
        assert worker.poll().receipt.reply==dict(version=1,jetson_send_ns=500,pc_receive_ns=1000,pc_send_ns=1010)
    finally:worker.close()


def test_replayed_poll_cannot_keep_connection_fresh_or_rearm_unready_owner():
    now=[10.]
    channel=RuntimePcChannel(clock=lambda:now[0])
    poll=PcRuntimePoll(peer_session='pc-A',sequence=1)
    channel.poll(poll);now[0]+=.5
    with pytest.raises(ValueError,match='replayed'):channel.poll(poll)
    assert channel.last_seen==10.
    worker=RuntimePcWorker(Mock(side_effect=AssertionError('unready owner called')),session='pc-A')
    try:
        worker.poll(config_ready=False)
        worker.accept(PcRuntimeTask(task_id='1',peer_session='pc-A',role='renderer',command=command(),ttl_ms=100))
        assert worker.poll().receipt.reply['ok'] is False
    finally:worker.close()


def test_parked_clock_poll_observes_new_pending_request_without_fabricating_receipt():
    from jetson.runtime_pc_channel import Pending
    channel=RuntimePcChannel(allowed_roles={'clock'},clock=lambda:10.)
    task=PcRuntimeTask(task_id='clock-1',peer_session='pc-A',role='clock',ttl_ms=40,jetson_send_ns=1)
    class Condition:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def notify_all(self):pass
        def wait_for(self,predicate,timeout):
            assert timeout==.02 and not predicate()
            channel.pending=Pending(task,10.04)
            assert predicate();return True
    channel.condition=Condition()
    value=channel.poll(PcRuntimePoll(peer_session='pc-A',sequence=1),wait_s=.02)
    assert value.task_id==task.task_id and not value.cancel
    assert channel.results=={} and channel.pending.task==task


def test_request_notifies_waiting_clock_poll_but_still_requires_actual_peer_receipt():
    channel=RuntimePcChannel(allowed_roles={'clock'},clock=lambda:10.)
    channel.poll(PcRuntimePoll(peer_session='pc-A',sequence=1))
    class Condition:
        notifications=0
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def notify_all(self):self.notifications+=1
        def wait_for(self,predicate,timeout):
            assert channel.pending is not None and self.notifications==1
            assert not predicate();return False
    channel.condition=Condition()
    with pytest.raises(TimeoutError):channel.call('clock',jetson_send_ns=1,timeout_s=.04)
    assert channel.pending is not None and not channel.results


@pytest.mark.parametrize('roles,wait_s', [({'clock'},.021),({'clock'},-1),({'clock'},True),
    ({'clock'},float('nan')),({'renderer'},.021),({'renderer','clock'},-.001)])
def test_parked_poll_is_bounded(roles,wait_s):
    channel=RuntimePcChannel(allowed_roles=roles)
    with pytest.raises(ValueError,match='empty-poll wait'):
        channel.poll(PcRuntimePoll(peer_session='pc-A',sequence=1),wait_s=wait_s)
    assert channel.peer_session is None and channel.last_seen is None


def test_renderer_poll_parks_only_while_nothing_is_outstanding():
    from jetson.runtime_pc_channel import Pending
    channel=RuntimePcChannel(allowed_roles={'renderer'},clock=lambda:10.)
    waits=[]
    class Condition:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def notify_all(self):pass
        def wait_for(self,predicate,timeout):waits.append(timeout);return predicate()
    channel.condition=Condition()
    assert channel.poll(PcRuntimePoll(peer_session='pc-A',sequence=1),wait_s=.02) is None
    assert waits==[.02]
    task=PcRuntimeTask(task_id='r-1',peer_session='pc-A',role='renderer',ttl_ms=500,
        command=OwnerCommand(request_id='r-1',phase='status'))
    channel.pending=Pending(task,11.)
    channel.poll(PcRuntimePoll(peer_session='pc-A',sequence=2),wait_s=.02)
    assert waits==[.02]          # outstanding task: answered at once, receipt stays prompt
