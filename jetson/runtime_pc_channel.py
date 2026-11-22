"""Thread-safe bounded owner calls over a PC-initiated polling connection.

No PC hostname/IP or inbound PC listener. Timeout sends cancellation until the
peer acknowledges: a delayed old command cannot silently overtake a new one.
Actual owner state must be reconciled after a timed-out in-flight native call.
"""
from collections import OrderedDict
from dataclasses import dataclass
import math
import threading
import time
import uuid
import ipaddress

from common.runtime_pc import PcRuntimePoll,PcRuntimeTask


@dataclass
class Pending:
    task:PcRuntimeTask
    deadline:float


class RuntimePcChannel:
    def __init__(self,*,clock=time.monotonic,allowed_roles=frozenset(('renderer','clock')),real_capable=False):
        self.real_capable=real_capable
        self.clock=clock
        self.allowed_roles=frozenset(allowed_roles)
        if not self.allowed_roles or not self.allowed_roles<= {'renderer','clock','recording','score'}:
            raise ValueError('invalid PC channel roles')
        if self.allowed_roles & {'renderer','clock'} and self.allowed_roles & {'recording','score'}:
            raise ValueError('auxiliary work needs a separate channel from renderer/clock')
        self.condition=threading.Condition()
        self.peer_session=None
        self.last_seen=None
        self.last_sequence=-1
        self.ready=False
        self.pending=None
        self.results=OrderedDict()
        self.return_receiver=None
        self.retired_peers=set()

    def connected(self):
        return self.last_seen is not None and 0 <= self.clock() - self.last_seen <= 1.

    def online(self):
        return self.ready and self.connected()

    def _result(self,task_id,reply):
        self.results[task_id]=reply
        while len(self.results)>128:self.results.popitem(last=False)

    def poll(self,value,*,peer_host=None,wait_s=0.):
        if type(wait_s) not in (int,float) or not 0<=wait_s<=.02:
            raise ValueError('empty-poll wait must be within [0,20] ms')
        poll=(value if isinstance(value,PcRuntimePoll) else PcRuntimePoll.model_validate_json(value))
        with self.condition:
            if poll.peer_session in self.retired_peers:raise ValueError('retired resident PC process')
            if poll.return_receiver is not None:
                if ('renderer' not in self.allowed_roles or peer_host is None
                        or ipaddress.ip_address(peer_host)!=ipaddress.ip_address(poll.return_receiver.host)):
                    raise ValueError('return receiver differs from actual TCP peer')
            if poll.peer_session!=self.peer_session:
                if self.last_seen is not None and 0<=self.clock()-self.last_seen<=1.:
                    raise ValueError('another resident PC process is still connected')
                if self.pending is not None:
                    self._result(self.pending.task.task_id,dict(ok=False,error='PC process session changed'))
                    self.pending=None
                if self.peer_session is not None:
                    if len(self.retired_peers)>=64:raise ValueError('PC retirement limit; restart coordinator')
                    self.retired_peers.add(self.peer_session)
                self.peer_session=poll.peer_session;self.last_sequence=-1
            if poll.sequence<=self.last_sequence:raise ValueError('replayed PC poll')
            self.last_sequence=poll.sequence;self.last_seen=self.clock()
            self.ready=poll.renderer_capable and poll.config_ready
            self.return_receiver=poll.return_receiver
            if not self.ready and self.pending is not None:
                self.pending.deadline=min(self.pending.deadline,self.clock())
            if (poll.receipt is not None and self.pending is not None
                    and poll.receipt.task_id==self.pending.task.task_id):
                self._result(poll.receipt.task_id,poll.receipt.reply)
                self.pending=None
            self.condition.notify_all()
            if self.pending is None and self.ready and wait_s:
                # With nothing outstanding the PC's poll is parked briefly. A new
                # request wakes it immediately, rather than waiting for an
                # independently phased next polling tick. While a task is
                # outstanding polls return at once, so its receipt is prompt.
                # Existing receipts have already notified their real waiter.
                self.condition.wait_for(lambda:self.pending is not None,wait_s)
                if self.peer_session!=poll.peer_session:
                    raise ValueError('PC process changed during parked poll')
            if self.pending is None:return None
            remaining=self.pending.deadline-self.clock()
            return self.pending.task.model_copy(update=dict(cancel=remaining<=0,
                ttl_ms=max(1,min(1500,math.ceil(remaining*1000)))))

    def registered_return(self):
        with self.condition:
            return self.peer_session,self.return_receiver if self.online() else None

    def call(self,role,command=None,*,jetson_send_ns=None,timeout_s=.5,auxiliary=None,include_peer=False):
        if not 0<timeout_s<=1.5:raise ValueError('PC RPC timeout must be (0,1.5s]')
        if role not in self.allowed_roles:raise ValueError('role is not allowed on this PC channel')
        with self.condition:
            if not self.online():raise RuntimeError('resident PC is offline/unready')
            if self.pending is not None:raise RuntimeError('prior PC acknowledgement still pending')
            task=PcRuntimeTask.model_validate(dict(task_id=uuid.uuid4().hex,peer_session=self.peer_session,
                role=role,command=command,auxiliary=auxiliary,jetson_send_ns=jetson_send_ns,
                ttl_ms=math.ceil(timeout_s*1000)),context={'resident_hil':self.real_capable})
            self.pending=Pending(task,self.clock()+timeout_s)
            self.condition.notify_all()
            if not self.condition.wait_for(lambda:task.task_id in self.results,timeout_s):
                # Retain the outstanding slot until cancel/completion/restart.
                # Never retry its mutation in a different peer session.
                self.pending.deadline=min(self.pending.deadline,self.clock())
                raise TimeoutError('PC runtime acknowledgement deadline')
            reply=self.results.pop(task.task_id)
            return dict(reply,peer_session=task.peer_session) if include_peer else reply
