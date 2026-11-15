"""Nonblocking outbound-agent adapter; one bounded local owner call at a time.

The injected call owns local sockets on its worker thread. No GPU context,
systemctl, panel publisher, motor interface or positional integration here.
"""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import uuid

from common.runtime_pc import PcRuntimeTask,PcRuntimePoll,PcRuntimeReceipt


class RuntimePcWorker:
    def __init__(self,call,*,session=None,clock=time.monotonic_ns,allowed_roles=frozenset(('renderer','clock')),real_capable=False):
        self.real_capable=real_capable
        self.call,self.clock=call,clock
        self.allowed_roles=frozenset(allowed_roles)
        if (not self.allowed_roles or not self.allowed_roles<= {'renderer','clock','recording','score'}
                or self.allowed_roles & {'renderer','clock'} and self.allowed_roles & {'recording','score'}):
            raise ValueError('PC worker requires a separate auxiliary lane')
        self.session=session or uuid.uuid4().hex
        self.sequence=0
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='resident-pc-owner')
        self.lock=threading.Lock()
        self.active=None
        self.future=None
        self.cancelled=False
        self.receipts=OrderedDict()
        self.receipt=None
        self.ready=True

    @staticmethod
    def _same(a,b):
        return a.model_copy(update={'ttl_ms':1,'cancel':False})==b.model_copy(update={'ttl_ms':1,'cancel':False})

    def _run(self,task):
        received=self.clock()
        if task.role=='clock':
            return dict(version=1,jetson_send_ns=task.jetson_send_ns,
                pc_receive_ns=received,pc_send_ns=self.clock())
        return self.call(task.role,task.command if task.role=='renderer' else task.auxiliary,
            timeout_s=task.ttl_ms/1000)

    def _remember(self,task,reply):
        self.receipt=PcRuntimeReceipt(task_id=task.task_id,peer_session=self.session,reply=reply)
        self.receipts[task.task_id]=(task,self.receipt)
        while len(self.receipts)>128:self.receipts.popitem(last=False)

    def _collect(self):
        if self.future is None or not self.future.done():return
        try:reply=self.future.result()
        except Exception as exc:reply=dict(ok=False,error=str(exc))
        if self.cancelled:
            reply=dict(ok=False,error='request cancelled or completed after deadline; reconcile owner state')
        self._remember(self.active,reply)
        self.active=self.future=None;self.cancelled=False

    def poll(self,*,config_ready=True,renderer_capable=True,return_receiver=None):
        with self.lock:
            self._collect();self.sequence+=1
            self.ready=config_ready and renderer_capable
            return PcRuntimePoll(peer_session=self.session,sequence=self.sequence,
                config_ready=config_ready,renderer_capable=renderer_capable,receipt=self.receipt,
                return_receiver=return_receiver)

    def accept(self,value):
        if value is None:return
        task=value if isinstance(value,PcRuntimeTask) else PcRuntimeTask.model_validate(value,context={'resident_hil':self.real_capable})
        if task.peer_session!=self.session:raise ValueError('task belongs to another PC process')
        if task.role not in self.allowed_roles:raise ValueError('task role not allowed on this worker lane')
        with self.lock:
            self._collect()
            if task.task_id in self.receipts:
                old,receipt=self.receipts[task.task_id]
                if not self._same(old,task):raise ValueError('PC task ID/body mismatch')
                self.receipt=receipt;return
            if self.active is not None:
                if not self._same(self.active,task):raise RuntimeError('PC owner request already active')
                if task.cancel:
                    self.cancelled=True;self.future.cancel()
                return
            if task.cancel:
                self._remember(task,dict(ok=False,error='cancelled before owner dispatch'));return
            if not self.ready:
                self._remember(task,dict(ok=False,error='PC config/renderer unready'));return
            if task.role=='clock':
                # Two timestamp reads are not native owner work. Respond on
                # the receiving poll thread instead of paying executor wakeup
                # latency in a tightly bounded four-timestamp exchange.
                self._remember(task,self._run(task));return
            self.active=task;self.cancelled=False
            self.future=self.executor.submit(self._run,task)

    def close(self):
        # Local call transport must enforce its own bounded timeout. Never leave
        # a socket/context on another thread or hide unfinished native ownership.
        self.executor.shutdown(wait=True,cancel_futures=True)
