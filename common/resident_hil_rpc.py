"""Private HIL serial RPC. No service lifecycle or grant creation."""
import json
import os
import time
import zmq

_DIAG=bool(os.environ.get('IDCS_BRIDGE_SLOW_LOOP_MS'))  # bench diagnostics only

from common.runtime_ipc import loopback_endpoint


class HilSerialClient:
    def __init__(self,endpoint='tcp://127.0.0.1:25576'):
        self.endpoint=loopback_endpoint(endpoint)

    def _call(self,action,body=None):
        if not _DIAG:return self._call_inner(action,body)
        started=time.monotonic()
        try:return self._call_inner(action,body)
        finally:
            elapsed=(time.monotonic()-started)*1000
            if elapsed>15:print(f'[serial-rpc] {action} {elapsed:.1f} ms',flush=True)

    def _call_inner(self,action,body=None):
        # Each caller owns its socket/context; stop is not serialized behind a
        # coordinator-side health lock. The serial owner still serializes wire.
        with zmq.Context() as context:
            with context.socket(zmq.REQ) as socket:
                socket.setsockopt(zmq.LINGER,0);socket.setsockopt(zmq.SNDTIMEO,100)
                socket.connect(self.endpoint)
                socket.send_json(dict(action=action,body=body))
                if not socket.poll(3000 if action in ('yaw_home','pitch_level') else
                                   750 if action in ('stop','revoke','authorize','resume','release') else 100):
                    raise TimeoutError('resident serial '+action+' timeout')
                reply=socket.recv_json()
                if reply.get('ok') is not True:raise RuntimeError(reply.get('error','serial refused'))
                return reply['state']

    # Non-blocking motion (headroom 2026-11-24): a synchronous motion call waited ~4 ms per batch for the
    # serial owner's bus thread. The batch is sent on a DEALER socket (the owner's ROUTER answers it like any
    # request); replies are collected by collect_async() on the next loop, and a refusal or a missing reply
    # raises there, so the motion owner revokes exactly as before, one loop later. A refused batch is never
    # written, so nothing moves meanwhile.
    ASYNC_REPLY_TIMEOUT_NS=500_000_000

    def motion_async(self,batch):
        if getattr(self,'_dealer',None) is None:
            self._async_ctx=zmq.Context();self._dealer=self._async_ctx.socket(zmq.DEALER)
            self._dealer.setsockopt(zmq.LINGER,0);self._dealer.connect(self.endpoint);self._pending=[]
        self._dealer.send_multipart([b'',json.dumps(dict(action='motion',body=json.loads(batch.model_dump_json()))).encode()])
        self._pending.append(time.monotonic_ns())

    def collect_async(self):
        dealer=getattr(self,'_dealer',None)
        if dealer is None:return
        while True:
            try:frames=dealer.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:break
            if self._pending:self._pending.pop(0)
            reply=json.loads(frames[-1])
            if reply.get('ok') is not True and not reply.get('stale'):
                raise RuntimeError('serial refused motion: '+str(reply.get('error','')))
        if self._pending and time.monotonic_ns()-self._pending[0]>self.ASYNC_REPLY_TIMEOUT_NS:
            raise TimeoutError('resident serial motion reply missing')

    def status(self):return self._call('status')
    def authorize(self,grant_id):return self._call('authorize',grant_id)
    def activate(self,lease):return self._call('activate',json.loads(lease.model_dump_json()))
    def renew(self,lease):return self._call('renew',json.loads(lease.model_dump_json()))
    def motion(self,batch):return self._call('motion',json.loads(batch.model_dump_json()))
    def stop(self):return self._call('stop')
    def pause(self,hold_only=False):return self._call('pause','hold-only' if hold_only else None)
    def resume(self):return self._call('resume')
    def revoke(self,reason='operator revoked HIL'):return self._call('revoke',reason)
    def release(self,address):return self._call('release',int(address))
    def yaw_home(self,step):return self._call('yaw_home',step)
    def pitch_level(self):return self._call('pitch_level')


class StatusPoller:
    """Background serial status fetch for the bridge (structural fix 2026-11-23).

    A thread with its own connection asks the serial owner for its status every ``period_s`` and keeps the
    newest reply with the monotonic time the request was SENT (a conservative age). The bridge main loop
    reads ``latest(max_age_ns)`` without blocking; state-changing calls stay synchronous on HilSerialClient.
    """

    def __init__(self,endpoint='tcp://127.0.0.1:25576',period_s=None,timeout_ms=200):
        import threading
        if period_s is None:
            from common import hil_timing
            period_s=hil_timing.tuning().poller_period_ms/1000
        self.endpoint=loopback_endpoint(endpoint);self.period_s=period_s;self.timeout_ms=timeout_ms
        self._latest=None  # (status, sent_ns), replaced whole
        self._stop=threading.Event()
        self._thread=threading.Thread(target=self._run,name='serial-status-poller',daemon=True)

    def start(self):
        self._thread.start();return self

    def close(self):
        self._stop.set();self._thread.join(1)

    def latest(self,max_age_ns,now_ns=None):
        value=self._latest
        if value is None:return None
        now_ns=time.monotonic_ns() if now_ns is None else now_ns
        return value[0] if 0<=now_ns-value[1]<=max_age_ns else None

    def _run(self):
        with zmq.Context() as context:
            socket=None
            while not self._stop.is_set():
                if socket is None:
                    socket=context.socket(zmq.REQ);socket.setsockopt(zmq.LINGER,0);socket.connect(self.endpoint)
                sent=time.monotonic_ns()
                try:
                    socket.send_json(dict(action='status',body=None))
                    if socket.poll(self.timeout_ms):
                        reply=socket.recv_json()
                        if reply.get('ok') is True:self._latest=(reply['state'],sent)
                        if _DIAG and time.monotonic_ns()-sent>15_000_000:
                            print(f'[status-poller] fetch {(time.monotonic_ns()-sent)/1e6:.1f} ms',flush=True)
                    else:
                        socket.close(0);socket=None  # reset a stuck REQ; the next round reconnects
                except zmq.ZMQError:
                    if socket is not None:socket.close(0)
                    socket=None
                self._stop.wait(self.period_s)
            if socket is not None:socket.close(0)
