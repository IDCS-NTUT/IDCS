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
                if not socket.poll(750 if action in ('stop','revoke','authorize') else 100):
                    raise TimeoutError('resident serial '+action+' timeout')
                reply=socket.recv_json()
                if reply.get('ok') is not True:raise RuntimeError(reply.get('error','serial refused'))
                return reply['state']

    def status(self):return self._call('status')
    def authorize(self,grant_id):return self._call('authorize',grant_id)
    def activate(self,lease):return self._call('activate',json.loads(lease.model_dump_json()))
    def renew(self,lease):return self._call('renew',json.loads(lease.model_dump_json()))
    def motion(self,batch):return self._call('motion',json.loads(batch.model_dump_json()))
    def stop(self):return self._call('stop')
    def pause(self):return self._call('pause')
    def resume(self):return self._call('resume')
    def revoke(self,reason='operator revoked HIL'):return self._call('revoke',reason)
