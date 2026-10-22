"""PC-initiated resident runtime connection; embed in the PC mode-agent role.

No inbound PC listener, service action or motion authority. Native rendering
stays in its owner process. This agent only forwards narrow owner requests.
"""
import threading
import time

from common.runtime_rpc import LocalOwnerRpc
from pc.runtime_pc_worker import RuntimePcWorker


class RuntimePcAgent:
    def __init__(self,endpoint,renderer,*,call=None,interval_s=.005):
        self.endpoint=endpoint
        if not .001<=interval_s<=.02:raise ValueError('PC polling interval must be [1,20]ms')
        self.interval_s=interval_s
        self.worker=RuntimePcWorker(call or LocalOwnerRpc(dict(renderer=renderer)))
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.run,name='resident-pc-outbound',daemon=True)
        self.config_ready=True
        self.renderer_capable=True
        self.error=None
        self.last_reply_ns=None

    def start(self):self.thread.start()

    def run(self):
        import zmq
        context=zmq.Context();socket=None
        try:
            while not self.stop.is_set():
                try:
                    if socket is None:
                        socket=context.socket(zmq.REQ);socket.setsockopt(zmq.LINGER,0)
                        socket.setsockopt(zmq.SNDTIMEO,100);socket.setsockopt(zmq.MAXMSGSIZE,65536)
                        socket.connect(self.endpoint)
                    socket.send_string(self.worker.poll(config_ready=self.config_ready,
                        renderer_capable=self.renderer_capable).model_dump_json())
                    if not socket.poll(100):raise TimeoutError('resident coordinator did not reply')
                    reply=socket.recv_json()
                    if not reply.get('ok'):raise ValueError(str(reply.get('error')))
                    task=reply.get('task')
                    self.worker.accept(task)
                    self.error=None;self.last_reply_ns=time.monotonic_ns()
                    if task is not None and task.get('role')=='clock':continue
                except (ValueError,RuntimeError,TimeoutError,zmq.ZMQError) as exc:
                    self.error=str(exc)
                    if socket is not None:socket.close(0);socket=None
                self.stop.wait(self.interval_s)
        finally:
            if socket is not None:socket.close(0)
            context.term()

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:self.thread.join(2)
        if self.thread.is_alive():raise RuntimeError('outbound PC thread did not retire')
        self.worker.close()
