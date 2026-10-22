"""Encoder-header dispatch independent of the render/RPC loop.

The worker owns its context/socket throughout. Captured immutable frame tags,
not the renderer's latest token, scope delayed encoder completions.
"""
import threading
import zmq
from common.runtime_ipc import tcp_endpoint


class RuntimeHeaderSender:
    def __init__(self,writer,tags,endpoint,*,context_factory=zmq.Context):
        self.writer,self.tags,self.endpoint=writer,tags,tcp_endpoint(endpoint)
        self.context_factory=context_factory
        self.stop=threading.Event();self.ready=threading.Event();self.lock=threading.Lock()
        self.counts=dict(sent=0,dropped=0,discarded=0);self.error=None
        self.thread=threading.Thread(target=self.run,name='resident-uplink-headers',daemon=True)

    def start(self):
        self.thread.start()
        if not self.ready.wait(1) or self.error:raise RuntimeError(self.error or 'header sender startup timeout')

    def _count(self,key):
        with self.lock:self.counts[key]+=1

    def status(self):
        with self.lock:return dict(self.counts,error=self.error)

    def run(self):
        context=socket=None
        try:
            context=self.context_factory();socket=context.socket(zmq.PUSH)
            socket.setsockopt(zmq.SNDHWM,8);socket.setsockopt(zmq.LINGER,0)
            socket.connect(self.endpoint);self.ready.set()
            while not self.stop.is_set():
                header=self.writer.wait_identity_header(.01)
                if header is None:continue
                tagged=self.tags.tag(header)
                if tagged is None:self._count('discarded');continue
                try:socket.send_json(tagged,flags=zmq.NOBLOCK);self._count('sent')
                except zmq.Again:self._count('dropped')
        except Exception as exc:
            with self.lock:self.error=str(exc)[:500]
            self.ready.set()
        finally:
            if socket is not None:socket.close(0)
            if context is not None:context.term()

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:self.thread.join(1.5)
        if self.thread.is_alive():raise RuntimeError('header sender did not retire')
