"""Embedded loopback console relay; never blocks GLib or owns native state.

The existing ROI seed endpoint remains the console-facing address. Only mode
requests cross this relay; exact-frame seed/lease/release stay on perception.
"""
import queue
import threading
import time

from common.runtime_ipc import loopback_endpoint
from common.visual_roi_seed import VisualRoiMode


class RuntimeModeServer:
    def __init__(self,runtime,endpoint):
        self.runtime=runtime
        self.endpoint=loopback_endpoint(endpoint)
        self.stop=threading.Event();self.bound=threading.Event();self.error=None
        self.thread=threading.Thread(target=self.run,name='runtime-console-mode',daemon=True)

    def start(self):
        self.thread.start()
        if not self.bound.wait(1) or self.error:raise RuntimeError(self.error or 'mode relay bind timed out')

    def run(self):
        import zmq
        from common.zmq_keepalive import keepalive_context
        context=keepalive_context();socket=context.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER,0);socket.setsockopt(zmq.MAXMSGSIZE,2048)
        try:
            socket.bind(self.endpoint);self.bound.set()
            while not self.stop.is_set():
                if not socket.poll(20):continue
                try:
                    command=VisualRoiMode.from_mapping(socket.recv_json())
                    ok,message=self.runtime.request_processing(command.as_message())
                    result=None;deadline=time.monotonic()+6
                    while ok and not self.stop.is_set() and time.monotonic()<deadline:
                        result=self.runtime.processing_result(command.command_id)
                        if result is not None:break
                        self.stop.wait(.005)
                    reply=(dict(result,command_id=command.command_id) if result is not None else
                        dict(ok=False,command_id=command.command_id,
                            message='processing transition completion unconfirmed' if ok else message))
                except Exception as exc:reply=dict(ok=False,message=str(exc))
                socket.send_json(reply)
        except Exception as exc:self.error=str(exc);self.bound.set()
        finally:socket.close(0);context.term()

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:self.thread.join(1)
        if self.thread.is_alive():raise RuntimeError('mode relay did not retire')


class RuntimeModeForwarder:
    def __init__(self,endpoint,notify):
        self.endpoint=loopback_endpoint(endpoint);self.notify=notify
        self.commands=queue.Queue(maxsize=1);self.stop=threading.Event()
        self.error=None
        self.thread=threading.Thread(target=self.run,name='perception-console-mode',daemon=True)

    def start(self):self.thread.start()

    def submit(self,command):
        if self.stop.is_set() or self.error or not self.thread.is_alive():return False
        try:self.commands.put_nowait(command);return True
        except queue.Full:return False

    def run(self):
        import zmq
        from common.zmq_keepalive import keepalive_context
        context=keepalive_context()
        try:
            while not self.stop.is_set():
                try:command=self.commands.get(timeout=.02)
                except queue.Empty:continue
                socket=context.socket(zmq.REQ)
                socket.setsockopt(zmq.LINGER,0);socket.setsockopt(zmq.SNDHWM,1)
                socket.setsockopt(zmq.MAXMSGSIZE,2048)
                reply=dict(ok=False,message='processing coordinator unavailable or timed out')
                try:
                    socket.connect(self.endpoint);socket.send_json(command.as_message(),flags=zmq.NOBLOCK)
                    deadline=time.monotonic()+6.5
                    while not self.stop.is_set() and time.monotonic()<deadline:
                        if socket.poll(20):
                            response=socket.recv_json()
                            if (isinstance(response,dict) and response.get('command_id')==command.command_id
                                    and type(response.get('ok')) is bool):reply=response
                            break
                except (ValueError,zmq.ZMQError):pass
                finally:socket.close(0)
                if not self.stop.is_set():
                    try:self.notify(command,reply)
                    except Exception as exc:self.error=str(exc)
        finally:context.term()

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:self.thread.join(1)
        if self.thread.is_alive():raise RuntimeError('perception mode relay did not retire')
