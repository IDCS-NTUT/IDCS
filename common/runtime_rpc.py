"""Bounded private owner RPC. Each socket/context stays on its calling thread."""
from common.runtime_ipc import loopback_endpoint
import time


class LocalOwnerRpc:
    def __init__(self,endpoints):
        self.endpoints={role:loopback_endpoint(endpoint) for role,endpoint in endpoints.items()}

    def __call__(self,role,command,*,timeout_s=.5):
        import zmq
        if role not in self.endpoints:raise ValueError('owner role not configured')
        if not 0<timeout_s<=1.5:raise ValueError('invalid owner RPC deadline')
        context=zmq.Context();socket=context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER,0)
        socket.setsockopt(zmq.SNDTIMEO,max(1,int(timeout_s*1000)))
        socket.setsockopt(zmq.MAXMSGSIZE,1_048_576)
        try:
            deadline=time.monotonic()+timeout_s
            socket.connect(self.endpoints[role])
            socket.send_string(command.model_dump_json())
            remaining=deadline-time.monotonic()
            if remaining<=0 or not socket.poll(max(1,int(remaining*1000))):
                raise TimeoutError(f'{role} RPC deadline')
            return socket.recv_json()
        except zmq.ZMQError as exc:raise RuntimeError(f'{role} RPC transport: {exc}') from exc
        finally:socket.close(0);context.term()
