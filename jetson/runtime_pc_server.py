"""Outbound-PC runtime transport, embedded in the operator agent role.

Optional clock proxy is a private REP endpoint for existing ClockPoller clients;
its independent thread cannot deadlock the peer's polling/receipt thread.
"""
import json
import threading
import time
from common.runtime_ipc import loopback_endpoint


class RuntimePcServer:
    def __init__(self,channel,endpoint,*,clock_endpoint=None,expected_peer=None):
        self.channel,self.endpoint=channel,endpoint
        self.clock_endpoint=None if clock_endpoint is None else loopback_endpoint(clock_endpoint)
        self.expected_peer=expected_peer
        self.stop=threading.Event()
        self.threads=[]
        self.errors=[]

    def _start(self,endpoint,handler):
        ready=threading.Event();startup=[]
        def run():
            import zmq
            from common.zmq_keepalive import keepalive_context
            context=keepalive_context();socket=context.socket(zmq.REP)
            socket.setsockopt(zmq.LINGER,0);socket.setsockopt(zmq.MAXMSGSIZE,65536)
            socket.setsockopt(zmq.SNDTIMEO,50)
            try:
                try:socket.bind(endpoint)
                except Exception as exc:startup.append(str(exc));return
                finally:ready.set()
                while not self.stop.is_set():
                    if not socket.poll(20):continue
                    frame=socket.recv(copy=False)
                    try:peer_host=frame.get('Peer-Address')
                    except (ValueError,KeyError,zmq.ZMQError):peer_host=None
                    try:reply=handler(bytes(frame),peer_host=peer_host)
                    except Exception as exc:reply=dict(ok=False,error=str(exc))
                    socket.send_json(reply)
            except Exception as exc:self.errors.append(str(exc))
            finally:socket.close(0);context.term()
        thread=threading.Thread(target=run,name='resident-pc-server',daemon=True)
        self.threads.append(thread);thread.start()
        if not ready.wait(1) or startup:raise RuntimeError('; '.join(startup) or 'PC server startup timeout')

    def start(self):
        def poll(payload,*,peer_host=None):
            # Park an empty poll up to 20 ms (woken by a new request): every
            # lane used to answer at once and the PC re-polled every 5 ms.
            task=self.channel.poll(payload,peer_host=peer_host,wait_s=.02)
            return dict(ok=True,task=None if task is None else task.model_dump(mode='json'))
        self._start(self.endpoint,poll)
        if self.clock_endpoint:
            def clock(payload,*,peer_host=None):
                request=json.loads(payload)
                sent=request['jetson_send_ns']
                if request.get('version')!=1 or type(sent) is not int or sent<0:
                    raise ValueError('invalid clock request')
                def matched():
                    return (self.expected_peer is None or self.expected_peer() is not None
                        and self.expected_peer()==self.channel.peer_session)
                if not matched():raise ValueError('clock peer differs from renderer process session')
                # All four actual timestamps survive the proxy. Queue/network
                # delays widen the interval, never become guessed PC offsets.
                reply=self.channel.call('clock',jetson_send_ns=sent,timeout_s=.04)
                if not matched():raise ValueError('clock peer changed during exchange')
                return reply
            self._start(self.clock_endpoint,clock)

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join(2)
            if thread.is_alive():raise RuntimeError('PC server thread did not retire')
