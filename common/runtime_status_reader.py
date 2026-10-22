"""Nonblocking read-only operator status polling; no command submission API."""
import json
import zmq
from common.operator_commands import OperatorCommand
from common.runtime_ipc import tcp_endpoint


class RuntimeStatusReader:
    def __init__(self, context, endpoint):
        self.context, self.endpoint = context, tcp_endpoint(endpoint)
        self.socket = None
        self.sent_s = None
        self.next_s = 0.

    def _connect(self):
        self.close()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDHWM, 1)
        self.socket.setsockopt(zmq.RCVHWM, 1)
        self.socket.setsockopt(zmq.MAXMSGSIZE, 262144)
        self.socket.connect(self.endpoint)

    def poll(self, now_s):
        state = None
        if self.socket is None:self._connect()
        if self.sent_s is not None:
            try:raw = self.socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                if now_s-self.sent_s > .5:self._connect()
            else:
                self.sent_s = None
                try:
                    reply = json.loads(raw)
                    if isinstance(reply, dict) and reply.get('ok') is True and isinstance(reply.get('state'), dict):
                        state = reply['state']
                except (ValueError, TypeError):pass
        if self.sent_s is None and now_s >= self.next_s:
            try:self.socket.send_string(OperatorCommand('status').to_json(), flags=zmq.NOBLOCK)
            except zmq.Again:pass
            else:self.sent_s, self.next_s = now_s, now_s+.2
        return state

    def close(self):
        if self.socket is not None:self.socket.close(0)
        self.socket, self.sent_s = None, None
