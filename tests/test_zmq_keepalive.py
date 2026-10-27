"""A peer that vanishes without closing its TCP links (a host reset).

A local proxy forwards a SUB to a PUB, then black-holes the established
connections while still forwarding new ones: the host is "back" but the old
links are half-open. Only a heartbeating SUB notices and reconnects.
"""

import socket
import threading
import time

import zmq

from common.zmq_keepalive import HEARTBEAT_TIMEOUT_MS, keepalive_context


class BlackHoleProxy:
    def __init__(self, target_port: int) -> None:
        self.target_port = target_port
        self.listener = socket.socket()
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen()
        self.port = self.listener.getsockname()[1]
        self.generation = 0
        self.closed = False
        self.held: list[socket.socket] = []
        threading.Thread(target=self._accept, daemon=True).start()

    def freeze(self) -> None:
        """Existing links stop carrying bytes but stay open."""
        self.generation += 1

    def _accept(self) -> None:
        while not self.closed:
            try:
                client, _ = self.listener.accept()
            except OSError:
                return
            upstream = socket.create_connection(("127.0.0.1", self.target_port))
            self.held += [client, upstream]
            generation = self.generation
            for a, b in ((client, upstream), (upstream, client)):
                threading.Thread(target=self._pipe, args=(a, b, generation), daemon=True).start()

    def _pipe(self, source: socket.socket, sink: socket.socket, generation: int) -> None:
        source.settimeout(0.05)
        while not self.closed:
            if generation != self.generation:
                time.sleep(0.05)  # swallow nothing, forward nothing, close nothing
                continue
            try:
                data = source.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                return
            if not data:
                return
            try:
                sink.sendall(data)
            except OSError:
                return

    def close(self) -> None:
        self.closed = True
        self.listener.close()
        for s in self.held:
            s.close()


def _receives(sub: zmq.Socket, timeout_s: float) -> bool:
    return bool(sub.poll(int(timeout_s * 1000)))


def test_heartbeats_recover_a_half_open_link_and_plain_sockets_do_not():
    plain_ctx, keep_ctx = zmq.Context(), keepalive_context()
    pub = plain_ctx.socket(zmq.PUB)
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    proxy = BlackHoleProxy(port)
    subs = {}
    for name, ctx in (("plain", plain_ctx), ("keepalive", keep_ctx)):
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.LINGER, 0)
        sub.setsockopt(zmq.RECONNECT_IVL, 100)
        sub.setsockopt_string(zmq.SUBSCRIBE, "")
        sub.connect(f"tcp://127.0.0.1:{proxy.port}")
        subs[name] = sub
    stop = threading.Event()

    def publish() -> None:
        while not stop.is_set():
            pub.send(b"tick")
            time.sleep(0.02)

    threading.Thread(target=publish, daemon=True).start()
    try:
        for sub in subs.values():
            assert _receives(sub, 2.0)
        proxy.freeze()
        time.sleep(0.3)
        for sub in subs.values():  # drain what was already delivered
            while sub.poll(0):
                sub.recv()
        began = time.monotonic()
        assert _receives(subs["keepalive"], HEARTBEAT_TIMEOUT_MS / 1000 + 3.0)
        recovered_s = time.monotonic() - began
        assert recovered_s >= HEARTBEAT_TIMEOUT_MS / 1000 - 1.5  # it was really cut off
        assert not _receives(subs["plain"], 0.5)  # still holding the dead link
    finally:
        stop.set()
        proxy.close()
        for sub in subs.values():
            sub.close(0)
        pub.close(0)
        plain_ctx.term()
        keep_ctx.term()
