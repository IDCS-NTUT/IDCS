"""ZMTP heartbeats for every socket a runtime service opens.

A host that resets without closing its connections leaves its peers holding
half-open TCP links: a SUB or REQ never sends, so it never notices, and keeps
waiting after the host is back. With heartbeats each side pings every
``HEARTBEAT_IVL_MS`` and drops a connection silent for ``HEARTBEAT_TIMEOUT_MS``;
libzmq then reconnects on its own. Pings are answered by the libzmq I/O
thread, so a busy application thread does not trip the timeout.

Options are set as context defaults, so they apply to sockets the context
creates afterwards. Requires libzmq >= 4.2 (all hosts run 4.3.5).
"""

from __future__ import annotations

import zmq

HEARTBEAT_IVL_MS = 1000
HEARTBEAT_TIMEOUT_MS = 4000
CONNECT_TIMEOUT_MS = 2000  # retry a down host every reconnect interval, not after the OS SYN timeout

OPTIONS = {
    zmq.HEARTBEAT_IVL: HEARTBEAT_IVL_MS,
    zmq.HEARTBEAT_TIMEOUT: HEARTBEAT_TIMEOUT_MS,
    zmq.HEARTBEAT_TTL: HEARTBEAT_TIMEOUT_MS,
    zmq.CONNECT_TIMEOUT: CONNECT_TIMEOUT_MS,
}


def apply_keepalive(ctx: zmq.Context) -> zmq.Context:
    setsockopt = getattr(ctx, "setsockopt", None)  # test doubles stand in for zmq.Context
    if setsockopt is not None:
        for option, value in OPTIONS.items():
            setsockopt(option, value)
    return ctx


def keepalive_context(*, instance: bool = False) -> zmq.Context:
    """A new context (or the process singleton) whose sockets heartbeat."""
    return apply_keepalive(zmq.Context.instance() if instance else zmq.Context())
