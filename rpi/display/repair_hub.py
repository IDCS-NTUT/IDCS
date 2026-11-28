"""Pi end of the restart helpers (``tools.resident_repair``).

The Jetson and PC helpers dial this ROUTER and report their services every two
seconds; the fault monitor reads the latest report per host and asks a helper
to restart one service after the operator acknowledged a fault. The Pi's own
services are handled in-process by the same ``RepairService`` code.

Everything here is non-blocking: replies and reports are drained each display
tick, so a silent helper never stalls the menu.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from tools.resident_repair import RepairPolicy, RepairService

log = logging.getLogger(__name__)

REPORT_STALE_S = 6.0  # three missed reports
LOCAL_PERIOD_S = 2.0
PI_POLICY = dict(host="pi", systemctl="user",
                 watch=["idcs-manual.service", "idcs-operator-display.service"],
                 # The display restarting itself is the last resort for a dead
                 # video receiver; idcs-manual (panel, E-stop) is never restarted.
                 restart=["idcs-operator-display.service"])


@dataclass
class HostReport:
    received_s: float
    units: dict
    restartable: tuple
    error: str | None = None


@dataclass
class RepairHub:
    socket: Any = None  # zmq ROUTER, or None in tests
    local: RepairService | None = None
    clock: Callable[[], float] = time.monotonic
    reports: dict = field(default_factory=dict)
    replies: list = field(default_factory=list)  # repair_reply_v1, drained by the monitor
    _local_next_s: float = 0.0

    @classmethod
    def bind(cls, ctx, endpoint: str, *, local: RepairService | None = None) -> "RepairHub":
        import zmq

        sock = ctx.socket(zmq.ROUTER)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.ROUTER_MANDATORY, 1)  # a request to an absent helper fails at once
        sock.setsockopt(zmq.ROUTER_HANDOVER, 1)  # a reconnecting helper takes its name back
        sock.bind(endpoint)
        return cls(socket=sock, local=local)

    @staticmethod
    def pi_service() -> RepairService:
        return RepairService(RepairPolicy.from_mapping(PI_POLICY))

    def poll(self) -> None:
        now = self.clock()
        if self.socket is not None:
            import zmq

            for _ in range(32):
                try:
                    identity, raw = self.socket.recv_multipart(zmq.NOBLOCK)[-2:]
                except zmq.Again:
                    break
                except ValueError:
                    continue
                self.receive(identity.decode(errors="replace"), raw, now)
        if self.local is not None and now >= self._local_next_s:
            self._local_next_s = now + LOCAL_PERIOD_S
            try:
                self._report(self.local.status(), "pi", now)
            except Exception as exc:  # noqa: BLE001 - a broken systemctl must not stop the display
                self.reports["pi"] = HostReport(now, {}, (), error=str(exc))

    def receive(self, host: str, raw: bytes, now: float) -> None:
        try:
            message = json.loads(raw)
        except ValueError:
            return
        if not isinstance(message, dict):
            return
        if message.get("type") == "repair_status_v1":
            self._report(message, host, now)
        elif message.get("type") == "repair_reply_v1":
            self.replies.append(dict(message, host=host))

    def _report(self, message: dict, host: str, now: float) -> None:
        units = message.get("units") if isinstance(message.get("units"), dict) else {}
        self.reports[host] = HostReport(now, units, tuple(message.get("restartable") or ()),
                                        error=None if message.get("ok", True) else str(message.get("error")))

    def report(self, host: str) -> HostReport | None:
        report = self.reports.get(host)
        if report is None or self.clock() - report.received_s > REPORT_STALE_S:
            return None
        return report

    def restart(self, host: str, unit: str, reason: str) -> tuple[str, str | None]:
        """Ask; the reply arrives in ``replies``. Returns (request_id, error if it could not be asked)."""
        request_id = uuid.uuid4().hex
        if host == "pi":
            if self.local is None:
                return request_id, "no local restart service"
            reply = self.local.restart(unit, reason)
            self.replies.append(dict(reply, type="repair_reply_v1", request_id=request_id, host="pi"))
            return request_id, None
        if self.socket is None or self.report(host) is None:
            return request_id, f"{host} restart helper not connected"
        import zmq

        message = dict(type="repair_restart_v1", request_id=request_id, unit=unit, reason=reason)
        try:
            self.socket.send_multipart([host.encode(), json.dumps(message).encode()], flags=zmq.NOBLOCK)
        except (zmq.Again, zmq.ZMQError) as exc:
            return request_id, f"{host} restart helper not reachable ({exc})"
        log.warning("asked %s to restart %s (%s)", host, unit, reason)
        return request_id, None

    def power(self, host: str, action: str, delay_s: float | None = None) -> tuple[str, str | None]:
        """Reboot/power off one host (repair_power_v1); 'pi' runs locally after ``delay_s``."""
        request_id = uuid.uuid4().hex
        if host == "pi":
            if self.local is None:
                return request_id, "no local repair service"
            reply = self.local.power(action, **({} if delay_s is None else dict(delay_s=delay_s)))
            self.replies.append(dict(reply, type="repair_reply_v1", request_id=request_id, host="pi"))
            return request_id, None if reply.get("ok") else reply.get("error")
        if self.socket is None or self.report(host) is None:
            return request_id, f"{host} helper not connected"
        import zmq

        message = dict(type="repair_power_v1", request_id=request_id, action=action)
        try:
            self.socket.send_multipart([host.encode(), json.dumps(message).encode()], flags=zmq.NOBLOCK)
        except (zmq.Again, zmq.ZMQError) as exc:
            return request_id, f"{host} helper not reachable ({exc})"
        log.warning("asked %s to %s", host, action)
        return request_id, None

    def take_replies(self) -> list:
        replies, self.replies = self.replies, []
        return replies

    def close(self) -> None:
        if self.socket is not None:
            self.socket.close(0)
