"""Host-local service status and bounded restarts for the Pi fault monitor.

The Pi operator display asks this helper, after the operator acknowledged a
fault, to restart one resident service on this host. The helper runs beside
the services it restarts, so a hung coordinator cannot block its own repair.

It only ever restarts units in its configured ``restart`` list, never the
motor path (``NEVER``, whatever the config says), and at most
``max_restarts`` times per unit in ``window_s``; after that it refuses and the
fault says it needs attention. ``status`` reports every watched unit so the Pi
can tell a crash (systemd restarted it: NRestarts grew) from a deliberate
restart (new PID, same NRestarts) and see units that gave up restarting.

The helper connects out to the Pi display (DEALER -> ROUTER, identity = host),
sends ``repair_status_v1`` every ``STATUS_PERIOD_S`` and answers::

    {"type": "repair_restart_v1", "request_id": "...", "unit": "idcs-perception.service", "reason": "video"}

with ``repair_reply_v1`` carrying the same ``request_id``.

Power (user, event 2026-11-27: "menu item to shut down or restart")::

    {"type": "repair_power_v1", "request_id": "...", "action": "reboot" | "poweroff"}

is answered first and carried out ``POWER_DELAY_S`` later (system-level ``systemctl``: ``sudo -n`` on the
Jetson; on the Pi/PC the logged-in desktop user's ``systemctl`` (logind), ``sudo -n`` as the fallback).
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import subprocess
import time
from typing import Callable, Sequence

log = logging.getLogger(__name__)

# The motor path and the panel/E-stop path are restarted by people, not by this.
NEVER = frozenset({"idcs-bridge.service", "idcs-serial.service", "idcs-controller.service",
                   "idcs-manual.service"})
PROPERTIES = ("Id", "ActiveState", "SubState", "Result", "NRestarts", "MainPID")
REQUEST_TIMEOUT_S = 10
STATUS_PERIOD_S = 2.0
POWER_ACTIONS = ("reboot", "poweroff")
POWER_DELAY_S = 3.0


def run_command(argv: Sequence[str]) -> str:
    return subprocess.run(list(argv), check=True, capture_output=True, text=True,
                          timeout=REQUEST_TIMEOUT_S).stdout


@dataclass
class RepairPolicy:
    host: str
    systemctl: Sequence[str]
    watch: Sequence[str]
    restart: Sequence[str]
    max_restarts: int = 2
    window_s: float = 600.0

    @property
    def reader(self) -> Sequence[str]:
        return tuple(word for word in self.systemctl if word not in ("sudo", "-n"))

    @classmethod
    def from_mapping(cls, value: dict) -> "RepairPolicy":
        system = value.get("systemctl", "user")
        if system not in ("system", "user"):
            raise ValueError("repair.systemctl must be system or user")
        policy = cls(host=str(value["host"]),
                     systemctl=("sudo", "-n", "systemctl") if system == "system" else ("systemctl", "--user"),
                     watch=tuple(value.get("watch") or ()), restart=tuple(value.get("restart") or ()),
                     max_restarts=int(value.get("max_restarts", 2)), window_s=float(value.get("window_s", 600)))
        policy.check()
        return policy

    def check(self) -> None:
        names = set(self.watch) | set(self.restart)
        if any(not (name.startswith("idcs-") and name.endswith(".service")) for name in names):
            raise ValueError("repair units must be idcs-*.service")
        if set(self.restart) & NEVER:
            raise ValueError("repair may not restart " + ", ".join(sorted(set(self.restart) & NEVER)))
        if not set(self.restart) <= set(self.watch):
            raise ValueError("every restartable unit must also be watched")


@dataclass
class RepairService:
    policy: RepairPolicy
    run: Callable[[Sequence[str]], str] = run_command
    clock: Callable[[], float] = time.monotonic
    _history: dict = field(default_factory=dict)

    def status(self) -> dict:
        names = list(self.policy.watch)
        if not names:
            return dict(ok=True, host=self.policy.host, units={}, restartable=[])
        # Reading unit state needs no root: keep sudo (and its journal lines) for restarts.
        raw = self.run([*self.policy.reader, "show", *names, *(f"-p{p}" for p in PROPERTIES)])
        units = {}
        for block in raw.strip().split("\n\n"):
            row = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
            name = row.get("Id")
            if name not in names:
                continue
            units[name] = dict(active=row.get("ActiveState"), sub=row.get("SubState"), result=row.get("Result"),
                               restarts=_int(row.get("NRestarts")), pid=_int(row.get("MainPID")))
        return dict(ok=True, host=self.policy.host, units=units, restartable=list(self.policy.restart),
                    budget={name: self.remaining(name) for name in self.policy.restart})

    def remaining(self, unit: str) -> int:
        recent = self._history.setdefault(unit, deque())
        now = self.clock()
        while recent and now - recent[0] > self.policy.window_s:
            recent.popleft()
        return max(0, self.policy.max_restarts - len(recent))

    def restart(self, unit: str, reason: str = "") -> dict:
        if unit in NEVER or unit not in self.policy.restart:
            return dict(ok=False, unit=unit, error="not restartable here")
        if self.remaining(unit) <= 0:
            return dict(ok=False, unit=unit, error="restart limit reached", limit=True)
        self._history[unit].append(self.clock())
        log.warning("restarting %s (%s)", unit, reason or "no reason given")
        try:
            # A unit that gave up restarting must be reset before it starts again.
            self.run([*self.policy.systemctl, "reset-failed", unit])
            self.run([*self.policy.systemctl, "restart", "--no-block", unit])
        except (OSError, subprocess.SubprocessError) as exc:
            return dict(ok=False, unit=unit, error=f"systemctl: {exc}")
        return dict(ok=True, unit=unit, queued=True, remaining=self.remaining(unit))

    def power_commands(self, action: str) -> list:
        if self.policy.systemctl[:2] == ("sudo", "-n"):
            return [["sudo", "-n", "systemctl", action]]
        return [["systemctl", action], ["sudo", "-n", "systemctl", action]]

    def power(self, action: str, delay_s: float = POWER_DELAY_S) -> dict:
        """Reboot/power off this host after ``delay_s`` (the reply goes out first)."""
        if action not in POWER_ACTIONS:
            return dict(ok=False, error=f"unknown power action {action!r}")
        commands = self.power_commands(action)

        def carry_out():
            for argv in commands:
                try:
                    self.run(argv); log.warning("%s: %s", action, " ".join(argv)); return
                except (OSError, subprocess.SubprocessError) as exc:
                    log.warning("%s via %s failed: %s", action, " ".join(argv), exc)
            log.error("%s: every command failed", action)
        log.warning("%s of host %s in %.0f s", action, self.policy.host, delay_s)
        if delay_s <= 0:
            carry_out()
        else:
            import threading
            timer = threading.Timer(delay_s, carry_out); timer.daemon = True; timer.start()
        return dict(ok=True, action=action, host=self.policy.host, delay_s=delay_s)

    def handle(self, request: object) -> dict:
        if not isinstance(request, dict):
            return dict(ok=False, error="request must be an object")
        kind = request.get("type")
        try:
            if kind == "repair_status_v1":
                return self.status()
            if kind == "repair_restart_v1":
                return self.restart(str(request.get("unit")), str(request.get("reason") or ""))
            if kind == "repair_power_v1":
                return self.power(str(request.get("action")))
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            return dict(ok=False, error=str(exc))
        return dict(ok=False, error=f"unknown request {kind!r}")


def _int(value: object) -> int | None:
    try:
        return int(str(value))
    except ValueError:
        return None


def serve(service: RepairService, hub: str, stop, *, settings=None, context=None,
          report_s: float = STATUS_PERIOD_S, clock: Callable[[], float] = time.monotonic) -> None:
    """Connect out to the Pi hub, report status, carry out its restart requests.

    The helper dials the Pi (as the PC menu keys do), so neither the PC nor the
    Jetson exposes an inbound control address. Nothing queues while the Pi is
    away: reports are dropped and the next one goes out when it is back.
    """
    import zmq
    from common.zmq_keepalive import keepalive_context

    ctx = context or keepalive_context()
    sock = ctx.socket(zmq.DEALER)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.IMMEDIATE, 1)
    sock.setsockopt(zmq.SNDHWM, 4)
    sock.setsockopt_string(zmq.IDENTITY, service.policy.host)
    sock.connect(hub)
    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    next_report = 0.0

    def send(message: dict) -> None:
        try:
            sock.send_string(json.dumps(message), flags=zmq.NOBLOCK)
        except zmq.Again:
            pass

    try:
        while not stop.is_set():
            if settings is not None:
                settings.tick(engaged=False)
            now = clock()
            if now >= next_report:
                next_report = now + report_s
                try:
                    send(dict(service.status(), type="repair_status_v1"))
                except (OSError, subprocess.SubprocessError) as exc:
                    send(dict(type="repair_status_v1", ok=False, host=service.policy.host, error=str(exc)))
            if not poller.poll(200):
                continue
            try:
                request = json.loads(sock.recv())
            except ValueError:
                continue
            reply = service.handle(request)
            reply.update(type="repair_reply_v1",
                         request_id=request.get("request_id") if isinstance(request, dict) else None)
            send(reply)
            next_report = 0.0  # the next status shows the restart right away
    finally:
        sock.close(0)


def main(argv: Sequence[str] | None = None) -> int:
    from common.live_config import resident_settings, runtime_bundle
    from common.shutdown import install_signal_handlers

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    paths = [Path(args.config)]
    bundle = runtime_bundle(paths)
    config = bundle.mutable_copy()["repair"]
    service = RepairService(RepairPolicy.from_mapping(config))
    hub = str(config["hub"])
    if args.check:
        print(json.dumps(dict(hub=hub, **bundle.provenance(), pending_config_keys=[])))
        return 0
    print(json.dumps({**bundle.provenance(), "pending_config_keys": []}, sort_keys=True))
    stop = install_signal_handlers()
    settings = resident_settings("tools.resident_repair", paths, bundle)
    log.info("repair helper for %s -> %s: restart %s", service.policy.host, hub,
             ", ".join(service.policy.restart) or "nothing")
    try:
        serve(service, hub, stop, settings=settings)
    finally:
        settings.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
