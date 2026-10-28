"""Operator-facing faults: what is wrong, since when, and whether anyone saw it.

Two kinds feed one board:

- a *condition* is active while its check fails (a link silent, a recorder
  unhealthy) and recovers by itself when the check passes again;
- an *event* happened once (a host rebooted, a mode switch failed);
- an *info* record only goes to the log (a service was deliberately
  restarted): it is history, not a fault, and never lights the lamp.

A condition counts only after it has been failing for ``debounce_s``, so a
link that drops for a few hundred milliseconds is not reported.

Every new fault or event is unacknowledged until the operator acknowledges.
A recovered condition or a past event stays listed until then, so a fault
that came and went while nobody watched is still seen. After acknowledgement
a recovered fault leaves the board; an active one stays until it recovers.

``lamp()`` is what the red panel light shows:

- ``ack``: something new needs the operator (fast blink; a click acknowledges);
- ``active``: acknowledged, still present (slow blink);
- ``clear``: nothing listed (off).

Nothing here reads the system or the clock; callers pass ``now_s``
(monotonic) and ``wall_s`` (epoch, for the log and the operator's hh:mm).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

log = logging.getLogger(__name__)

SEVERITIES = ("critical", "fault", "warning")
LOG_MAX_BYTES = 1_000_000


@dataclass
class Fault:
    id: str
    text: str
    severity: str
    host: str
    event: bool
    first_s: float
    first_wall_s: float
    last_s: float
    active: bool
    acked: bool = False
    count: int = 1
    resolution: str | None = None
    hint: str | None = None

    def clock(self) -> str:
        return time.strftime("%H:%M:%S", time.localtime(self.first_wall_s))

    def state(self) -> str:
        if self.event:
            return "event"
        return "ACTIVE" if self.active else "recovered"

    def summary(self) -> str:
        repeat = f" x{self.count}" if self.count > 1 else ""
        return f"{self.text}{repeat}"

    def lines(self) -> list[str]:
        lines = [self.text,
                 f"Since     {self.clock()}  ({self.host or '-'}, {self.severity})",
                 f"State     {self.state()}{'' if self.acked else ', not acknowledged'}"]
        if self.count > 1:
            lines.append(f"Seen      {self.count} times")
        if self.hint:
            lines.append(f"Check     {self.hint}")
        if self.resolution:
            lines.append(f"Fix       {self.resolution}")
        return lines


class FaultLog:
    """Append-only JSON lines, one size-bounded backup; never raises."""

    def __init__(self, path: Path | None) -> None:
        self.path = path

    def write(self, record: dict) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists() and self.path.stat().st_size > LOG_MAX_BYTES:
                self.path.replace(self.path.with_suffix(self.path.suffix + ".1"))
            with self.path.open("a") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
        except OSError as exc:
            log.warning("fault log %s: %s", self.path, exc)

    def tail(self, count: int) -> list[dict]:
        if self.path is None:
            return []
        try:
            lines = self.path.read_text().splitlines()[-count:]
        except OSError:
            return []
        records = []
        for line in lines:
            try:
                records.append(json.loads(line))
            except ValueError:
                continue
        return records


@dataclass
class FaultBoard:
    log: FaultLog = field(default_factory=lambda: FaultLog(None))
    lamp_exclude: frozenset[str] = frozenset()  # fault ids that never light the lamp
    debounce_s: float = 0.0  # a condition must fail this long before it is raised
    _faults: dict[str, Fault] = field(default_factory=dict)
    _pending: dict[str, float] = field(default_factory=dict)  # failing, not yet for debounce_s

    def condition(self, fault_id: str, active: bool, text: str, *, now_s: float, wall_s: float,
                  severity: str = "fault", host: str = "", hint: str | None = None) -> None:
        current = self._faults.get(fault_id)
        if not active or current is not None:
            self._pending.pop(fault_id, None)
        if active:
            if current is None:
                since = self._pending.setdefault(fault_id, now_s)
                if now_s - since < self.debounce_s:
                    return
                del self._pending[fault_id]
                self._raise(Fault(fault_id, text, severity, host, False, since, wall_s - (now_s - since),
                                  now_s, True, hint=hint), wall_s)
                return
            if not current.active:  # came back before or after an acknowledgement
                current.active, current.count, current.acked = True, current.count + 1, False
                current.resolution = None
                self._record("raised", current, wall_s)
            current.last_s, current.text, current.severity, current.hint = now_s, text, severity, hint
        elif current is not None and current.active:
            current.active, current.last_s = False, now_s
            self._record("recovered", current, wall_s)
            if current.acked:
                del self._faults[fault_id]

    def event(self, fault_id: str, text: str, *, now_s: float, wall_s: float,
              severity: str = "fault", host: str = "", hint: str | None = None) -> None:
        current = self._faults.get(fault_id)
        if current is None:
            self._raise(Fault(fault_id, text, severity, host, True, now_s, wall_s, now_s, False, hint=hint), wall_s)
            return
        current.text, current.last_s, current.acked = text, now_s, False
        current.count += 1
        self._record("raised", current, wall_s)

    def info(self, fault_id: str, text: str, *, wall_s: float, host: str = "") -> None:
        """History only: logged, never listed and never on the lamp."""
        log.info("info %s: %s", fault_id, text)
        self.log.write(dict(wall_s=round(wall_s, 3), action="info", id=fault_id, text=text, host=host))

    def acknowledge(self, *, wall_s: float, source: str) -> list[Fault]:
        """Acknowledge everything; returns what was new, for automatic repair."""
        fresh = [fault for fault in self._faults.values() if not fault.acked]
        for fault in fresh:
            fault.acked = True
            self._record("acknowledged", fault, wall_s, source=source)
        for fault in [f for f in self._faults.values() if not f.active]:
            del self._faults[fault.id]
        return fresh

    def resolution(self, fault_id: str, text: str, *, wall_s: float) -> None:
        fault = self._faults.get(fault_id)
        if fault is not None:
            fault.resolution = text
        self.log.write(dict(wall_s=round(wall_s, 3), action="repair", id=fault_id, text=text))

    def faults(self) -> list[Fault]:
        return sorted(self._faults.values(),
                      key=lambda f: (f.acked, not f.active, SEVERITIES.index(f.severity), f.first_s))

    def get(self, fault_id: str) -> Fault | None:
        return self._faults.get(fault_id)

    def lamp(self) -> str:
        lit = [f for f in self._faults.values() if f.id not in self.lamp_exclude]
        if any(not f.acked for f in lit):
            return "ack"
        if any(f.active for f in lit):
            return "active"
        return "clear"

    def banner(self) -> str | None:
        faults = self.faults()
        if not faults:
            return None
        top = faults[0]
        more = f" (+{len(faults) - 1})" if len(faults) > 1 else ""
        when = f" {top.clock()[:5]}" if top.event or not top.active else ""
        prefix = "" if top.active or top.event else "WAS: "
        suffix = (" - CLICK TO ACK" if not top.acked
                  else f" - {top.resolution}" if top.resolution else "")
        return f"{prefix}{top.text}{when}{more}{suffix}"

    def ids(self) -> Iterable[str]:
        return tuple(self._faults)

    def _raise(self, fault: Fault, wall_s: float) -> None:
        self._faults[fault.id] = fault
        self._record("raised", fault, wall_s)

    def _record(self, action: str, fault: Fault, wall_s: float, **extra) -> None:
        level = logging.WARNING if action == "raised" else logging.INFO
        log.log(level, "fault %s %s: %s", action, fault.id, fault.text)
        self.log.write(dict(wall_s=round(wall_s, 3), action=action, id=fault.id, text=fault.text,
                            severity=fault.severity, host=fault.host, event=fault.event,
                            count=fault.count, **extra))
