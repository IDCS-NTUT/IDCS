"""Guided panel startup check before enabling HIL (user request 2026-11-23).

The display prompts for each switch, the operator operates it, the display confirms it. While the check
runs (and until HIL is ready, at most READY_WAIT_S after the enable is sent) the display keeps the
FIRE CTRL lamp lease alive, so the lamp-powered contact is readable at every step. The check ends in
the state the HIL handback needs: E-stop released, FIRE CTRL readable OFF, manual OFF, stick centred.
Nothing here grants motion: the backend still requires its own fresh handback and, to move, the
deliberate FIRE CTRL edge. Pure logic: the display feeds `update(panel, live, now)`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

HOLD_S = 0.3          # an input must read the expected value this long to count
STEP_TIMEOUT_S = 30.0
READY_WAIT_S = 20.0
CENTRE = 0.02         # |joystick| below this on both axes


def _fire(expected):
    def test(p):
        return (p.get("inputs_valid") or {}).get("fire_control") is True \
            and (p.get("inputs") or {}).get("fire_control") is expected
    return test


def _manual(expected):
    return lambda p: p.get("manual_active") is expected


def _estop(expected):
    return lambda p: p.get("emergency") is expected


def _centred(p):
    j = p.get("joystick") or [1.0, 1.0]
    return len(j) == 2 and abs(j[0]) < CENTRE and abs(j[1]) < CENTRE


STEPS: tuple[tuple[str, Callable[[Mapping], bool]], ...] = (
    ("Press E-STOP", _estop(True)),
    ("Release E-STOP", _estop(False)),
    ("FIRE CTRL OFF", _fire(False)),
    ("FIRE CTRL ON", _fire(True)),
    ("FIRE CTRL OFF", _fire(False)),
    ("Manual ON", _manual(True)),
    ("Manual OFF", _manual(False)),
    ("Centre the joystick", _centred),
)
ESTOP_STEPS = 2  # after these, an E-stop cancels the check


@dataclass
class PanelCheck:
    mode: str
    started_s: float
    step: int = 0
    step_started_s: float = 0.0
    holding_since: float | None = None
    state: str = "running"          # running | sent | ready | failed | cancelled
    reason: str = ""
    sent_s: float | None = None
    done: list = field(default_factory=list)

    def __post_init__(self):
        self.step_started_s = self.started_s

    @property
    def running(self) -> bool:
        return self.state == "running"

    def cancel(self, reason="cancelled"):
        if self.state in ("running", "sent"):
            self.state, self.reason = "cancelled", reason

    def update(self, panel: Mapping, live: bool, now: float) -> bool:
        """Advance; True exactly once, when the enable should be sent."""
        if not self.running:
            return False
        if now - self.step_started_s > STEP_TIMEOUT_S:
            self.state, self.reason = "failed", f"no '{STEPS[self.step][0]}' within {STEP_TIMEOUT_S:.0f} s"
            return False
        if not live:
            self.holding_since = None
            return False
        if self.step >= ESTOP_STEPS and panel.get("emergency") is True:
            self.state, self.reason = "failed", "E-STOP pressed"
            return False
        if STEPS[self.step][1](panel):
            if self.holding_since is None:
                self.holding_since = now
            if now - self.holding_since >= HOLD_S:
                self.done.append(STEPS[self.step][0])
                self.step += 1; self.step_started_s = now; self.holding_since = None
                if self.step == len(STEPS):
                    self.state, self.sent_s = "sent", now
                    return True
        else:
            self.holding_since = None
        return False

    def note_hil(self, hil_state: str | None, now: float):
        if self.state == "sent":
            if hil_state in ("HIL READY", "HIL ACTIVE"):
                self.state = "ready"
            elif now - (self.sent_s or now) > READY_WAIT_S:
                self.state, self.reason = "failed", f"HIL not ready after {READY_WAIT_S:.0f} s ({hil_state})"

    def lamp_wanted(self, now: float) -> bool:
        return self.state == "running" or (self.state == "sent" and now - (self.sent_s or now) <= READY_WAIT_S)

    def lines(self) -> list[str]:
        out = [f"HIL startup check ({self.mode})"]
        for i, (label, _test) in enumerate(STEPS):
            mark = "OK " if i < self.step else (">> " if i == self.step and self.running else "   ")
            out.append(mark + label)
        out.append({"running": "Operate the switch shown", "sent": "Enabling HIL...",
                    "ready": "HIL READY", "failed": "FAILED: " + self.reason,
                    "cancelled": "Cancelled: " + self.reason}[self.state])
        return out
