"""PC operator panel -> the Pi panel runtime; a peer and backup of the physical panel, real motors included.

The PC UI's panel window sends its whole state (``panel_input_v1``) over the
menu key link. The Pi display, which holds the coordinator's applied state,
gates it (``gate``) and forwards ``remote_panel_v1`` on loopback to
``rpi.runtime_control``, the one owner of panel state. The runtime merges it
(``RemotePanelMerge``) so display, controller, lamps and SIM see one state.

Rules:
- The PC E-stop always counts. It latches on the Pi and clears only when a
  fresh connected PC message releases it; silence never clears it.
- The PC switches and joystick replace the physical ones only while the PC
  operator has taken control and the PC is fresh (user decision 2026-11-23: the
  panels back each other up, real motors included; unattended PC-driven bench
  tests are allowed). A silent PC (STALE_S) gives control back at once.
  Otherwise the physical panel is unchanged.
- The two panels are separate switches for the same controls, so control
  passes as a handoff, never as a jump:
  - Take: the PC gets control only when its switches equal the Pi's current
    values, FIRE is released and its stick is centred.
  - Give back (PC control off, PC silent): each
    control keeps the PC's last value until its physical switch is set to
    match. Turning FIRE CTRL, SAFETY or FIRE off counts at once; turning
    one on never does until it was first seen off. FIRE is released and the
    stick holds still until the physical stick is centred.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import time
from typing import Any, Mapping

INPUT_TYPE = "panel_input_v1"
REMOTE_TYPE = "remote_panel_v1"
STALE_S = 0.2             # PC sends at 20 Hz; four misses drop PC control (then FIRE CTRL counts as off)
STATUS_STALE_S = 5.0      # coordinator status is polled every 2 s (status._agent_recent)
SIMULATED_BACKENDS = ("disabled", "simulated")
SWITCHES = ("control", "estop", "manual", "auto", "safety", "fire")
HANDOFF = ("manual", "auto", "safety", "fire")   # each panel has its own switch for these
SAFE_OFF = ("auto", "safety", "fire")            # off is the safe position
LABELS = dict(manual="MANUAL", auto="FIRE CTRL", safety="SAFETY", fire="FIRE")


@dataclass(frozen=True)
class PanelInput:
    """One PC panel sample. joystick: yaw right / pitch up positive, in [-1, 1]."""
    control: bool = False
    estop: bool = False
    manual: bool = False
    auto: bool = False
    safety: bool = False
    fire: bool = False
    joystick: tuple[float, float] = (0.0, 0.0)


def _joystick(value: Any) -> tuple[float, float]:
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                       and -1.0 <= v <= 1.0 for v in value)):
        raise ValueError("panel joystick must be two numbers in [-1, 1]")
    return float(value[0]), float(value[1])


def _switches(message: Mapping) -> dict[str, bool]:
    values = {name: message.get(name) for name in SWITCHES}
    if not all(isinstance(value, bool) for value in values.values()):
        raise ValueError("panel switches must be booleans")
    return values


def input_message(session: str, seq: int, state: PanelInput) -> dict:
    return dict(type=INPUT_TYPE, session=session, seq=seq, control=state.control, estop=state.estop,
                manual=state.manual, auto=state.auto, safety=state.safety, fire=state.fire,
                joystick=list(state.joystick))


def parse_input(message: Mapping) -> PanelInput:
    """Validate the panel fields of a ``panel_input_v1`` message (raises ValueError)."""
    if not isinstance(message, Mapping) or message.get("type") != INPUT_TYPE:
        raise ValueError("not a panel input")
    return PanelInput(**_switches(message), joystick=_joystick(message.get("joystick")))


def gate(state: PanelInput | None, received_s: float | None, now_s: float, *,
         selection: Any, status_received_s: float | None) -> dict:
    """The display's loopback message for the runtime (no authority beyond these rules)."""
    connected = state is not None and received_s is not None and 0 <= now_s - received_s <= STALE_S
    status_fresh = status_received_s is not None and 0 <= now_s - status_received_s <= STATUS_STALE_S
    backend = getattr(selection, "backend", None) if status_fresh else None
    if not connected:
        reason = "PC panel not connected"
    elif not state.control:
        reason = "PC control off"
    elif backend is None:
        reason = "coordinator state unknown"
    else:
        reason = None  # real motors allowed (user 2026-11-23); the handoff rules below still apply
    sample = state or PanelInput()
    return dict(type=REMOTE_TYPE, mono_ns=time.monotonic_ns(), connected=connected,
                in_control=reason is None, reason=reason, backend=backend,
                # A silent PC keeps its last E-stop: only a connected release clears it.
                estop=sample.estop, manual=sample.manual, auto=sample.auto, safety=sample.safety,
                fire=sample.fire, joystick=list(sample.joystick))


@dataclass(frozen=True)
class Merged:
    manual: bool
    emergency: bool
    auto: bool
    auto_valid: bool
    safety: bool
    safety_valid: bool
    fire: bool
    joystick: tuple[float, float]    # rad/s, motion sign
    status: dict                     # PanelState.remote_panel


class RemotePanelMerge:
    """Runtime side: latest loopback message, the PC E-stop latch and the merge."""

    def __init__(self, *, stale_s: float = STALE_S) -> None:
        self.stale_ns = int(stale_s * 1e9)
        self.latest: dict | None = None
        self.estop_latched = False
        self.refused = 0
        self.granted = False                 # the PC holds control (taken by a handoff)
        self.held: dict[str, bool] = {}      # given back, physical switch not yet matched
        self.stick_held = False              # given back, physical stick not yet centred
        self.pc_last: dict[str, bool] = {}

    def observe(self, raw: bytes | str, now_ns: int) -> bool:
        try:
            message = json.loads(raw)
            if not isinstance(message, dict) or message.get("type") != REMOTE_TYPE:
                raise ValueError("not a remote panel message")
            stamp = message.get("mono_ns")
            if isinstance(stamp, bool) or not isinstance(stamp, int):
                raise ValueError("remote panel stamp missing")
            for name in ("connected", "in_control", "estop", "manual", "auto", "safety", "fire"):
                if not isinstance(message.get(name), bool):
                    raise ValueError("remote panel field must be boolean: " + name)
            _joystick(message.get("joystick"))
            if message["in_control"] and not message["connected"]:
                raise ValueError("remote panel in control without connection")
        except (ValueError, TypeError):
            self.refused += 1
            return False
        # Same host (loopback): both stamps are this Pi's monotonic clock.
        if not 0 <= now_ns - stamp <= self.stale_ns:
            self.refused += 1
            return False
        if self.latest is not None and stamp <= self.latest["mono_ns"]:
            return False
        self.latest = message
        if message["estop"]:
            self.estop_latched = True
        elif message["connected"]:
            self.estop_latched = False
        return True

    def merge(self, now_ns: int, *, manual: bool, emergency: bool, auto: bool, auto_valid: bool,
              safety: bool, safety_valid: bool, fire: bool, joystick: tuple[float, float],
              max_rate_rad_s: float, hardware_live: bool) -> Merged:
        latest = self.latest
        fresh = latest is not None and 0 <= now_ns - latest["mono_ns"] <= self.stale_ns
        reason = "PC panel not connected" if not fresh else latest["reason"]
        request = fresh and latest["in_control"]
        if self.granted and not request:
            self.granted = False
            self.held = dict(self.pc_last, fire=False)
            self.stick_held = True
        physical = dict(manual=manual, auto=auto, safety=safety, fire=fire)
        local = self._given_back(physical)
        local_stick = (0.0, 0.0) if self._stick_held(joystick) else joystick
        if request and not self.granted:
            pc = {name: latest[name] for name in HANDOFF}
            differ = [LABELS[name] for name in HANDOFF if pc[name] != local[name]]
            if differ:
                reason = "set PC " + ", ".join(differ) + " to match the panel"
            elif any(latest["joystick"]):
                reason = "centre the PC joystick"
            else:
                self.granted, self.held, self.stick_held = True, {}, False
        emergency = bool(emergency or self.estop_latched)
        status = dict(connected=bool(fresh and latest["connected"]), in_control=self.granted,
                      reason=None if self.granted else reason, estop=self.estop_latched,
                      pending=self._pending())
        if not self.granted:
            return Merged(local["manual"], emergency, local["auto"], auto_valid, local["safety"],
                          safety_valid, local["fire"], local_stick, status)
        self.pc_last = {name: latest[name] for name in HANDOFF}
        x, y = latest["joystick"]
        # While the PC holds control only its stick counts: a centred PC stick used to pass the physical stick
        # through, and the physical stick's rest point drifted overnight to ~0.1 rad/s (bench 2026-11-24).
        stick = (x * max_rate_rad_s, y * max_rate_rad_s)
        return Merged(latest["manual"], emergency, latest["auto"], True, latest["safety"], True,
                      latest["fire"], stick, status)

    def _given_back(self, physical: dict[str, bool]) -> dict[str, bool]:
        """Physical values, except controls whose switch has not yet matched the PC's last value."""
        values = dict(physical)
        for name, held in list(self.held.items()):
            value = (held and physical[name]) if name in SAFE_OFF else held
            if physical[name] == value:
                del self.held[name]     # picked up: the physical switch counts from now on
            values[name] = value
        return values

    def _stick_held(self, joystick: tuple[float, float]) -> bool:
        if self.stick_held and not any(joystick):
            self.stick_held = False
        return self.stick_held

    def _pending(self) -> list[str]:
        """What the operator must do at the physical panel to take each control back."""
        pending = []
        for name, held in self.held.items():
            if name == "fire":
                pending.append("release FIRE")
            else:   # a safe-off control is only still held while its switch is on
                pending.append(f"{LABELS[name]} {'ON' if held and name not in SAFE_OFF else 'OFF'}")
        return pending + (["centre joystick"] if self.stick_held else [])
