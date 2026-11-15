"""PC operator panel window: switches, fire, E-stop and joystick for the Pi panel.

The window only *requests* panel state; ``rpi.remote_panel`` on the Pi decides
whether it counts (PC control on, PC fresh, backend not real, no live motor
feedback). The PC E-stop always counts. Lamps and "Pi:" values are the Pi
panel's actual merged state, published with the menu view.

Control is a handoff (see ``rpi.remote_panel``): while PC CONTROL is off the
window's switches follow the Pi's values, so turning it on takes over without
a jump; after giving control back, the Pi lists the physical switches that
must be set to match.

Mouse: click switches, hold FIRE, drag the joystick. Keys (any IDCS window):
F1 fire control (automatic tracking gate today), F2 manual, F3 safety, F4 PC control, F12 E-stop,
F fire (held), W/A/S/D joystick (held).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from rpi.remote_panel import PanelInput

NAME = "Panel"
WIDTH, HEIGHT = 560, 612
HOLD_S = 0.25        # a key press holds fire / a stick direction this long (auto-repeat extends it)
TOGGLE_DEBOUNCE_S = 0.4
SEND_PERIOD_S = 0.1

F_KEYS = {65470: "F1", 65471: "F2", 65472: "F3", 65473: "F4", 65481: "F12",
          0x1000030: "F1", 0x1000031: "F2", 0x1000032: "F3", 0x1000033: "F4", 0x100003B: "F12"}
TOGGLE_KEYS = {"F1": "auto", "F2": "manual", "F3": "safety", "F4": "control", "F12": "estop"}
STICK_KEYS = {ord("w"): (0, 1), ord("s"): (0, -1), ord("a"): (-1, 0), ord("d"): (1, 0),
              ord("W"): (0, 1), ord("S"): (0, -1), ord("A"): (-1, 0), ord("D"): (1, 0)}
FIRE_KEYS = (ord("f"), ord("F"))
FOLLOWED = ("manual", "auto", "safety")


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def contains(self, x: int, y: int) -> bool:
        return self.x <= x < self.x + self.w and self.y <= y < self.y + self.h


SWITCHES = {  # name -> (label, key, rect)
    "control": ("PC CONTROL", "F4", Rect(16, 418, 236, 52)),
    "auto": ("FIRE CONTROL", "F1", Rect(16, 118, 150, 52)),
    "manual": ("MANUAL", "F2", Rect(174, 118, 104, 52)),
    "safety": ("SAFETY", "F3", Rect(16, 186, 150, 52)),
}
FIRE = Rect(174, 186, 104, 52)
ESTOP = Rect(300, 126, 244, 70)
STICK_CENTER, STICK_RADIUS = (422, 280), 68


class PanelModel:
    """Requested PC panel state; no drawing, no sockets (testable)."""

    def __init__(self) -> None:
        self.switches = dict(control=False, estop=False, manual=False, auto=False, safety=False)
        self._toggled_s: dict[str, float] = {}
        self._fire_until = -math.inf
        self._fire_held = False
        self._stick_until: dict[tuple[int, int], float] = {}
        self._drag: tuple[float, float] | None = None
        self._last_sent = -math.inf

    def follow(self, feedback: dict | None) -> None:
        """While PC CONTROL is off, mirror the Pi's switches so taking control is bumpless."""
        if feedback is not None and not self.switches["control"]:
            for name in FOLLOWED:
                self.switches[name] = bool(feedback.get(name))

    def toggle(self, name: str, now_s: float) -> bool:
        if name in FOLLOWED and not self.switches["control"]:
            return False  # following the Pi until PC CONTROL is on
        if now_s - self._toggled_s.get(name, -math.inf) < TOGGLE_DEBOUNCE_S:
            return False  # key auto-repeat must not flip a switch back
        self._toggled_s[name] = now_s
        self.switches[name] = not self.switches[name]
        return True

    def key(self, code: int, now_s: float) -> bool:
        """Handle a cv2.waitKeyEx code; True if it was a panel key."""
        if code in F_KEYS:
            self.toggle(TOGGLE_KEYS[F_KEYS[code]], now_s)
            return True
        if code in STICK_KEYS:
            self._stick_until[STICK_KEYS[code]] = now_s + HOLD_S
            return True
        if code in FIRE_KEYS:
            self._fire_until = now_s + HOLD_S
            return True
        return False

    def mouse(self, event: str, x: int, y: int, now_s: float) -> None:
        """event: 'down', 'move' (button held) or 'up'."""
        if event == "down":
            for name, (_label, _key, rect) in SWITCHES.items():
                if rect.contains(x, y):
                    self.toggle(name, now_s)
                    return
            if ESTOP.contains(x, y):
                self.toggle("estop", now_s)
            elif FIRE.contains(x, y):
                self._fire_held = True
            elif math.dist((x, y), STICK_CENTER) <= STICK_RADIUS:
                self._drag = self._stick_at(x, y)
        elif event == "move" and self._drag is not None:
            self._drag = self._stick_at(x, y)
        elif event == "up":
            self._fire_held, self._drag = False, None

    @staticmethod
    def _stick_at(x: int, y: int) -> tuple[float, float]:
        dx, dy = (x - STICK_CENTER[0]) / STICK_RADIUS, (STICK_CENTER[1] - y) / STICK_RADIUS
        scale = max(1.0, math.hypot(dx, dy))
        return dx / scale, dy / scale

    def joystick(self, now_s: float) -> tuple[float, float]:
        if self._drag is not None:
            return self._drag
        x = max(-1, min(1, sum(d[0] for d, until in self._stick_until.items() if now_s < until)))
        y = max(-1, min(1, sum(d[1] for d, until in self._stick_until.items() if now_s < until)))
        scale = max(1.0, math.hypot(x, y))  # diagonal keys stay inside the stick's circle
        return x / scale, y / scale

    def fire(self, now_s: float) -> bool:
        return self._fire_held or now_s < self._fire_until

    def state(self, now_s: float) -> PanelInput:
        return PanelInput(**self.switches, fire=self.fire(now_s), joystick=self.joystick(now_s))

    def due(self, now_s: float, previous: PanelInput | None) -> bool:
        """Send at 10 Hz, and at once on any change."""
        if now_s - self._last_sent >= SEND_PERIOD_S or self.state(now_s) != previous:
            self._last_sent = now_s
            return True
        return False


def render(model: PanelModel, feedback: dict | None, now_s: float, *, link_ok: bool) -> np.ndarray:
    """The panel picture (BGR). feedback: the Pi panel state (menu view ``panel``)."""
    import cv2
    from common import ui_style as style
    from pc.ui_text import text

    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    image[:] = style.bgr(style.PANEL)
    green, amber, red = style.bgr(style.GREEN), style.bgr(style.AMBER), style.bgr(style.RED)
    white, dim, gray = style.bgr(style.WHITE), style.bgr(style.DIM), style.bgr(style.GRAY)
    remote = (feedback or {}).get("remote") or {}

    text(image, "CONTROL PANEL", (16, 26), white, size=17, bold=True)
    if not link_ok or feedback is None:
        status, colour = "Pi panel not reachable", red
    elif remote.get("in_control"):
        status, colour = "IN CONTROL", green
    elif not model.switches["control"]:
        status, colour = "following the Pi panel", dim
    else:
        status, colour = "not in control: " + str(remote.get("reason") or "?"), amber
    text(image, status, (16, 495), colour, size=13, max_width=WIDTH - 32)

    def pi_value(name: str) -> str:
        return "Pi: ?" if feedback is None else ("Pi: on" if feedback.get(name) else "Pi: off")

    for name, (label, key, rect) in SWITCHES.items():
        on = model.switches[name]
        cv2.rectangle(image, (rect.x, rect.y), (rect.x + rect.w, rect.y + rect.h),
                      (40, 110, 40) if on else (45, 45, 50), -1)
        cv2.rectangle(image, (rect.x, rect.y), (rect.x + rect.w, rect.y + rect.h), green if on else gray, 1)
        text(image, f"{label} [{key}]", (rect.x + 6, rect.y + 18), white, size=11, max_width=rect.w - 8)
        detail = "ON" if on else "OFF"
        if name != "control":
            detail += "   " + pi_value(name)
        text(image, detail, (rect.x + 6, rect.y + 40), white if on else dim, size=11, max_width=rect.w - 8)

    firing = model.fire(now_s)
    cv2.rectangle(image, (FIRE.x, FIRE.y), (FIRE.x + FIRE.w, FIRE.y + FIRE.h), red if firing else (45, 45, 50), -1)
    cv2.rectangle(image, (FIRE.x, FIRE.y), (FIRE.x + FIRE.w, FIRE.y + FIRE.h), red, 1)
    text(image, "FIRE [F] hold", (FIRE.x + 6, FIRE.y + 18), white, size=11)
    text(image, pi_value("fire"), (FIRE.x + 6, FIRE.y + 40), dim, size=11)

    estop = model.switches["estop"]
    cv2.rectangle(image, (ESTOP.x, ESTOP.y), (ESTOP.x + ESTOP.w, ESTOP.y + ESTOP.h),
                  red if estop else (30, 30, 90), -1)
    text(image, "E-STOP [F12]", (ESTOP.x + 10, ESTOP.y + 26), white, size=17, bold=True)
    text(image, ("PRESSED - click to release" if estop else "click to stop")
         + ("" if feedback is None else ("   Pi: STOPPED" if feedback.get("estop") else "   Pi: clear")),
         (ESTOP.x + 10, ESTOP.y + 52), white, size=11, max_width=ESTOP.w - 16)

    cx, cy = STICK_CENTER
    cv2.circle(image, (cx, cy), STICK_RADIUS, gray, 1, cv2.LINE_AA)
    cv2.line(image, (cx - STICK_RADIUS, cy), (cx + STICK_RADIUS, cy), (60, 60, 66), 1)
    cv2.line(image, (cx, cy - STICK_RADIUS), (cx, cy + STICK_RADIUS), (60, 60, 66), 1)
    jx, jy = model.joystick(now_s)
    cv2.circle(image, (int(cx + jx * STICK_RADIUS), int(cy - jy * STICK_RADIUS)), 14, white, -1, cv2.LINE_AA)
    text(image, "JOYSTICK [W A S D]", (cx - 70, cy + STICK_RADIUS + 22), dim, size=11)

    lamps = (feedback or {}).get("lamps") or {}
    for index, (label, on, colour) in enumerate((
            ("FIRE CONTROL", lamps.get("fire_control_lamp"), green),
            ("SAFETY", lamps.get("safety_lamp"), green),
            ("GREEN", lamps.get("green_light"), green),
            ("YELLOW", lamps.get("yellow_light"), amber),
            ("RED", lamps.get("red_light"), red))):
        x = 54 + index * 104
        cv2.circle(image, (x, 72), 13, colour if on else (50, 50, 55), -1, cv2.LINE_AA)
        cv2.circle(image, (x, 72), 13, gray, 1, cv2.LINE_AA)
        if on is None:text(image, "?", (x-4,78), white, size=12)
        text(image, label, (x - 46, 104), dim, size=10, max_width=96)

    mode = "--" if feedback is None else str(feedback.get("mode") or "?")
    text(image, "Pi panel: " + mode, (300, 446), white, size=13, bold=True)
    pending = remote.get("pending") or []
    if pending:
        text(image, "Panel take back: " + ", ".join(map(str, pending)), (16, 518), amber, size=11,
             max_width=WIDTH - 32)
    else:
        text(image, "SIM panel requests; no real motors. E-STOP always counts.", (16, 518), dim, size=11)
    cv2.line(image, (16,386), (WIDTH-16,386), gray, 1)
    text(image, "PC ONLY - control handoff and status", (16,407), white, size=13, bold=True)
    text(image, "YELLOW: motor feedback; RED: fault / E-stop", (16,550), dim, size=11)
    text(image, "FIRE CONTROL gates auto tracking today.", (16,572), dim, size=11)
    text(image, "Manual movement remains independent.", (16,594), dim, size=11)
    return image
