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
F1 FIRE CTRL (all movement), F2 joystick click / manual, F3 SAFETY, F4 PC control, F12 E-stop,
F fire (held), W/A/S/D joystick (held).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from rpi.remote_panel import PanelInput

NAME = "Panel"
WIDTH, HEIGHT = 680, 620
HOLD_S = 0.25        # a key press holds fire / a stick direction this long (auto-repeat extends it)
TOGGLE_DEBOUNCE_S = 0.4
SEND_PERIOD_S = 0.05  # 20 Hz: the Pi drops PC control after 0.2 s of silence (rpi/remote_panel.STALE_S)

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


# Physical layout supplied by the user: two illuminated switches at top-left,
# emergency at top-middle, three status lights at top-right, fire below-left,
# joystick below-right. PC CONTROL has no physical counterpart.
SWITCHES = {
    "safety": ("SAFETY", "F3", Rect(16, 54, 116, 78)),
    "auto": ("FIRE CTRL", "F1", Rect(144, 54, 116, 78)),
    "control": ("PC CONTROL", "F4", Rect(16, 474, 236, 52)),
}
FIRE = Rect(40, 216, 212, 120)
ESTOP = Rect(282, 54, 176, 78)
STICK_CENTER, STICK_RADIUS = (510, 274), 80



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
        """event: 'down', 'move' (button held), 'up', or 'press' (joystick click)."""
        if event == "press" and math.dist((x, y), STICK_CENTER) <= STICK_RADIUS:
            self.toggle("manual", now_s)  # joystick click (F2), no extra panel switch
        elif event == "down":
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
    """Physical panel replica plus a separate PC-only area; requests are not proof.

    GREEN is GPIO-runtime running, YELLOW is commanded motor-feedback indication
    (including quiet suppression), RED is E-stop/fault output. Lamp values are
    the Pi owner's last GPIO commands, not electrical readback. Unknown stays ?.
    """
    import cv2
    from common import ui_style as style
    from pc.ui_text import text

    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    image[:] = style.bgr(style.PANEL)
    green, amber, red = style.bgr(style.GREEN), style.bgr(style.AMBER), style.bgr(style.RED)
    white, dim, gray = style.bgr(style.WHITE), style.bgr(style.DIM), style.bgr(style.GRAY)
    remote = (feedback or {}).get("remote") or {}
    lamps = (feedback or {}).get("lamps") or {}
    text(image, "CONTROL PANEL", (16, 26), white, size=17, bold=True)

    def lamp(x, y, value, colour, radius=11):
        cv2.circle(image, (x,y), radius, colour if value is True else (50,50,55), -1, cv2.LINE_AA)
        cv2.circle(image, (x,y), radius, gray, 1, cv2.LINE_AA)
        if value is None:text(image, "?", (x-4,y+5), white, size=12)

    def pi_value(name):
        validity = (feedback or {}).get('validity') or {}
        if feedback is None or validity.get(name) is not True:return "Pi: ?"
        return "Pi: on" if feedback.get(name) else "Pi: off"

    for name in ('safety','auto'):
        label,key,rect=SWITCHES[name]
        requested=model.switches[name]
        cv2.rectangle(image,(rect.x,rect.y),(rect.x+rect.w,rect.y+rect.h),
                      (65,55,35) if requested else (45,45,50),-1)
        cv2.rectangle(image,(rect.x,rect.y),(rect.x+rect.w,rect.y+rect.h),gray,1)
        lamp(rect.x+20,rect.y+18,lamps.get('safety_lamp' if name=='safety' else 'fire_control_lamp'),green,9)
        text(image,'['+key+']',(rect.x+76,rect.y+22),dim,size=10)
        text(image,label,(rect.x+5,rect.y+46),white,size=13,bold=True,max_width=rect.w-10)
        text(image,('PC ON' if requested else 'PC OFF')+'  '+pi_value(name),
             (rect.x+5,rect.y+67),dim,size=9,max_width=rect.w-10)

    estop=model.switches['estop']
    cv2.rectangle(image,(ESTOP.x,ESTOP.y),(ESTOP.x+ESTOP.w,ESTOP.y+ESTOP.h),
                  red if estop else (30,30,90),-1)
    text(image,'EMERGENCY',(ESTOP.x+10,ESTOP.y+24),white,size=17,bold=True)
    text(image,'[F12] '+('release' if estop else 'press to stop'),(ESTOP.x+10,ESTOP.y+46),white,size=11)
    text(image,'Pi: ?' if feedback is None or ((feedback.get('validity') or {}).get('estop') is not True)
         else 'Pi: STOPPED' if feedback.get('estop') else 'Pi: clear',
         (ESTOP.x+10,ESTOP.y+67),white,size=11)
    for x,label,key,colour in ((505,'GREEN','green_light',green),(566,'YELLOW','yellow_light',amber),
                               (627,'RED','red_light',red)):
        lamp(x,82,lamps.get(key),colour,13)
        text(image,label,(x-25,116),dim,size=10,max_width=56)

    firing=model.fire(now_s)
    cv2.rectangle(image,(FIRE.x,FIRE.y),(FIRE.x+FIRE.w,FIRE.y+FIRE.h),red if firing else (45,45,50),-1)
    cv2.rectangle(image,(FIRE.x,FIRE.y),(FIRE.x+FIRE.w,FIRE.y+FIRE.h),gray,1)
    text(image,'FIRE',(FIRE.x+65,FIRE.y+38),white,size=24,bold=True)
    text(image,'hold [F]',(FIRE.x+68,FIRE.y+66),dim,size=13)
    text(image,pi_value('fire'),(FIRE.x+65,FIRE.y+95),dim,size=12)

    cx,cy=STICK_CENTER
    cv2.circle(image,(cx,cy),STICK_RADIUS,gray,1,cv2.LINE_AA)
    cv2.line(image,(cx-STICK_RADIUS,cy),(cx+STICK_RADIUS,cy),(60,60,66),1)
    cv2.line(image,(cx,cy-STICK_RADIUS),(cx,cy+STICK_RADIUS),(60,60,66),1)
    jx,jy=model.joystick(now_s)
    cv2.circle(image,(int(cx+jx*STICK_RADIUS),int(cy-jy*STICK_RADIUS)),14,white,-1,cv2.LINE_AA)
    text(image,'JOYSTICK [W A S D]',(cx-85,cy+STICK_RADIUS+28),dim,size=13)
    text(image,'click [F2 / right mouse]: '+('MANUAL' if model.switches['manual'] else 'AUTO'),
         (cx-120,cy+STICK_RADIUS+52),dim,size=11,max_width=240)

    cv2.line(image,(16,435),(WIDTH-16,435),gray,1)
    text(image,'PC ONLY - control handoff and status',(16,458),white,size=13,bold=True)
    label,key,rect=SWITCHES['control'];requested=model.switches['control']
    cv2.rectangle(image,(rect.x,rect.y),(rect.x+rect.w,rect.y+rect.h),(40,110,40) if requested else (45,45,50),-1)
    text(image,label+' ['+key+']',(rect.x+6,rect.y+20),white,size=13)
    text(image,'ON' if requested else 'OFF',(rect.x+6,rect.y+43),white,size=12)
    if not link_ok or feedback is None:status,colour='Pi panel not reachable',red
    elif remote.get('in_control'):status,colour='IN CONTROL',green
    elif not requested:status,colour='following the Pi panel',dim
    else:status,colour='not in control: '+str(remote.get('reason') or '?'),amber
    text(image,status,(270,495),colour,size=13,max_width=WIDTH-286)
    text(image,'Pi panel: '+('--' if feedback is None else str(feedback.get('mode') or '?')),
         (270,520),white,size=13,bold=True)
    pending=remote.get('pending') or []
    text(image,'Panel take back: '+', '.join(map(str,pending)) if pending else
         'PC control requests count only without real motors. E-stop always counts.',
         (16,551),amber if pending else dim,size=11,max_width=WIDTH-32)
    text(image,'FIRE CTRL OFF / unreadable: no movement, including manual.',(16,576),dim,size=11)
    text(image,'GREEN: panel running   YELLOW: motor feedback   RED: fault / emergency',
         (16,601),dim,size=11,max_width=WIDTH-32)
    return image
