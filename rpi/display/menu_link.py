"""PC keyboard -> the Pi operator menu, and the menu's picture back to the PC.

The Pi display owns the one operator menu. The PC UI sends key names
(``menu_key_v1``); the display applies each exactly like a keyboard plugged
into the Pi, so confirm pages, gates and command authority stay on the Pi.
The display publishes what it draws (``menu_view_v1``: menu page, notice,
preview boxes) so the PC can draw the same menu over its copy of the return
video. Keys are accepted only from the configured peer addresses, in order,
once; the published view carries no authority.

The view also carries the rest of what the Pi draws (``screen``: status bar,
alerts, fire and E-stop state), what the inputs do now (``hints``,
rpi.display.hints) and the fault board's banner and red-light state
(``faults``), so the PC draws the same picture with the same code
(rpi.display.render.render), worded for its keys. The ``ack`` key (PC K)
acknowledges faults on the Pi exactly as the joystick click does.

The same socket carries the PC panel window's state (``panel_input_v1``,
rpi.remote_panel); the display gates it. The view carries the Pi panel's
actual state and lamps back for the PC panel window.
"""

from __future__ import annotations

import json
import math
import uuid
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping

import zmq

from rpi.display.hints import HintContext, parse_context
from rpi.display.menu import MenuRow, MenuView, NavEvent
from rpi.remote_panel import INPUT_TYPE, PanelInput, input_message, parse_input

KEY_TYPE = "menu_key_v1"
VIEW_TYPE = "menu_view_v1"

# Key names on the wire, and what each means on the Pi. Text keys (digits,
# '.', '-', backspace) type into the Settings value editor, as on the Pi's
# own keyboard (rpi.display.inputs.TEXT_KEYS); otherwise they navigate.
NAV_KEYS: dict[str, NavEvent] = {
    "up": NavEvent.UP, "down": NavEvent.DOWN, "left": NavEvent.LEFT, "right": NavEvent.RIGHT,
    "enter": NavEvent.SELECT, "space": NavEvent.SELECT,
    "esc": NavEvent.BACK, "backspace": NavEvent.BACK,
    "m": NavEvent.MENU, "menu": NavEvent.MENU,
}
TEXT_KEYS: dict[str, str] = {**{digit: digit for digit in "0123456789"}, ".": ".", "-": "-", "backspace": "\b"}
# Acknowledge faults (the PC's joystick click); never a menu or text key.
FAULT_ACK = "fault_ack"
ACTION_KEYS: dict[str, str] = {"ack": FAULT_ACK}
KEYS = frozenset(NAV_KEYS) | frozenset(TEXT_KEYS) | frozenset(ACTION_KEYS)
FAULT_LAMPS = ("ack", "active", "clear")

# cv2.waitKeyEx codes (Qt highgui: X11 keysyms for arrows, Qt key codes on
# other platforms, ASCII for text keys) -> key names.
CV_KEYS: dict[int, str] = {
    65361: "left", 65362: "up", 65363: "right", 65364: "down",
    0x1000012: "left", 0x1000013: "up", 0x1000014: "right", 0x1000015: "down",
    13: "enter", 10: "enter", 65293: "enter", 65421: "enter", 0x1000004: "enter", 0x1000005: "enter",
    32: "space", 27: "esc", 8: "backspace", 65288: "backspace", 0x1000003: "backspace",
    ord("m"): "m", ord("M"): "m", 65383: "menu", 0x1000055: "menu",
    ord("k"): "ack", ord("K"): "ack",
    **{ord(c): c for c in "0123456789.-"},
    **{65456 + n: str(n) for n in range(10)}, 65454: ".", 65453: "-",
}

MAX_KEY_BYTES = 512
MAX_VIEW_BYTES = 256 * 1024
MAX_ROWS = 200
MAX_LINES = 500
MAX_TEXT = 300
MAX_BOXES = 16
MAX_FIELDS = 8
MAX_ALERTS = 8


def key_event(name: str, *, text_entry: bool) -> NavEvent | str | None:
    """What a received key does on the Pi (None for an unknown name)."""
    if name in ACTION_KEYS:
        return ACTION_KEYS[name]
    if text_entry and name in TEXT_KEYS:
        return TEXT_KEYS[name]
    return NAV_KEYS.get(name)


def cv_key_name(code: int) -> str | None:
    """Key name for a cv2.waitKeyEx code, or None for keys the menu ignores."""
    return None if code is None or code < 0 else CV_KEYS.get(int(code))


PANEL_FLAGS = ("estop", "manual", "auto", "safety", "fire")
PANEL_LAMPS = ("fire_control_lamp", "safety_lamp", "green_light", "yellow_light", "red_light")


def panel_feedback(mode: str, panel: Mapping) -> dict:
    """The Pi panel's merged state (PanelState) for the PC panel window."""
    remote = panel.get("remote_panel") or {}
    lamps = panel.get("lamp_outputs") or {}
    reason = remote.get("reason")
    return dict(mode=str(mode)[:MAX_TEXT], estop=panel.get("emergency") is True,
                manual=panel.get("manual_active") is True, auto=panel.get("control_cmd_enabled") is True,
                safety=panel.get("fire_arm") is True, fire=panel.get("fire") is True,
                lamps={name: lamps.get(name) if type(lamps.get(name)) is bool else None for name in PANEL_LAMPS},
                validity={name: (panel.get('inputs_valid') or {}).get(role)
                          for name,role in dict(auto='fire_control',safety='safety',manual='control_switch',
                                                fire='fire',estop='emergency').items()},
                remote=dict(connected=remote.get("connected") is True, in_control=remote.get("in_control") is True,
                            reason=None if reason is None else str(reason)[:MAX_TEXT],
                            estop=remote.get("estop") is True,
                            pending=[str(item)[:MAX_TEXT] for item in (remote.get("pending") or [])][:8]))


def view_payload(view: MenuView | None, *, notice: str | None, boxes: Iterable[Any] = (),
                 text_entry: bool = False, panel: Mapping | None = None,
                 recording: tuple[str, str] | None = None, faults: Mapping | None = None,
                 hints: HintContext | None = None, screen: Mapping | None = None) -> dict:
    """The display's drawn menu as JSON-ready data (boxes: TargetBox-like).

    recording: the Pi's (text, level) recording indicator, drawn on the PC too.
    """
    def text(value: Any) -> str:
        return str(value)[:MAX_TEXT]

    menu = None
    if view is not None:
        menu = asdict(view)
        menu["title"] = text(view.title)
        menu["rows"] = [dict(label=text(row.label), value=None if row.value is None else text(row.value),
                             kind=text(row.kind)) for row in view.rows[:MAX_ROWS]]
        menu["lines"] = [text(line) for line in view.lines[:MAX_LINES]]
        if view.cursor is not None:
            menu["cursor"] = min(view.cursor, len(menu["rows"]) - 1) if menu["rows"] else None
        menu["scroll"] = min(max(int(view.scroll), 0), MAX_LINES)
    return dict(menu=menu, notice=None if not notice else text(notice),
                boxes=[dict(box=[float(v) for v in box.box], label=text(box.label), style=text(box.style))
                       for box in tuple(boxes)[:MAX_BOXES]],
                text_entry=bool(text_entry), panel=None if panel is None else dict(panel),
                recording=None if recording is None else dict(text=text(recording[0]), level=text(recording[1])),
                faults=None if faults is None else dict(
                    banner=None if faults.get("banner") is None else text(faults["banner"]),
                    lamp=text(faults.get("lamp")), count=int(faults.get("count", 0)),
                    unacknowledged=int(faults.get("unacknowledged", 0)),
                    maintenance=bool(faults.get("maintenance", False))),
                hints=None if hints is None else hints.as_message(),
                screen=None if screen is None else dict(
                    mode=text(screen.get("mode") or ""),
                    fields=[text(field) for field in (screen.get("fields") or ())][:MAX_FIELDS],
                    alerts=[text(alert) for alert in (screen.get("alerts") or ())][:MAX_ALERTS],
                    fire_state=None if screen.get("fire_state") is None else text(screen["fire_state"]),
                    safety_state=None if screen.get("safety_state") is None else text(screen["safety_state"])))


@dataclass(frozen=True)
class RemoteBox:
    box: tuple[float, float, float, float]
    label: str
    style: str


@dataclass(frozen=True)
class RemoteMenu:
    view: MenuView | None
    notice: str | None
    boxes: tuple[RemoteBox, ...]
    text_entry: bool
    last_key: tuple[str, int] | None
    panel: dict | None = None
    recording: tuple[str, str] | None = None   # (text, level), see DisplayStatus.recording_indicator
    faults: dict | None = None  # banner, lamp (ack|active|clear), count, unacknowledged, maintenance
    hints: HintContext | None = None  # what the inputs do now (rpi.display.hints); None from an older display
    screen: dict | None = None  # the rest of what the Pi draws: mode, fields, alerts, fire/safety state


def _text(value: Any, name: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or len(value) > MAX_TEXT:
        raise ValueError(f"menu view {name} must be text")
    return value


def _int(value: Any, name: str, low: int = 0, high: int = 10_000, *, optional: bool = False) -> int | None:
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"menu view {name} out of range")
    return value


def parse_view(message: Mapping) -> RemoteMenu:
    """Validate a published ``menu_view_v1`` message (raises ValueError)."""
    if not isinstance(message, Mapping) or message.get("type") != VIEW_TYPE:
        raise ValueError("not a menu view")
    raw = message.get("menu")
    view = None
    if raw is not None:
        if not isinstance(raw, Mapping):
            raise ValueError("menu view must be an object")
        rows, lines = raw.get("rows"), raw.get("lines")
        if not isinstance(rows, list) or len(rows) > MAX_ROWS:
            raise ValueError("menu view rows invalid")
        if not isinstance(lines, list) or len(lines) > MAX_LINES:
            raise ValueError("menu view lines invalid")
        parsed_rows = []
        for row in rows:
            if not isinstance(row, Mapping):
                raise ValueError("menu row must be an object")
            parsed_rows.append(MenuRow(_text(row.get("label"), "row label"),
                                       _text(row.get("value"), "row value", optional=True),
                                       _text(row.get("kind"), "row kind")))
        cursor = _int(raw.get("cursor"), "cursor", 0, MAX_ROWS - 1, optional=True)
        if cursor is not None and cursor >= len(parsed_rows):
            raise ValueError("menu view cursor outside rows")
        view = MenuView(title=_text(raw.get("title"), "title"), rows=tuple(parsed_rows), cursor=cursor,
                        lines=tuple(_text(line, "line") for line in lines),
                        depth=_int(raw.get("depth"), "depth", 0, 64),
                        kind=_text(raw.get("kind"), "kind"),
                        scroll=_int(raw.get("scroll"), "scroll", 0, MAX_LINES),
                        columns=_int(raw.get("columns"), "columns", 1, 4))
    boxes = message.get("boxes")
    if not isinstance(boxes, list) or len(boxes) > MAX_BOXES:
        raise ValueError("menu view boxes invalid")
    parsed_boxes = []
    for item in boxes:
        box = item.get("box") if isinstance(item, Mapping) else None
        if (not isinstance(box, list) or len(box) != 4
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box)):
            raise ValueError("menu view box invalid")
        parsed_boxes.append(RemoteBox(tuple(float(v) for v in box), _text(item.get("label"), "box label"),
                                      _text(item.get("style"), "box style")))
    last = message.get("last_key")
    last_key = None
    if last is not None:
        if not isinstance(last, Mapping):
            raise ValueError("menu view last_key invalid")
        last_key = (_text(last.get("session"), "key session"), _int(last.get("seq"), "key seq", 0, 2**62))
    text_entry = message.get("text_entry")
    if not isinstance(text_entry, bool):
        raise ValueError("menu view text_entry invalid")
    return RemoteMenu(view, _text(message.get("notice"), "notice", optional=True),
                      tuple(parsed_boxes), text_entry, last_key, _parse_panel(message.get("panel")),
                      _parse_recording(message.get("recording")), _parse_faults(message.get("faults")),
                      parse_context(message.get("hints")), _parse_screen(message.get("screen")))


def _parse_screen(value: Any) -> dict | None:
    if value is None:  # an older display
        return None
    if not isinstance(value, Mapping):
        raise ValueError("menu view screen invalid")
    fields, alerts = value.get("fields"), value.get("alerts")
    if (not isinstance(fields, list) or len(fields) > MAX_FIELDS
            or not isinstance(alerts, list) or len(alerts) > MAX_ALERTS):
        raise ValueError("menu view screen lists invalid")
    return dict(mode=_text(value.get("mode"), "screen mode"),
                fields=tuple(_text(field, "screen field") for field in fields),
                alerts=tuple(_text(alert, "screen alert") for alert in alerts),
                fire_state=_text(value.get("fire_state"), "fire state", optional=True),
                safety_state=_text(value.get("safety_state"), "safety state", optional=True))


def _parse_faults(value: Any) -> dict | None:
    if value is None:  # an older display, or no fault board
        return None
    if not isinstance(value, Mapping) or value.get("lamp") not in FAULT_LAMPS:
        raise ValueError("menu view faults invalid")
    maintenance = value.get("maintenance", False)  # absent from an older display
    if type(maintenance) is not bool:
        raise ValueError("menu view maintenance flag invalid")
    return dict(banner=_text(value.get("banner"), "fault banner", optional=True), lamp=value["lamp"],
                count=_int(value.get("count"), "fault count", 0, 1000),
                unacknowledged=_int(value.get("unacknowledged"), "unacknowledged faults", 0, 1000),
                maintenance=maintenance)


RECORDING_LEVELS = ("on", "off", "unknown", "fault")


def _parse_recording(value: Any) -> tuple[str, str] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or value.get("level") not in RECORDING_LEVELS:
        raise ValueError("menu view recording invalid")
    return _text(value.get("text"), "recording text"), value["level"]


def _parse_panel(value: Any) -> dict | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("menu view panel invalid")
    lamps, remote = value.get("lamps"), value.get("remote")
    validity=value.get('validity') or {}
    if (not isinstance(validity,Mapping) or not set(validity)<=set(PANEL_FLAGS)
            or not all(v is None or type(v) is bool for v in validity.values())):
        raise ValueError('menu view panel validity invalid')
    if (not all(isinstance(value.get(name), bool) for name in PANEL_FLAGS)
            or not isinstance(lamps, Mapping) or not {"fire_control_lamp","safety_lamp","yellow_light"} <= set(lamps)
            or not set(lamps) <= set(PANEL_LAMPS)
            or not all(v is None or type(v) is bool for v in lamps.values())
            or not isinstance(remote, Mapping)
            or not all(isinstance(remote.get(name), bool) for name in ("connected", "in_control", "estop"))
            or not isinstance(remote.get("pending"), list) or len(remote["pending"]) > 8):
        raise ValueError("menu view panel invalid")
    return dict(mode=_text(value.get("mode"), "panel mode"), **{name: value[name] for name in PANEL_FLAGS},
                validity={name:validity.get(name) for name in PANEL_FLAGS},
                lamps={name: lamps.get(name) for name in PANEL_LAMPS}, remote=dict(connected=remote["connected"], in_control=remote["in_control"],
                                               reason=_text(remote.get("reason"), "panel reason", optional=True),
                                               estop=remote["estop"],
                                               pending=[_text(item, "panel pending") for item in remote["pending"]]))


class MenuLinkServer:
    """Pi side: receives PC keys (PULL) and publishes the drawn menu (PUB)."""

    MAX_KEYS_PER_POLL = 32
    MAX_SESSIONS = 8

    def __init__(self, ctx: zmq.Context, keys_bind: str, view_bind: str, peers: Iterable[str],
                 *, heartbeat_s: float = 0.5) -> None:
        self.peers = frozenset(str(peer) for peer in peers)
        if not self.peers:
            raise ValueError("menu link needs at least one allowed key peer")
        self.heartbeat_s = heartbeat_s
        self.keys = ctx.socket(zmq.PULL)
        self.keys.setsockopt(zmq.LINGER, 0)
        self.keys.setsockopt(zmq.RCVHWM, 64)
        self.keys.setsockopt(zmq.MAXMSGSIZE, MAX_KEY_BYTES)
        self.view = ctx.socket(zmq.PUB)
        self.view.setsockopt(zmq.LINGER, 0)
        self.view.setsockopt(zmq.SNDHWM, 4)
        self.view.setsockopt(zmq.CONFLATE, 1)
        try:
            self.keys.bind(keys_bind)
            self.view.bind(view_bind)
        except zmq.ZMQError:
            self.close()
            raise
        self._sessions: OrderedDict[str, int] = OrderedDict()
        self._panel_sessions: OrderedDict[str, int] = OrderedDict()
        self.panel_input: PanelInput | None = None
        self.panel_received_s: float | None = None
        self.panel_accepted = 0
        self.last_key: tuple[str, int] | None = None
        self.accepted = 0
        self.refused: Counter[str] = Counter()
        self.published = 0
        self._sent: dict | None = None
        self._sent_s = -math.inf

    def poll(self, *, text_entry: bool, now_s: float | None = None) -> list[NavEvent | str]:
        """Menu events, in order; the latest PC panel state is kept in ``panel_input``."""
        events: list[NavEvent | str] = []
        for _ in range(self.MAX_KEYS_PER_POLL):
            try:
                frame = self.keys.recv(zmq.NOBLOCK, copy=False)
            except zmq.Again:
                break
            name, reason = self._check(frame, now_s)
            if reason is not None:
                self.refused[reason] += 1
                continue
            if name is None:
                continue
            event = key_event(name, text_entry=text_entry)
            if event is not None:
                events.append(event)
        return events

    @staticmethod
    def _sequenced(sessions: OrderedDict[str, int], message: Mapping, limit: int) -> str | None:
        session, seq = message.get("session"), message.get("seq")
        if (not isinstance(session, str) or not 0 < len(session) <= 64
                or isinstance(seq, bool) or not isinstance(seq, int) or not 0 < seq < 2**62):
            return "malformed"
        previous = sessions.get(session)
        if previous is not None and seq <= previous:
            return "replay"
        sessions[session] = seq
        sessions.move_to_end(session)
        while len(sessions) > limit:
            sessions.popitem(last=False)
        return None

    def _check(self, frame: zmq.Frame, now_s: float | None = None) -> tuple[str | None, str | None]:
        try:
            peer = frame.get("Peer-Address")
        except (zmq.ZMQError, AttributeError, KeyError):
            peer = None
        if peer not in self.peers:
            return None, "peer"
        try:
            message = json.loads(bytes(frame.buffer))
        except (ValueError, UnicodeDecodeError):
            return None, "malformed"
        if isinstance(message, dict) and message.get("type") == INPUT_TYPE:
            try:
                state = parse_input(message)
            except ValueError:
                return None, "malformed"
            reason = self._sequenced(self._panel_sessions, message, self.MAX_SESSIONS)
            if reason is not None:
                return None, "panel " + reason
            if now_s is not None:
                self.panel_input, self.panel_received_s = state, now_s
                self.panel_accepted += 1
            return None, None
        if not isinstance(message, dict) or message.get("type") != KEY_TYPE:
            return None, "malformed"
        name = message.get("key")
        if not isinstance(message.get("session"), str) or name is None:
            return None, "malformed"
        if name not in KEYS:
            return None, "unknown key"
        reason = self._sequenced(self._sessions, message, self.MAX_SESSIONS)
        if reason is not None:
            return None, reason
        self.last_key = (message["session"], message["seq"])
        self.accepted += 1
        return name, None

    def publish(self, payload: dict, now_s: float) -> bool:
        """Send on change, and every ``heartbeat_s`` so the PC sees the link alive."""
        message = dict(payload, type=VIEW_TYPE,
                       last_key=None if self.last_key is None else dict(session=self.last_key[0], seq=self.last_key[1]))
        if message == self._sent and now_s - self._sent_s < self.heartbeat_s:
            return False
        try:
            self.view.send(json.dumps(message, separators=(",", ":")).encode(), zmq.NOBLOCK)
        except zmq.Again:
            return False
        self._sent, self._sent_s = message, now_s
        self.published += 1
        return True

    def stats(self) -> dict:
        return dict(accepted=self.accepted, refused=dict(self.refused), published=self.published,
                    peers=sorted(self.peers), panel_accepted=self.panel_accepted)

    def close(self) -> None:
        self.keys.close(0)
        self.view.close(0)


class MenuLinkClient:
    """PC side: sends key names (PUSH) and keeps the latest menu view (SUB)."""

    def __init__(self, ctx: zmq.Context, keys_endpoint: str, view_endpoint: str,
                 *, stale_s: float = 1.5, ack_s: float = 1.0) -> None:
        self.session = uuid.uuid4().hex
        self.seq = 0
        self.stale_s, self.ack_s = stale_s, ack_s
        self.keys = ctx.socket(zmq.PUSH)
        self.keys.setsockopt(zmq.LINGER, 0)
        self.keys.setsockopt(zmq.SNDHWM, 16)
        self.keys.setsockopt(zmq.IMMEDIATE, 1)  # no key burst replayed on reconnect
        self.keys.connect(keys_endpoint)
        self.view = ctx.socket(zmq.SUB)
        self.view.setsockopt(zmq.LINGER, 0)
        self.view.setsockopt(zmq.CONFLATE, 1)
        self.view.setsockopt(zmq.MAXMSGSIZE, MAX_VIEW_BYTES)
        self.view.setsockopt_string(zmq.SUBSCRIBE, "")
        self.view.connect(view_endpoint)
        self.current: RemoteMenu | None = None
        self.received_s: float | None = None
        self.panel_session = uuid.uuid4().hex
        self.panel_seq = 0
        self.panel_sent = 0
        self.sent = 0
        self.dropped = 0
        self.invalid = 0
        self._pressed_s: float | None = None

    def send(self, name: str, now_s: float) -> bool:
        if name not in KEYS:
            return False
        self._pressed_s = now_s
        self.seq += 1
        message = dict(type=KEY_TYPE, session=self.session, seq=self.seq, key=name)
        try:
            self.keys.send(json.dumps(message).encode(), zmq.NOBLOCK)
        except zmq.Again:
            self.dropped += 1
            return False
        self.sent += 1
        return True

    def send_panel(self, state: PanelInput) -> bool:
        """Whole PC panel state; sent periodically, so a dropped sample is harmless."""
        self.panel_seq += 1
        try:
            self.keys.send(json.dumps(input_message(self.panel_session, self.panel_seq, state)).encode(), zmq.NOBLOCK)
        except zmq.Again:
            return False
        self.panel_sent += 1
        return True

    def poll(self, now_s: float) -> None:
        while True:
            try:
                raw = self.view.recv(zmq.NOBLOCK)
            except zmq.Again:
                return
            try:
                self.current = parse_view(json.loads(raw))
            except (ValueError, TypeError, UnicodeDecodeError):
                self.invalid += 1
                continue
            self.received_s = now_s

    def visible(self, now_s: float) -> RemoteMenu | None:
        """The Pi's menu while its publication is fresh; None otherwise."""
        if self.received_s is None or now_s - self.received_s > self.stale_s:
            return None
        return self.current

    def warning(self, now_s: float) -> str | None:
        """Shown only after a key press, so an idle PC never nags."""
        if self._pressed_s is None or now_s - self._pressed_s > 5.0:
            return None
        if self.visible(now_s) is None:
            return "MENU: PANEL DISPLAY NOT REACHABLE"
        acked = self.current.last_key
        if (now_s - self._pressed_s > self.ack_s and self.sent
                and (acked is None or acked[0] != self.session or acked[1] < self.seq)):
            return "MENU: PANEL REFUSED PC KEYS"
        return None

    def stats(self) -> dict:
        return dict(session=self.session, sent=self.sent, dropped=self.dropped, invalid=self.invalid,
                    view_fresh=self.received_s is not None, panel_sent=self.panel_sent)

    def close(self) -> None:
        self.keys.close(0)
        self.view.close(0)


def blend_overlay(frame, images) -> None:
    """Alpha-blend premultiplied BGRA rectangles (rpi.display.render) onto a BGR frame."""
    import numpy as np

    frame_h, frame_w = frame.shape[:2]
    for image in images:
        w = min(image.width, frame_w - image.x)
        h = min(image.height, frame_h - image.y)
        if w <= 0 or h <= 0 or image.x < 0 or image.y < 0:
            continue
        pixels = np.frombuffer(image.data, np.uint8).reshape(image.height, image.stride)
        bgra = pixels[:h, :w * 4].reshape(h, w, 4).astype(np.uint16)
        region = frame[image.y:image.y + h, image.x:image.x + w]
        alpha = bgra[..., 3:4]
        region[:] = ((region.astype(np.uint16) * (255 - alpha) + 127) // 255 + bgra[..., :3]).clip(0, 255).astype(np.uint8)
