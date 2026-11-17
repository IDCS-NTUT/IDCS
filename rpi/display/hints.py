"""What each input does right now, in the words of the screen it is shown on.

The Pi screen names the panel (joystick, switches); the PC window names its
keys. Both read the same ``HintContext``, which the display builds from the
panel state, the open menu and the ROI editor and publishes with the menu
view, so the two screens never disagree about what an input does.

Status hints (``lines``) are one or two dim lines above the bottom bar while
no menu is open; an open menu draws its own footer (``menu_footer``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from rpi.display.menu import MenuView

VOCABULARIES = ("panel", "keys")
ROI_STATES = ("move", "size", "pending", "tracking", "waiting_manual", "waiting_off", "waiting_contact")


@dataclass(frozen=True)
class HintContext:
    panel: bool = False  # panel state is live
    estop: bool = False  # any E-stop (physical or PC)
    pc_estop: bool = False  # the PC panel's E-stop
    manual: bool = False  # GPIO5 manual choice; FIRE CTRL must also permit movement
    fire_control: bool | None = None
    pc_control: bool = False  # the PC panel window's switches and stick count
    roi: str | None = None  # ROI target box, one of ROI_STATES
    menu_open: bool = False
    locked: bool = False  # a release is installing; the banner says so

    def as_message(self) -> dict:
        return asdict(self)


def context(panel: Mapping | None, *, menu_open: bool, roi: str | None = None,
            locked: bool = False) -> HintContext:
    """From the display's PanelState (None: no live panel)."""
    if panel is None:
        return HintContext(menu_open=menu_open, roi=roi, locked=locked)
    remote = panel.get("remote_panel") or {}
    return HintContext(panel=True, estop=panel.get("emergency") is True,
                       pc_estop=panel.get("emergency") is True and remote.get("estop") is True,
                       manual=panel.get("manual_active") is True, pc_control=remote.get("in_control") is True,
                       fire_control=(panel.get("control_cmd_enabled") is True
                           and (panel.get("inputs_valid") or {}).get("fire_control") is not False),
                       roi=roi, menu_open=menu_open, locked=locked)


def parse_context(value: Any) -> HintContext | None:
    """Validate a published context (raises ValueError); None when absent."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("menu view hints invalid")
    flags = ("panel", "estop", "pc_estop", "manual", "pc_control", "menu_open", "locked")
    if not all(type(value.get(name, False)) is bool for name in flags):
        raise ValueError("menu view hint flags invalid")
    roi = value.get("roi")
    if roi is not None and roi not in ROI_STATES:
        raise ValueError("menu view hint roi invalid")
    if value.get("fire_control") is not None and type(value["fire_control"]) is not bool:
        raise ValueError("menu view FIRE CTRL permission invalid")
    return HintContext(**{name: value.get(name, False) for name in flags}, roi=roi,fire_control=value.get("fire_control"))


def lines(hint: HintContext | None, vocabulary: str) -> list[str]:
    """Status hints while no menu is open (at most two lines)."""
    keys = vocabulary == "keys"
    if hint is None:  # an older display: only what the PC keys always do
        return ["M: menu   Left: pick target   K: acknowledge"] if keys else []
    if hint.locked or hint.menu_open:
        return []
    if not hint.panel:
        return ["M: menu   K: acknowledge"] if keys else []
    if hint.estop:
        if hint.pc_estop:
            first = "PC E-STOP: F12 releases it" if keys else "PC E-STOP: release it on the PC panel"
        else:
            first = ("E-STOP at the panel: release the button there" if keys
                     else "E-STOP: release the E-stop button to move again")
        return [first, "M: menu (the joystick does not move it)" if keys
                else "The joystick does not move the menu during E-stop"]
    # PC switch and stick keys count only while the PC panel is in control;
    # otherwise the PC names the panel's own switches.
    pc = keys and hint.pc_control
    auto = "F1 (FIRE CTRL)" if pc else "FIRE CTRL switch"
    manual = "F2" if pc else "MANUAL"
    stick = "W A S D" if pc else "Joystick"
    if hint.roi in ("waiting_manual", "waiting_off", "waiting_contact"):
        first = {"waiting_manual": "Manual ON to move",
                 "waiting_off": "FIRE CTRL OFF to move",
                 "waiting_contact": "FIRE CTRL unreadable (lamp off)"}[hint.roi]
        return [first, ("M or Right: menu   Esc or Left: back" if keys
                        else "Joystick right: menu   left: back") if not hint.manual
                else f"{manual} off: menu"]
    if hint.roi in ("move", "size"):
        what = "moves" if hint.roi == "move" else "sizes"
        first = f"{stick} {what} the box"
        if keys:
            first += f"   Enter: {'size' if hint.roi == 'move' else 'move'}"
        return [first, f"{auto} ON: lock   {'Esc: cancel   ' if keys else ''}{manual} off: menu"]
    if hint.roi in ("pending", "tracking"):
        return [f"{auto} OFF: select again   {manual} off: menu"]
    if hint.manual:
        if hint.fire_control is not True:
            return ["MANUAL: FIRE CTRL off / unreadable; movement blocked",
                    "M: menu   K: acknowledge" if keys else "Turn MANUAL off to use the joystick for the menu"]
        if keys:
            return [f"MANUAL: {stick} steers   {manual} off: end manual", "M: menu   K: acknowledge"]
        return ["MANUAL: the joystick steers the camera",
                "Turn MANUAL off to use the joystick for the menu"]
    if keys:
        return ["M or Right: menu   Left: pick target   K: acknowledge"]
    return ["Joystick right: menu   left: pick target   click: acknowledge"]


def _confirm(view: MenuView) -> bool:
    labels = [row.label for row in view.rows]
    return bool(labels) and labels[0] == "Cancel" and "Confirm" in labels


def menu_footer(view: MenuView, vocabulary: str, *, text_entry: bool = False) -> str:
    """The open menu's footer line."""
    keys = vocabulary == "keys"
    if view.kind == "picker":
        return ("Up/Down: cycle   Enter: lock   Esc: cancel" if keys
                else "up/down cycle   right lock   left cancel")
    if view.kind == "info":
        return "Up/Down: scroll   Esc: back" if keys else "up/down scroll   left back"
    if _confirm(view):
        return ("Cancel is first: Down, then Enter confirms   Esc: cancel" if keys
                else "Cancel is first: down, then right confirms   left cancels")
    if text_entry and keys:
        return "Type a value or Up/Down nudge   Enter: review   Esc: cancel"
    return ("Up/Down: move   Enter: select   Esc: back   M: close" if keys
            else "up/down move   right select   left back")
