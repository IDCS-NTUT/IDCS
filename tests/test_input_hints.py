"""Input hints: the Pi names the panel, the PC names its keys, from one context."""
import itertools
import re
import sys
import types

import pytest

sys.modules.setdefault("smbus", types.SimpleNamespace(SMBus=object))

from rpi.display.hints import HintContext, ROI_STATES, context, lines, menu_footer, parse_context  # noqa: E402
from rpi.display.menu import MenuRow, MenuView  # noqa: E402
from tests.test_faults import Calls, agent_state, board_with, live_status  # noqa: E402

# Keyboard words never shown on the Pi screen.
KEY_WORDS = re.compile(r"\b(M|K|Enter|Esc|F\d+|W A S D|Up/Down)\b")


def every_context():
    for panel, estop, pc_estop, manual, pc_control, roi in itertools.product(
            (True, False), (True, False), (True, False), (True, False), (True, False), (None, *ROI_STATES)):
        yield HintContext(panel=panel, estop=estop, pc_estop=estop and pc_estop, manual=manual,
                          pc_control=pc_control, roi=roi)


def test_the_pi_screen_names_only_the_panel():
    for hint in every_context():
        for line in lines(hint, "panel"):
            assert not KEY_WORDS.search(line), (hint, line)
    for view in (MenuView("Menu", (MenuRow("A", None),), 0, (), 1),
                 MenuView("Sure?", (MenuRow("Cancel", None), MenuRow("Confirm", None)), 0, (), 2),
                 MenuView("Info", (), None, ("x",), 2, kind="info"),
                 MenuView("Pick", (MenuRow("t", None),), 0, (), 1, kind="picker")):
        footer = menu_footer(view, "panel", text_entry=True)
        assert not KEY_WORDS.search(footer), footer


def test_pc_switch_keys_are_named_only_while_the_pc_panel_is_in_control():
    for hint in every_context():
        text = " ".join(lines(hint, "keys"))
        if not hint.pc_control:
            assert not re.search(r"\bF[12]\b|W A S D", text), (hint, text)
    roi = HintContext(panel=True, manual=True, pc_control=True, roi="move")
    assert lines(roi, "keys") == ["W A S D moves the box   Enter: size",
                                  "F1 (FIRE CTRL) ON: lock   Esc: cancel   F2 off: menu"]
    assert lines(roi, "panel") == ["Joystick moves the box", "FIRE CTRL switch ON: lock   MANUAL off: menu"]


def test_estop_says_how_to_release_it_and_that_the_joystick_menu_is_off():
    physical = context(dict(emergency=True, remote_panel=dict(estop=False)), menu_open=False)
    assert lines(physical, "panel") == ["E-STOP: release the E-stop button to move again",
                                        "The joystick does not move the menu during E-stop"]
    assert lines(physical, "keys")[0] == "E-STOP at the panel: release the button there"
    pc = context(dict(emergency=True, remote_panel=dict(estop=True)), menu_open=False)
    assert lines(pc, "keys")[0] == "PC E-STOP: F12 releases it"
    assert lines(pc, "panel")[0] == "PC E-STOP: release it on the PC panel"


def test_idle_manual_open_menu_install_and_no_panel():
    idle = context(dict(emergency=False, manual_active=False), menu_open=False)
    assert lines(idle, "panel") == ["Joystick right: menu   left: pick target   click: acknowledge"]
    assert lines(idle, "keys") == ["M or Right: menu   Left: pick target   K: acknowledge"]
    manual = context(dict(manual_active=True), menu_open=False)
    assert lines(manual, "panel")[1] == "Turn MANUAL off to use the joystick for the menu"
    assert lines(context(dict(), menu_open=True), "panel") == []  # the menu has its own footer
    assert lines(context(dict(emergency=True), menu_open=False, locked=True), "panel") == []
    assert lines(context(None, menu_open=False), "panel") == []
    assert lines(None, "keys") == ["M: menu   Left: pick target   K: acknowledge"]  # an older display


def test_menu_footers():
    confirm = MenuView("Restart?", (MenuRow("Cancel", None), MenuRow("Confirm", None)), 0, (), 2)
    assert menu_footer(confirm, "panel") == "Cancel is first: down, then right confirms   left cancels"
    assert menu_footer(confirm, "keys").startswith("Cancel is first: Down, then Enter")
    plain = MenuView("Menu", (MenuRow("Modes", ">", "page"),), 0, (), 1)
    assert menu_footer(plain, "panel") == "up/down move   right select   left back"
    assert menu_footer(plain, "keys", text_entry=True).startswith("Type a value")
    assert menu_footer(plain, "panel", text_entry=True) == "up/down move   right select   left back"


def test_context_travels_in_the_menu_view():
    from rpi.display.menu_link import VIEW_TYPE, parse_view, view_payload
    hint = HintContext(panel=True, manual=True, pc_control=True, roi="size")
    remote = parse_view(dict(view_payload(None, notice=None, hints=hint), type=VIEW_TYPE))
    assert remote.hints == hint
    assert parse_view(dict(view_payload(None, notice=None), type=VIEW_TYPE)).hints is None
    with pytest.raises(ValueError, match="hint"):
        parse_context(dict(roi="dance"))
    with pytest.raises(ValueError, match="hint"):
        parse_context(dict(estop="yes"))


def test_banner_names_what_acknowledging_will_do(tmp_path):
    from pc.fault_banner import banner_text
    from rpi.display.faults import FaultMonitor
    monitor = FaultMonitor(board_with(), state_path=tmp_path / "m.json", repairs=Calls().repairs(), started_s=0)
    monitor.evaluate(live_status(20, agent_state(source="camera", processing="yolo")), 20, 1000)
    monitor.evaluate(live_status(50, agent_state(source="none", boot="b2", pid=3)), 50, 1030)
    banner = monitor.banner()
    assert banner.startswith("MODE LOST IN RESTART: was CAMERA/YOLO") and banner.endswith(
        " - CLICK: RESTORE"), banner
    assert banner_text(dict(banner=banner)).endswith(" - K: RESTORE")
    # No fix for an event or a recovered fault: the plain acknowledgement stays.
    plain = FaultMonitor(board_with(), repairs=Calls().repairs(), started_s=0)
    plain.board.event("jetson_restart", "JETSON REBOOTED", now_s=1, wall_s=1)
    assert plain.banner().startswith("JETSON REBOOTED") and plain.banner().endswith(" - CLICK TO ACK")
    plain.board.condition("perception", True, "NO PERCEPTION DATA", now_s=1, wall_s=1, severity="critical")
    assert plain.banner().startswith("NO PERCEPTION DATA") and plain.banner().endswith(" - CLICK: RECONNECT")


def test_hardware_mode_lost_does_not_promise_a_restore(tmp_path):
    from rpi.display.faults import FaultMonitor
    monitor = FaultMonitor(board_with(), state_path=tmp_path / "m.json", repairs=Calls().repairs(), started_s=0)
    monitor.evaluate(live_status(20, agent_state(source="camera", backend="hardware")), 20, 0)
    monitor.evaluate(live_status(21, agent_state(source="none", boot="b2", pid=3)), 21, 0)
    assert monitor.banner().endswith(" - CLICK TO ACK")


def test_display_hint_follows_the_roi_workflow():
    from types import SimpleNamespace as NS
    from rpi.operator_display import OperatorDisplay
    display = OperatorDisplay.__new__(OperatorDisplay)
    display.visual_roi_trial = True  # roi_tracking
    display.status = NS(agent_state={}, panel_state=dict(manual_active=True,
        inputs=dict(fire_control=False), inputs_valid=dict(fire_control=True)))
    display.roi_editor = NS(active=True, resizing=False)
    display.roi_workflow = NS(state="selecting")
    assert display._roi_hint() == "move"
    display.roi_editor.resizing = True
    assert display._roi_hint() == "size"
    display.roi_workflow.state = "camera"
    assert display._roi_hint() == "pending"
    display.roi_workflow.state = "tracking"
    assert display._roi_hint() == "tracking"
    display.roi_editor.active = False
    assert display._roi_hint() is None


def test_hints_are_drawn_above_the_notice_row_and_the_pc_menu_uses_key_words():
    from rpi.display.render import menu_overlay, render
    hints = tuple(lines(HintContext(panel=True), "panel"))
    plain = menu_overlay(1280, 720, menu=None)
    drawn = menu_overlay(1280, 720, menu=None, hints=hints)
    assert len(drawn) == len(plain) + 1
    hint = drawn[-1]
    assert hint.x < 40 and hint.y + hint.height <= 720 - 100
    assert len(render(1280, 720, bar=None, alerts=[], menu=None, hints=hints)) == 1
    view = MenuView("Menu", (MenuRow("Modes", ">", "page"),), 0, (), 1)
    assert menu_overlay(1280, 720, menu=view, vocabulary="keys")[0].data != menu_overlay(
        1280, 720, menu=view)[0].data  # different footer words


@pytest.mark.parametrize('state,text', [
    ('waiting_manual', 'Manual ON to move'),
    ('waiting_off', 'FIRE CTRL OFF to move'),
    ('waiting_contact', 'FIRE CTRL unreadable (lamp off)')])
def test_waiting_roi_hints_roundtrip_for_both_screens(state, text):
    hint = HintContext(panel=True, roi=state)
    assert parse_context(hint.as_message()) == hint
    for vocabulary in ('panel', 'keys'):
        assert lines(hint, vocabulary)[0] == text
