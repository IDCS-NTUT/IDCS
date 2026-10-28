import json
import time

import numpy as np
import pytest
import zmq

from rpi.display.menu import MenuRow, MenuView, NavEvent
from rpi.display.menu_link import (KEY_TYPE, VIEW_TYPE, MenuLinkClient, MenuLinkServer, blend_overlay,
                                   cv_key_name, key_event, parse_view, view_payload)


def render_types():
    # Imported per test: rpi.display.render configures process fonts on import,
    # which must not happen during collection (matplotlib tests share the process).
    from rpi.display.render import OverlayImage, TargetBox, menu_overlay
    return OverlayImage, TargetBox, menu_overlay


@pytest.fixture
def ctx():
    context = zmq.Context()
    yield context
    context.destroy(linger=0)


def link(ctx, peers=("127.0.0.1",), **kwargs):
    server = MenuLinkServer(ctx, "tcp://127.0.0.1:*", "tcp://127.0.0.1:*", peers, **kwargs)
    keys = server.keys.getsockopt_string(zmq.LAST_ENDPOINT)
    view = server.view.getsockopt_string(zmq.LAST_ENDPOINT)
    return server, MenuLinkClient(ctx, keys, view)


def drain(server, *, text_entry=False, expect=1, timeout_s=2.0):
    events, deadline = [], time.monotonic() + timeout_s
    while len(events) < expect and time.monotonic() < deadline:
        events += server.poll(text_entry=text_entry)
        time.sleep(.005)
    return events


def send_when_connected(client, name, timeout_s=2.0):
    deadline = time.monotonic() + timeout_s
    while not client.send(name, time.monotonic()):
        assert time.monotonic() < deadline, "PUSH never connected"
        time.sleep(.01)


def wait_view(server, client, payload, timeout_s=2.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        server.publish(payload, time.monotonic() + 100)  # heartbeat path: always resend
        client.poll(time.monotonic())
        if client.visible(time.monotonic()) is not None:
            return client.visible(time.monotonic())
        time.sleep(.01)
    raise AssertionError("menu view never arrived")


VIEW = MenuView(title="Menu / Operations", rows=(MenuRow("Source & scene", ">", "page"),
                MenuRow("Recording", "off", "action")), cursor=1, lines=("line",), depth=2)


def test_keys_act_like_the_pi_keyboard_including_text_entry():
    assert key_event("up", text_entry=False) is NavEvent.UP
    assert key_event("enter", text_entry=False) is NavEvent.SELECT
    assert key_event("esc", text_entry=False) is NavEvent.BACK
    assert key_event("backspace", text_entry=False) is NavEvent.BACK
    assert key_event("backspace", text_entry=True) == "\b"
    assert key_event("m", text_entry=True) is NavEvent.MENU
    assert key_event("7", text_entry=True) == "7"
    assert key_event("7", text_entry=False) is None
    assert key_event("rm -rf", text_entry=False) is None


def test_cv_key_codes_cover_qt_keysyms_qt_codes_and_ascii():
    assert [cv_key_name(c) for c in (65361, 65362, 65363, 65364)] == ["left", "up", "right", "down"]
    assert [cv_key_name(c) for c in (0x1000012, 0x1000013, 0x1000014, 0x1000015)] == ["left", "up", "right", "down"]
    assert [cv_key_name(c) for c in (13, 32, 27, 8, ord("M"), ord("5"), ord("."), 65460)] == [
        "enter", "space", "esc", "backspace", "m", "5", ".", "4"]
    assert cv_key_name(-1) is None and cv_key_name(ord("q")) is None


def test_pc_keys_reach_the_display_in_order(ctx):
    server, client = link(ctx)
    send_when_connected(client, "m")
    for name in ("down", "down", "enter"):
        assert client.send(name, time.monotonic())
    assert drain(server, expect=4) == [NavEvent.MENU, NavEvent.DOWN, NavEvent.DOWN, NavEvent.SELECT]
    assert server.accepted == 4 and server.last_key == (client.session, client.seq)


def test_keys_from_other_addresses_are_refused(ctx):
    server, client = link(ctx, peers=("192.0.2.9",))
    send_when_connected(client, "m")
    assert drain(server, expect=1, timeout_s=.5) == []
    assert server.refused["peer"] == 1 and server.accepted == 0


def test_replayed_malformed_and_unknown_keys_are_refused(ctx):
    server, client = link(ctx)
    send_when_connected(client, "up")
    assert drain(server) == [NavEvent.UP]
    raw = client.keys
    raw.send(json.dumps(dict(type=KEY_TYPE, session=client.session, seq=1, key="down")).encode())
    raw.send(json.dumps(dict(type=KEY_TYPE, session=client.session, seq=2, key="halt")).encode())
    raw.send(b"not json")
    raw.send(json.dumps(dict(type=KEY_TYPE, session=client.session, seq=True, key="down")).encode())
    raw.send(json.dumps(dict(type=KEY_TYPE, session=client.session, seq=3, key="down")).encode())
    assert drain(server) == [NavEvent.DOWN]
    assert server.refused == {"replay": 1, "unknown key": 1, "malformed": 2}


def test_the_pc_sees_the_drawn_menu_and_its_own_acknowledged_key(ctx):
    server, client = link(ctx)
    send_when_connected(client, "m")
    drain(server)
    _, TargetBox, _ = render_types()
    boxes = (TargetBox((.1, .2, .3, .4), "ROI SELECT", "cursor"),)
    remote = wait_view(server, client, view_payload(VIEW, notice="Switching", boxes=boxes, text_entry=False))
    assert remote.view == VIEW
    assert remote.notice == "Switching"
    assert [(b.box, b.label, b.style) for b in remote.boxes] == [((.1, .2, .3, .4), "ROI SELECT", "cursor")]
    assert remote.last_key == (client.session, client.seq)
    assert client.warning(time.monotonic()) is None


def test_view_is_sent_on_change_and_as_a_heartbeat_only(ctx):
    server, _client = link(ctx, heartbeat_s=.5)
    payload = view_payload(None, notice=None)
    assert server.publish(payload, 10.0)
    assert not server.publish(payload, 10.2)
    assert server.publish(view_payload(VIEW, notice=None), 10.3)
    assert server.publish(view_payload(VIEW, notice=None), 10.81)


def test_pc_warns_only_after_a_key_press_when_the_panel_is_silent_or_refuses(ctx):
    _server, client = link(ctx)
    assert client.warning(0.0) is None
    client._pressed_s = 1.0
    assert client.warning(1.1) == "MENU: PANEL DISPLAY NOT REACHABLE"
    assert client.warning(7.0) is None
    client.current = parse_view(dict(view_payload(None, notice=None), type=VIEW_TYPE, last_key=None))
    client.received_s, client.sent, client.seq = 1.0, 1, 1
    assert client.warning(1.5) is None  # within the acknowledgement time
    assert client.warning(2.2) == "MENU: PANEL REFUSED PC KEYS"


def test_view_validation_rejects_bad_shapes():
    good = dict(view_payload(VIEW, notice=None), type=VIEW_TYPE, last_key=None)
    assert parse_view(good).view == VIEW
    for change in (dict(type="other"), dict(text_entry="yes"), dict(boxes=[dict(box=[0, 0, 1], label="", style="")]),
                   dict(menu=dict(good["menu"], cursor=5)), dict(menu=dict(good["menu"], rows=[1])),
                   dict(menu=dict(good["menu"], lines=["x" * 301])), dict(last_key=dict(session="s", seq=-1))):
        with pytest.raises(ValueError):
            parse_view(dict(good, **change))


def test_payload_truncates_long_text_and_numeric_values_become_text():
    view = MenuView(title="T" * 400, rows=(MenuRow("gain", 1.5, "action"),), cursor=0,
                    lines=("x" * 400,), depth=1)
    payload = dict(view_payload(view, notice="n" * 400), type=VIEW_TYPE, last_key=None)
    remote = parse_view(json.loads(json.dumps(payload)))
    assert remote.view.rows[0].value == "1.5"
    assert len(remote.view.title) == len(remote.view.lines[0]) == len(remote.notice) == 300


def test_blend_overlay_matches_premultiplied_alpha_and_clips_to_frame():
    OverlayImage, _, _ = render_types()
    frame = np.full((4, 4, 3), 100, np.uint8)
    # 2x2 pixels: half-transparent pure blue (premultiplied 128,0,0,128) + one opaque white.
    data = bytes([128, 0, 0, 128, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0])
    blend_overlay(frame, [OverlayImage(3, 3, 2, 2, 8, data)])
    assert frame[3, 3].tolist() == [178, 50, 50]
    assert frame[0, 0].tolist() == [100, 100, 100]


def test_pc_copy_renders_menu_boxes_and_notice_inside_the_frame():
    _, TargetBox, menu_overlay = render_types()
    images = menu_overlay(1280, 720, menu=VIEW, boxes=(TargetBox((.9, .9, .3, .3), "ROI", "cursor"),),
                          notice="Switching")
    assert len(images) == 3
    for image in images:
        assert 0 <= image.x and image.x + image.width <= 1280
        assert 0 <= image.y and image.y + image.height <= 720
    frame = np.zeros((720, 1280, 3), np.uint8)
    blend_overlay(frame, images)
    assert frame.any()


def test_display_applies_pc_keys_to_its_menu_and_publishes_what_it_draws(ctx):
    from collections import deque
    from types import SimpleNamespace as NS
    from unittest.mock import Mock, patch
    from common.hud_telemetry import HudView
    from rpi.display.menu import Action, Menu, Page, Settings
    from rpi.operator_display import OperatorDisplay
    from rpi.display.status import SystemStatus

    ran = []
    root = Page("Menu", items=(Page("Operations", items=(Action("Recording", lambda: ran.append("rec"),
                                                                confirm="Start recording?"),)),))
    display = OperatorDisplay.__new__(OperatorDisplay)
    display.menu = Menu(root, Settings({}, None))
    display.config_menu = NS(active=False, screen="root")
    display.roi_editor = NS(active=False)
    display.status = SystemStatus()
    display.visual_roi_trial = False
    display.roi_workflow = NS(state="camera", active=False)
    display._sim_roi_source_available = lambda now: False
    display.hud_state = NS(view=lambda *args, **kwargs: HudView("UNAVAILABLE", ""))
    display.hud_renderer = NS(render=lambda *args, **kwargs: [], elements=(), feedforward="")
    display.video = NS(frame_size=(1280, 720), set_overlay=Mock(), recovery_status=lambda: dict(state="live"))
    display._boxes = lambda: ()
    display._drawn_key = None
    display.render_ms = deque(maxlen=3)
    display.menu_link, client = link(ctx)

    send_when_connected(client, "m")
    for name in ("enter", "enter", "down", "enter"):  # Operations > Recording > Confirm
        client.send(name, time.monotonic())
    deadline = time.monotonic() + 2
    while display.menu_link.accepted < 5 and time.monotonic() < deadline:
        display._remote_menu_keys()
        time.sleep(.005)
    assert ran == ["rec"]  # confirm page applied on the Pi, exactly as its own keyboard

    client.send("esc", time.monotonic())
    deadline = time.monotonic() + 2
    while display.menu_link.accepted < 6 and time.monotonic() < deadline:
        display._remote_menu_keys()
        time.sleep(.005)
    assert display.menu.is_open and display.menu.view().title == "Menu"
    deadline = time.monotonic() + 2
    while client.visible(time.monotonic()) is None and time.monotonic() < deadline:
        display._drawn_key = None
        display.menu_link._sent = None
        with patch("rpi.operator_display.render", return_value=[]):
            display._draw(time.monotonic())
        client.poll(time.monotonic())
        time.sleep(.01)
    remote = client.visible(time.monotonic())
    assert remote.view == display.menu.view()
    assert remote.last_key == (client.session, client.seq)
