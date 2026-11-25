import json
import struct

import pytest

from rpi.display.inputs import JoystickNavigator, PanelNavigator, key_events
from rpi.display.menu import Action, Choice, Menu, NavEvent, Page, Settings, SettingSpec
from rpi.display.status import SystemStatus

SPECS = {"status_bar": SettingSpec("Status bar", ("on", "off"), "on")}


def _menu(tmp_path, ran=None):
    ran = [] if ran is None else ran
    root = Page("Menu", items=(
        Page("Status", lines=lambda: ["line"]),
        Page("Display", items=(Choice("Status bar", "status_bar"),)),
        Action("Ping", lambda: ran.append(1)),
    ))
    return Menu(root, Settings(SPECS, tmp_path / "s.json")), ran


def test_menu_opens_navigates_and_closes(tmp_path):
    menu, ran = _menu(tmp_path)
    assert menu.view() is None
    assert menu.handle(NavEvent.UP) is False  # closed: only open events act
    menu.handle(NavEvent.RIGHT)
    assert menu.view().rows[0].label == "Status" and menu.view().cursor == 0
    menu.handle(NavEvent.UP)  # wraps
    assert menu.view().cursor == 2
    menu.handle(NavEvent.SELECT)
    assert ran == [1]
    menu.handle(NavEvent.DOWN)
    menu.handle(NavEvent.RIGHT)  # into Status: an information page
    view = menu.view()
    assert view.title == "Menu / Status" and view.lines == ("line",) and view.cursor is None
    menu.handle(NavEvent.LEFT)
    menu.handle(NavEvent.LEFT)
    assert menu.view() is None
    menu.handle(NavEvent.MENU)
    assert menu.is_open
    menu.handle(NavEvent.MENU)
    assert not menu.is_open


def test_information_page_scrolls_and_picker_has_distinct_presentation():
    picker = Page("Select target", items=(Action("first", lambda: None), Action("second", lambda: None)))
    menu = Menu(Page("Menu", items=(Page("Diagnostics", lines=lambda: [f"row {i}" for i in range(30)],
                                            columns=2),)), Settings({}, None), picker_factory=lambda: picker)
    menu.handle(NavEvent.RIGHT)
    menu.handle(NavEvent.RIGHT)
    assert menu.view().kind == "info" and menu.view().columns == 2
    menu.handle(NavEvent.DOWN)
    assert menu.view().scroll == 1
    menu.handle(NavEvent.UP)
    assert menu.view().scroll == 0
    menu.handle(NavEvent.LEFT)
    menu.handle(NavEvent.LEFT)
    menu.handle(NavEvent.LEFT)
    assert menu.view().kind == "picker" and len(menu.view().rows) == 2


def test_info_panel_is_wider_and_safety_overlays_remain_above_menu():
    pytest.importorskip("cairo")
    from rpi.display.render import StatusBar, render
    action = Menu(Page("Menu", items=(Action("Go", lambda: None),)), Settings({}, None))
    action.handle(NavEvent.MENU)
    info = Menu(Page("Menu", items=(Page("Diagnostics", lines=lambda: ["line"]),)), Settings({}, None))
    info.handle(NavEvent.MENU)
    info.handle(NavEvent.RIGHT)
    action_images = render(1280, 720, bar=StatusBar("SAFE", ()), alerts=[], menu=action.view(),
                           safety_state="E-STOP", fire_state="fire ready")
    info_images = render(1280, 720, bar=StatusBar("SAFE", ()), alerts=["EMERGENCY STOP"],
                         menu=info.view(), safety_state="E-STOP", fire_state="fire ready")
    assert info_images[0].width > action_images[0].width
    assert len(info_images) == 3  # Menu, mandatory status/fire strip, topmost alert.
    assert info_images[1].y > info_images[0].y
    assert info_images[2].y < info_images[0].y + info_images[0].height


def test_choice_steps_and_persists(tmp_path):
    menu, _ = _menu(tmp_path)
    menu.handle(NavEvent.MENU)
    menu.handle(NavEvent.DOWN)
    menu.handle(NavEvent.RIGHT)
    assert menu.view().rows[0].value == "on"
    menu.handle(NavEvent.RIGHT)
    assert menu.view().rows[0].value == "off"
    assert json.loads((tmp_path / "s.json").read_text()) == {"status_bar": "off"}
    assert Settings(SPECS, tmp_path / "s.json")["status_bar"] == "off"


def test_settings_ignore_invalid_stored_values(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"status_bar": "sideways", "unknown": 1}))
    assert Settings(SPECS, path)["status_bar"] == "on"
    path.write_text("{not json")
    assert Settings(SPECS, path)["status_bar"] == "on"


def test_joystick_hysteresis_and_repeat():
    nav = JoystickNavigator()
    assert nav.update(0.5, 0.0, 0.0) == []  # below engage
    assert nav.update(0.0, 0.9, 0.0) == [NavEvent.UP]
    assert nav.update(0.0, 0.4, 0.3) == []  # held above release, before repeat delay
    assert nav.update(0.0, 0.9, 0.6) == [NavEvent.UP]  # repeat
    assert nav.update(0.0, 0.9, 0.7) == []
    assert nav.update(0.0, 0.9, 0.81) == [NavEvent.UP]
    assert nav.update(0.0, 0.1, 0.9) == []  # released
    assert nav.update(-0.9, 0.2, 1.0) == [NavEvent.LEFT]
    assert nav.update(-0.9, 0.2, 5.0) == []  # left/right never repeat
    assert nav.update(0.0, 0.0, 5.1) == []
    assert nav.update(0.0, -0.8, 5.2) == [NavEvent.DOWN]


def test_panel_navigator_ignores_joystick_in_manual_and_edges_buttons():
    nav = PanelNavigator()
    manual = {"manual_active": True, "joystick": [0.0, 1.0], "inputs": {}}
    assert nav.update(manual, 0.0) == []
    idle = {"manual_active": False, "joystick": [0.0, 1.0], "inputs": {"menu_select": True}}
    assert nav.update(idle, 0.1) == [NavEvent.SELECT, NavEvent.DOWN]
    assert nav.update(idle, 0.2) == []  # button held, stick before repeat
    released = {"manual_active": False, "joystick": [0.0, 0.0], "inputs": {"menu_select": False}}
    assert nav.update(released, 0.3) == []
    estop = {"manual_active": False, "emergency": True, "joystick": [1.0, 0.0], "inputs": {}}
    assert nav.update(estop, 0.4) == []


@pytest.mark.parametrize("pitch,event", [(-0.9, NavEvent.UP), (0.9, NavEvent.DOWN)])
def test_panel_menu_pitch_reversal_preserves_message_and_repeat(pitch, event):
    nav = PanelNavigator()
    panel = {"manual_active": False, "joystick": [0.0, pitch], "inputs": {}}
    assert nav.update(panel, 0.0) == [event]
    assert panel["joystick"] == [0.0, pitch]  # motion-sign telemetry is not mutated
    assert nav.update(panel, 0.49) == []
    assert nav.update(panel, 0.5) == [event]
    assert nav.update({**panel, "joystick": [0.0, pitch / 2]}, 0.6) == []
    assert nav.update({**panel, "joystick": [0.0, 0.1]}, 0.7) == []
    assert nav.update(panel, 0.8) == [event]
    assert nav.update({**panel, "manual_active": True}, 1.4) == []
    assert nav.update(panel, 1.5) == [event]  # manual authority resets repeat state
    assert nav.update({**panel, "emergency": True}, 2.1) == []


def test_panel_reversed_vertical_axis_drives_only_menu_cursor(tmp_path):
    menu, ran = _menu(tmp_path)
    nav = PanelNavigator()
    def push(x, pitch, now):
        nav.update({"joystick": [0.0, 0.0]}, now - 0.01)
        for event in nav.update({"joystick": [x, pitch]}, now):
            menu.handle(event)
    push(0, -1, 0.1)  # forward/up does not open the closed menu
    assert not menu.is_open
    push(1, 0, 0.2)  # right still opens
    assert menu.view().cursor == 0
    push(0, 1, 0.3)  # backward/down
    assert menu.view().cursor == 1
    push(0, -1, 0.4)  # forward/up
    assert menu.view().cursor == 0 and ran == []
    push(-1, 0, 0.5)  # left still closes
    assert not menu.is_open


def test_keyboard_event_decoding():
    fmt = struct.Struct("llHHi")
    data = b"".join([
        fmt.pack(0, 0, 1, 103, 1),  # KEY_UP press
        fmt.pack(0, 0, 1, 103, 0),  # release: ignored
        fmt.pack(0, 0, 0, 0, 0),  # SYN
        fmt.pack(0, 0, 1, 28, 2),  # ENTER auto-repeat
        fmt.pack(0, 0, 1, 30, 1),  # KEY_A: unmapped
    ])
    assert key_events(data) == [NavEvent.UP, NavEvent.SELECT]


def test_long_notice_fits_the_frame():
    # Bench 2026-11-25: a notice with a long diagnostics dict exceeded cairo's surface size and stopped the display.
    pytest.importorskip("cairo")
    from rpi.display.render import _notice
    image = _notice("SIM refused: incoming resident source not progressing; " + "{'x': 1} " * 4000, 1280, 720, 1.0)
    assert image.width <= 1280


def test_bridge_disarmed_shows_rearm_instead_of_armed():
    # Bench 2026-11-25: switches read ARMED while the bridge had withdrawn arming and refused every command.
    status = SystemStatus()
    status.on_panel({"manual_active": False, "control_cmd_enabled": True}, 10.0)
    def agent(state, armed):
        status.on_agent(dict(mode="camera", runtime=dict(hil=dict(capable=True, state=state, armed=armed))), 10.0)
    agent("HIL READY", False)
    assert status.panel_mode(10.1) == "RE-ARM"
    agent("HIL ACTIVE", True)
    assert status.panel_mode(10.1) == "ARMED"
    agent("HIL ACTIVE", None)  # bridge status unknown: unchanged behaviour
    assert status.panel_mode(10.1) == "ARMED"
    agent("DISABLED", False)  # no HIL session: the switches decide as before
    assert status.panel_mode(10.1) == "ARMED"
    status.on_panel({"manual_active": True, "control_cmd_enabled": True}, 10.0)
    agent("HIL READY", False)
    assert status.panel_mode(10.1) == "RE-ARM · MANUAL"  # manual moves need the deliberate edge too


def test_status_modes_alerts_and_links():
    status = SystemStatus()
    assert status.panel_mode(10.0) == "NO PANEL"
    assert status.alerts(10.0) == ["NO VIDEO"]
    status.on_panel({"manual_active": False, "control_cmd_enabled": False, "fire_arm": True}, 10.0)
    assert status.panel_mode(10.2) == "SAFE · MENU"  # MANUAL off: the joystick navigates the menu
    assert status.fire_text(10.2) == "fire ready"
    status.on_panel({"fire_arm": False, "manual_active": True, "control_cmd_enabled": False}, 10.0)
    # FIRE CTRL master permission gates manual movement too; the label still shows MANUAL (joystick not on the menu).
    assert status.panel_mode(10.2) == "SAFE · MANUAL"
    status.on_panel({"fire_arm": False, "manual_active": True, "control_cmd_enabled": True}, 10.0)
    assert status.panel_mode(10.2) == "MANUAL"
    assert status.fire_text(10.2) == "fire off"
    status.on_panel({"fire_arm": False, "fire": True, "manual_active": False,
                     "control_cmd_enabled": True}, 10.0)
    assert "FIRE BUTTON" not in status.alerts(10.2)
    status.on_panel({"fire_arm": True, "fire": True, "manual_active": False,
                     "control_cmd_enabled": True}, 10.0)
    assert status.panel_mode(10.2) == "ARMED"
    assert status.fire_text(10.2) == "FIRE BUTTON"
    assert "FIRE BUTTON" in status.alerts(10.2)
    status.on_panel({"emergency": True, "manual_active": True}, 10.3)
    assert status.panel_mode(10.4) == "E-STOP"
    for i in range(31):
        status.on_video_frame(10.0 + i / 30)
    assert status.video.rate_hz(11.0) == pytest.approx(30.0, rel=0.05)
    assert status.alerts(11.0) == ["EMERGENCY STOP"]
    assert status.alerts(13.0) == ["VIDEO LOST"]  # panel stale too: no E-STOP claim
    assert status.panel_mode(13.0) == "NO PANEL"
    assert status.link_lines(13.0)[2].startswith("Controller  never received")


def test_status_tracks_from_snapshot():
    from common.perception import PerceptionSnapshotV2

    frame = {"frame_id": 1, "source_time_ns": 1, "observed_time_ns": 2, "source_clock_domain": "pc",
             "observation_clock_domain": "jetson", "width": 1280, "height": 720}
    box = {"x": 0.1, "y": 0.1, "w": 0.1, "h": 0.1}
    snapshot = PerceptionSnapshotV2.model_validate({
        "sequence": 1, "frame": frame,
        "tracks": [
            {"track_id": 3, "box": box, "class_id": "drone", "confidence": 0.5, "missed_frames": 2},
            {"track_id": 7, "box": box, "class_id": "drone", "confidence": 0.9, "missed_frames": 0},
        ],
        "assessments": [{"track_id": 7, "distance_m": 42.4}],
        "selection": {"track_id": 7, "source_frame_id": 1, "applied_frame_id": 1, "selected_time_ns": 2,
                      "selection_clock_domain": "jetson", "policy": "p"},
    })
    status = SystemStatus()
    status.on_snapshot(json.loads(snapshot.model_dump_json()), 5.0)
    assert status.targets_text(5.1) == "2 trk  sel"
    lines = status.track_lines(5.1)
    assert lines[1].startswith("> drone") and "42.4 m" in lines[1]
    assert all('#' not in line for line in lines)
    assert "~" not in lines[1]
    assert status.tracks[1].distance_m == 42.4  # Presentation does not round data.
    assert "coast" in lines[0]
    assert status.tracks[1].box == (0.1, 0.1, 0.1, 0.1)
    assert status.targets_text(7.0) == "no perception"


def test_render_places_every_element_inside_the_frame(tmp_path):
    pytest.importorskip("cairo")
    from rpi.display.render import StatusBar, render

    menu, _ = _menu(tmp_path)
    menu.handle(NavEvent.MENU)
    images = render(1280, 720, bar=StatusBar("ARMED", ("30 fps", "2 trk", "ctrl tracking")),
                    alerts=["NO VIDEO"], menu=menu.view(), fire_state="fire ready")
    assert len(images) == 3  # Fire state shares the console row, not a second chip.
    for image in images:
        assert 0 <= image.x and image.x + image.width <= 1280
        assert 0 <= image.y and image.y + image.height <= 720
        assert len(image.data) == image.stride * image.height
        assert any(image.data[3::4])  # something drawn (alpha)
    assert render(1280, 720, bar=None, alerts=[], menu=None) == []


def test_panel_state_message_scales_joystick():
    pytest.importorskip("smbus")
    from common.schemas import ManualControlState
    from rpi.runtime_control import panel_state_message

    state = ManualControlState(src_ts_ms=1, source="t", active=False, emergency=False,
                               joystick_raw=(255, 0), joystick_rate_cmd=(0.5, -1.2))
    message = panel_state_message(state, {"menu_select": True}, max_rate_rad_s=1.0)
    assert message["type"] == "PanelState"
    assert message["joystick"] == [0.5, -1.0]
    assert message["inputs"] == {"menu_select": True} and message["manual_active"] is False


def test_return_mirror_hosts_reach_the_pipeline(tmp_path):
    from jetson.deepstream.runtime import _return_mirror_hosts, build_pipeline_argv

    assert _return_mirror_hosts({}, "pc") == ()
    assert _return_mirror_hosts({"return_mirror_ips": ["192.168.0.3"]}, "pc") == ("192.168.0.3",)
    for bad in ("192.168.0.3", ["pc"], ["a", "a"], ["bad host"]):
        with pytest.raises(ValueError):
            _return_mirror_hosts({"return_mirror_ips": bad}, "pc")
    from dataclasses import replace

    from jetson.deepstream.runtime import RuntimeSettings

    settings = RuntimeSettings("rtp", 5000, tmp_path / "m.txt", "tcp://0.0.0.0:5555", "tcp://0.0.0.0:5564",
                               "pc", 5002, 1280, 720, 30, 20000, False)
    argv = build_pipeline_argv(replace(settings, return_mirror_hosts=("192.168.0.3",)), [])
    assert argv[argv.index("--return-mirror-host") + 1] == "192.168.0.3"
    assert "--return-mirror-host" not in build_pipeline_argv(settings, [])


def test_display_pipeline_description():
    gi = pytest.importorskip("gi")
    try:
        gi.require_version("GstVideo", "1.0")
    except ValueError:
        pytest.skip("GstVideo typelib not installed")
    from rpi.display.video import display_description,receiver_description

    display=display_description(sink="waylandsink fullscreen=true",width=1280,height=720)
    text=display+receiver_description(port=5002,jitter_ms=20)
    assert "port=5002" in text and "v4l2h264dec" in text and "overlaycomposition" in text
    assert "waylandsink fullscreen=true" in text
    assert text.index('videoconvert') < text.index('overlaycomposition')  # blend RGB, not repeated YUV conversion
    assert 'post-drop-messages=true drop-messages-interval=100' in text
    assert 'latency=20 drop-on-latency=false' in text  # no larger playout delay


def test_return_receiver_reports_application_loss_not_only_frame_rate():
    gi=pytest.importorskip('gi')
    try:
        gi.require_version('GstVideo','1.0')
    except ValueError:
        pytest.skip('GstVideo typelib not installed')
    from types import SimpleNamespace as NS
    from rpi.display.video import ReturnVideo
    values={'num-pushed':300,'num-lost':2,'num-late':1,'num-duplicates':0,'avg-jitter':1234}
    stats=NS(has_field=lambda key:key in values,get_value=lambda key:values[key])
    video=ReturnVideo.__new__(ReturnVideo)
    video.recovery=NS(stats=lambda:values)
    assert video.receiver_stats()==values


def test_return_receiver_counts_latency_discards_separately_from_network_loss():
    gi=pytest.importorskip('gi')
    try:
        gi.require_version('GstVideo','1.0')
    except ValueError:
        pytest.skip('GstVideo typelib not installed')
    from types import SimpleNamespace as NS
    from common.return_rtp import ReceiverRecovery
    video=ReceiverRecovery.__new__(ReceiverRecovery)
    from collections import deque
    video.drop_events=deque(maxlen=128)
    video.drops={'num-drop-on-latency':0,'num-too-late-drops':0}
    def message(name,**values):
        structure=NS(get_name=lambda:name,has_field=lambda key:key in values,get_value=lambda key:values[key])
        return NS(get_structure=lambda:structure)
    video.on_message(None,NS(get_structure=lambda:None))
    video.on_message(None,message('unrelated',**{'num-drop-on-latency':100}))
    video.on_message(None,message('drop-msg',**{'num-drop-on-latency':2,'num-too-late':1}))
    video.on_message(None,message('drop-msg',**{'num-drop-on-latency':3}))
    assert video.drops=={'num-drop-on-latency':5,'num-too-late-drops':1}


def test_rtp_identity_fastpath_keeps_conflicting_pts_and_marker_without_pts():
    gi=pytest.importorskip('gi')
    try:gi.require_version('GstVideo','1.0')
    except ValueError:pytest.skip('GstVideo typelib not installed')
    from types import SimpleNamespace as NS
    from rpi.display.video import ReturnVideo,Gst
    video=ReturnVideo.__new__(ReturnVideo);video._last_rtp_sample=None
    calls=[]
    video.frame_identity=NS(push_rtp_packet=lambda pts,packet:calls.append((pts,packet.marker)))
    def packet(pts,marker=False):
        header=bytes([128,224 if marker else 96,0,1])+b'\0\0\0\x04\0\0\0\x03'
        return NS(type=Gst.PadProbeType.BUFFER, get_buffer=lambda:NS(pts=pts,extract_dup=lambda off,size:header))
    for _ in range(200):video._on_return_rtp(None,packet(100))
    video._on_return_rtp(None,packet(101))  # never skip conflicting PTS
    video._on_return_rtp(None,packet(int(Gst.CLOCK_TIME_NONE),True))
    assert calls==[(100,False),(101,False),(None,True)]


def test_confirmed_action_runs_only_after_confirm(tmp_path):
    ran = []
    menu = Menu(Page("Menu", items=(Action("Standby", lambda: ran.append(1), confirm="Switch?"),)),
                Settings({}, None))
    menu.handle(NavEvent.MENU)
    menu.handle(NavEvent.RIGHT)  # opens the confirm page, cursor on Cancel
    view = menu.view()
    assert view.title == "Switch?" and [r.label for r in view.rows] == ["Cancel", "Confirm"]
    menu.handle(NavEvent.RIGHT)  # Cancel
    assert ran == [] and menu.view().title == "Menu"
    menu.handle(NavEvent.RIGHT)
    menu.handle(NavEvent.DOWN)
    menu.handle(NavEvent.RIGHT)  # Confirm
    assert ran == [1] and menu.view().title == "Menu"


def test_live_items_keep_cursor_in_range_and_expose_highlight():
    items = [Action("#1", lambda: None, key=("track", 1)), Action("#2", lambda: None, key=("track", 2))]
    menu = Menu(Page("Menu", items=(Page("Targets", items=lambda: list(items)),)), Settings({}, None))
    menu.handle(NavEvent.MENU)
    menu.handle(NavEvent.RIGHT)
    menu.handle(NavEvent.DOWN)
    assert menu.highlighted().key == ("track", 2)
    items.pop()
    assert menu.highlighted().key == ("track", 1)
    assert menu.view().cursor == 0
    items.clear()
    assert menu.highlighted() is None and menu.view().cursor is None


def test_engagement_banner_and_lock_text():
    status = SystemStatus()
    status.on_diagnostics({"reason": "tracking", "engaged_track_id": 4, "engaged_monotonic_ns": 1}, 1.0)
    assert status.alerts(1.1) == ["NO VIDEO"]  # an engagement from before the display started
    status.on_diagnostics({"reason": "tracking", "engaged_track_id": 5, "engaged_monotonic_ns": 2}, 2.0)
    assert "ENGAGE" in status.alerts(2.5)
    assert "ENGAGE" not in status.alerts(5.5)
    box = {"x": 0.1, "y": 0.1, "w": 0.1, "h": 0.1}
    status.on_snapshot({"tracks": [{"track_id": 5, "class_id": "drone", "confidence": 0.9, "missed_frames": 0,
                                    "box": box}],
                        "selection": {"track_id": 5, "policy": "operator_lock"}}, 6.0)
    assert status.locked and status.targets_text(6.1) == "1 trk  LOCK"


def test_command_client_round_trip_and_timeout():
    import zmq

    from common.operator_commands import OperatorCommand, parse_command
    from rpi.display.commands import CommandClient

    ctx = zmq.Context()
    rep = ctx.socket(zmq.REP)
    port = rep.bind_to_random_port("tcp://127.0.0.1")
    client = CommandClient(ctx, f"tcp://127.0.0.1:{port}", timeout_s=0.3)
    try:
        client.submit(OperatorCommand("release"))
        assert client.poll(0.0) == []
        assert rep.poll(1000)
        assert parse_command(rep.recv()).command == "release"
        rep.send_string(json.dumps({"type": "OperatorReply", "ok": True, "message": "no lock",
                                    "state": {"mode": "camera"}}))
        replies = []
        for _ in range(100):
            replies = client.poll(0.1)
            if replies:
                break
            import time as _t
            _t.sleep(0.01)
        assert replies[0].ok and replies[0].state == {"mode": "camera"} and client.online
        # No answer: abandoned after the timeout, reported for a real command.
        client.submit(OperatorCommand("recording", on=True))
        client.poll(1.0)
        assert rep.poll(1000)
        rep.recv()  # never answered
        timed_out = client.poll(2.0)
        assert timed_out and not timed_out[0].ok and not client.online
    finally:
        client.close()
        ctx.destroy(linger=0)


def test_render_target_boxes_and_notice():
    pytest.importorskip("cairo")
    from rpi.display.render import TargetBox, render

    images = render(1280, 720, bar=None, alerts=[], menu=None,
                    boxes=(TargetBox((0.5, 0.5, 0.05, 0.05), "LOCK #3", "lock"),),
                    notice="locked #3")
    assert len(images) == 2
    box = images[0]
    assert box.x < 640 < box.x + box.width and box.y < 360 < box.y + box.height
