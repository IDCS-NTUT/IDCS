import json
import logging
import sys
import types

sys.modules.setdefault("smbus", types.SimpleNamespace(SMBus=object))

from common.faults import FaultBoard, FaultLog  # noqa: E402
from rpi.display.faults import FaultMonitor, Repairs, STARTUP_GRACE_S, SETTLE_S  # noqa: E402
from rpi.display.status import SystemStatus  # noqa: E402
from rpi.manual_control import ManualSwitchIO  # noqa: E402
from rpi.panel_indicators import FaultLamp, IndicatorState  # noqa: E402
from tests.test_rpi_gpio_config import FakeGPIO  # noqa: E402


def board_with(tmp_path=None, **kwargs):
    return FaultBoard(FaultLog(None if tmp_path is None else tmp_path / "faults.jsonl"), **kwargs)


# --- board ----------------------------------------------------------------------------


def test_condition_lamp_follows_ack_then_recovery(tmp_path):
    board = board_with(tmp_path)
    assert board.lamp() == "clear" and board.banner() is None
    board.condition("link", True, "JETSON NOT ANSWERING", now_s=1, wall_s=100)
    assert board.lamp() == "ack"
    assert board.banner() == "JETSON NOT ANSWERING - CLICK TO ACK"
    assert [f.id for f in board.acknowledge(wall_s=101, source="joystick")] == ["link"]
    assert board.lamp() == "active"  # acknowledged, still present
    board.resolution("link", "links reopened", wall_s=102)
    assert board.banner() == "JETSON NOT ANSWERING - links reopened"
    board.condition("link", False, "JETSON NOT ANSWERING", now_s=3, wall_s=103)
    assert board.lamp() == "clear" and board.faults() == []
    actions = [json.loads(line)["action"] for line in (tmp_path / "faults.jsonl").read_text().splitlines()]
    assert actions == ["raised", "acknowledged", "repair", "recovered"]


def test_fault_that_recovers_unseen_stays_until_acknowledged():
    board = board_with()
    board.condition("video", True, "VIDEO LOST", now_s=1, wall_s=0)
    board.condition("video", False, "VIDEO LOST", now_s=2, wall_s=0)
    assert board.lamp() == "ack"
    assert board.banner().startswith("WAS: VIDEO LOST ")
    board.acknowledge(wall_s=3, source="menu")
    assert board.faults() == [] and board.lamp() == "clear"


def test_recurrence_after_acknowledgement_needs_a_new_one():
    board = board_with()
    board.condition("pc", True, "PC NOT ANSWERING", now_s=1, wall_s=0)
    board.acknowledge(wall_s=1, source="menu")
    board.condition("pc", False, "PC NOT ANSWERING", now_s=2, wall_s=0)
    board.condition("pc", True, "PC NOT ANSWERING", now_s=3, wall_s=0)
    assert board.lamp() == "ack"
    # Still present, not yet acknowledged, then recovering keeps it listed.
    board.condition("rec", True, "REC", now_s=1, wall_s=0)
    board.acknowledge(wall_s=4, source="menu")
    board.condition("rec", True, "REC", now_s=5, wall_s=0)  # still the same occurrence
    assert board.lamp() == "active"


def test_events_latch_until_acknowledged_and_count_repeats():
    board = board_with()
    board.event("restart", "JETSON RESTARTED", now_s=1, wall_s=0, severity="critical")
    board.event("restart", "JETSON RESTARTED", now_s=2, wall_s=0, severity="critical")
    assert board.lamp() == "ack" and board.faults()[0].count == 2
    assert "x2" in board.faults()[0].summary()
    board.acknowledge(wall_s=3, source="joystick")
    assert board.lamp() == "clear" and board.faults() == []


def test_lamp_exclusion_keeps_a_fault_on_screen_only():
    board = board_with(lamp_exclude=frozenset({"config_error"}))
    board.condition("config_error", True, "CONFIG: x", now_s=1, wall_s=0, severity="warning")
    assert board.lamp() == "clear" and board.banner() is not None


def test_ordering_puts_unacknowledged_critical_first():
    board = board_with()
    board.condition("a", True, "warn", now_s=1, wall_s=0, severity="warning")
    board.condition("b", True, "crit", now_s=2, wall_s=0, severity="critical")
    assert [f.id for f in board.faults()] == ["b", "a"]
    assert board.banner() == "crit (+1) - CLICK TO ACK"


# --- red lamp on the panel ----------------------------------------------------------------


def lease(lamp):
    return json.dumps(dict(type="fault_lamp_v1", lamp=lamp))


def test_fault_lamp_patterns_and_unknown_when_stale():
    lamp = FaultLamp(stale_s=0.5)
    assert lamp.pattern(0) == "unknown"
    slow = [lamp.red(t / 100) for t in range(0, 200)]
    assert 90 <= sum(slow) <= 110  # half of a 1 s period
    assert lamp.observe(lease("clear"), 10.0)
    assert not lamp.red(10.1)
    assert lamp.pattern(10.6) == "unknown"
    lamp.observe(lease("ack"), 20.0)
    fast = [lamp.red(20.0 + t / 1000) for t in range(0, 250, 5)]
    assert True in fast and False in fast
    assert not lamp.observe(json.dumps(dict(type="fault_lamp_v1", lamp="on")), 20.1)
    assert not lamp.observe(b"garbage", 20.1)


def test_click_is_wanted_only_after_the_ack_pattern_settles():
    lamp = FaultLamp(stale_s=0.5, settle_s=0.5)
    lamp.observe(lease("ack"), 1.0)
    assert not lamp.wants_click(1.2)
    lamp.observe(lease("ack"), 1.4)
    assert lamp.wants_click(1.6)
    assert not lamp.wants_click(2.0)  # lease went stale
    lamp.observe(lease("ack"), 3.0)  # a stale gap restarts the settle time
    assert not lamp.wants_click(3.2)
    lamp.observe(lease("active"), 3.4)
    assert not lamp.wants_click(3.9)


def switch_with(fake_gpio, capture):
    sys.modules["RPi"] = types.SimpleNamespace(GPIO=fake_gpio)
    sys.modules["RPi.GPIO"] = fake_gpio
    switch = ManualSwitchIO(
        enabled=True, poll_dt=0.005, debounce_s=0.0,
        gpio_config={"inputs": {"control_switch": 5, "emergency": 6},
                     "outputs": {"red_light": 24, "green_light": 18},
                     "input_pull": "up", "input_pulls": {"control_switch": "down"},
                     "input_active_levels": {"emergency": "high"},
                     "input_modes": {"control_switch": "latch"}, "output_active_level": "low"},
        log=logging.getLogger("test"))
    switch.latch_capture = capture
    fake_gpio.inputs = {5: fake_gpio.LOW, 6: fake_gpio.LOW}
    assert switch.setup()
    return switch


def click(fake_gpio, switch):
    fake_gpio.inputs[5] = fake_gpio.HIGH
    state = switch.update()
    fake_gpio.inputs[5] = fake_gpio.LOW
    switch.update()
    return state


def test_joystick_click_acknowledges_instead_of_entering_manual_when_asked():
    fake_gpio = FakeGPIO()
    wanted = {"value": True}
    switch = switch_with(fake_gpio, lambda role: wanted["value"])
    assert not click(fake_gpio, switch)["active"]
    assert switch.captured_presses == {"control_switch": 1}
    wanted["value"] = False
    assert click(fake_gpio, switch)["active"]  # ordinary click: MANUAL on
    wanted["value"] = True
    assert not click(fake_gpio, switch)["active"]  # MANUAL always toggles off
    assert switch.captured_presses == {"control_switch": 1}


def test_red_output_is_estop_or_fault_pattern():
    fake_gpio = FakeGPIO()
    switch = switch_with(fake_gpio, None)
    switch.update()
    assert fake_gpio.outputs[24] == fake_gpio.HIGH  # active-low: off
    switch.set_indicators(IndicatorState(red_light=True))
    switch.update()
    assert fake_gpio.outputs[24] == fake_gpio.LOW
    switch.set_indicators(IndicatorState(red_light=False))
    fake_gpio.inputs[6] = fake_gpio.HIGH  # E-stop
    switch.update()
    assert fake_gpio.outputs[24] == fake_gpio.LOW


# --- display monitor -----------------------------------------------------------------------


def owner(boot="b1", pid=10, root="/r/resident-50"):
    return dict(boot_id=boot, pid=pid, start_ticks=pid * 7, source_root=root, module="jetson.resident_operator")


def agent_state(*, source="sim", backend="simulated", processing="roi", boot="b1", pid=10,
                root="/r/resident-50", busy=None, **extra):
    state = dict(mode=source, busy=busy, pc_online=True, clock_peer_online=True, message="ok",
                 processing_mode=processing, runtime_process_owner=owner(boot, pid, root),
                 runtime=dict(coordinator_session=f"c{pid}", error=None, busy=None,
                              selection=dict(source=source, scene="single", backend=backend),
                              token=dict(source_session=f"s{pid}"), rpc_timing={}),
                 auxiliary=dict(hosts=dict(jetson=dict(healthy=True, error=None))))
    state.update(extra)
    return state


class Calls(list):
    def repairs(self):
        return Repairs(reconnect=lambda: self.append("reconnect"),
                       retry_video=lambda: self.append("video") or True,
                       set_mode=lambda mode, scene: self.append(("mode", mode, scene)),
                       set_processing=lambda mode: self.append(("processing", mode)),
                       notice=lambda text: self.append(("notice", text)))


def live_status(now, state):
    status = SystemStatus()
    for link in (status.video, status.perception, status.panel):
        link.mark(now)
    status.on_agent(state, now)
    return status


def monitor_at(tmp_path, calls, started_s=0.0):
    return FaultMonitor(board_with(), state_path=tmp_path / "fault-monitor.json",
                        repairs=calls.repairs(), started_s=started_s)


def test_jetson_restart_is_an_event_and_acknowledging_restores_the_software_mode(tmp_path):
    calls = Calls()
    monitor = monitor_at(tmp_path, calls)
    now = 20.0
    monitor.evaluate(live_status(now, agent_state()), now, 1000)
    assert monitor.board.lamp() == "clear"
    # The Jetson resets; the display restarts too and must still notice.
    calls2 = Calls()
    monitor = monitor_at(tmp_path, calls2, started_s=now)
    now += 30
    monitor.evaluate(live_status(now, agent_state(source="none", boot="b2", pid=3)), now, 1030)
    assert [f.id for f in monitor.board.faults()] == ["jetson_restart"]
    assert monitor.board.lamp() == "ack"
    assert monitor.on_panel(dict(fault_ack=dict(session="r1", count=0)), 1031) is False  # baseline
    assert monitor.on_panel(dict(fault_ack=dict(session="r1", count=1)), 1032) is True
    assert ("mode", "sim", "single") in calls2 and monitor.board.lamp() == "clear"
    now += 1
    monitor.evaluate(live_status(now, agent_state(source="sim", processing="yolo", boot="b2", pid=3)), now, 1033)
    assert ("processing", "roi") in calls2
    now += 1
    monitor.evaluate(live_status(now, agent_state(source="sim", processing="roi", boot="b2", pid=3)), now, 1034)
    assert ("notice", "Restored the mode from before the restart") in calls2


def test_hardware_backend_is_never_restored(tmp_path):
    calls = Calls()
    monitor = monitor_at(tmp_path, calls)
    monitor.evaluate(live_status(20, agent_state(source="camera", backend="hardware")), 20, 0)
    monitor.evaluate(live_status(21, agent_state(source="none", boot="b2", pid=3)), 21, 0)
    monitor.acknowledge(1, source="menu")
    assert not any(isinstance(c, tuple) and c[0] == "mode" for c in calls)


def test_coordinator_restart_and_update_are_distinguished(tmp_path):
    monitor = monitor_at(tmp_path, Calls())
    monitor.evaluate(live_status(20, agent_state()), 20, 0)
    monitor.evaluate(live_status(21, agent_state(pid=11)), 21, 0)
    assert monitor.board.get("coordinator_restart").text == "JETSON COORDINATOR RESTARTED"
    monitor.board.acknowledge(wall_s=0, source="menu")
    monitor.evaluate(live_status(22, agent_state(pid=12, root="/r/resident-51")), 22, 0)
    assert monitor.board.get("coordinator_restart").text == "JETSON UPDATED: resident-51"


def test_silent_links_and_expected_video(tmp_path):
    calls = Calls()
    monitor = monitor_at(tmp_path, calls)
    status = live_status(1, agent_state())
    monitor.evaluate(status, 2, 0)
    assert monitor.board.faults() == []  # startup grace
    now = STARTUP_GRACE_S + 10
    monitor.evaluate(status, now, 0)  # agent and panel silent for > 5 s
    assert {"jetson_link", "panel_link"} <= set(monitor.board.ids())
    status = live_status(now, agent_state())
    status.video.last_s = now - 3
    monitor.evaluate(status, now, 0)
    assert "video" not in monitor.board.ids()  # source just (re)appeared: settling
    monitor.evaluate(status, now + SETTLE_S, 0)
    assert monitor.board.get("video").active
    monitor.acknowledge(0, source="joystick")
    assert "reconnect" in calls


def test_agent_reported_faults(tmp_path):
    monitor = monitor_at(tmp_path, Calls())
    state = agent_state(pc_online=False,
                        auxiliary=dict(hosts=dict(pc=dict(healthy=False, error="disk full"))))
    state["runtime"]["error"] = "renderer prepare timed out"
    state["runtime"]["rpc_timing"] = {"bridge/status": dict(failures=0)}
    monitor.evaluate(live_status(20, state), 20, 0)
    assert {"pc_link", "recorder_pc", "runtime_error"} <= set(monitor.board.ids())
    assert monitor.board.get("recorder_pc").text == "PC RECORDER: disk full"
    state["runtime"]["rpc_timing"] = {"bridge/status": dict(failures=2, last_error="timeout")}
    state["message"] = "mode Simulator failed: incoming source not progressing"
    monitor.evaluate(live_status(21, state), 21, 0)
    assert monitor.board.get("rpc_bridge/status").event
    assert monitor.board.get("mode_failed").text.startswith("MODE SIMULATOR FAILED")


def test_lamp_message_and_history(tmp_path):
    board = board_with(tmp_path)
    monitor = FaultMonitor(board, repairs=Calls().repairs(), started_s=0)
    board.event("x", "SOMETHING", now_s=1, wall_s=1000)
    assert monitor.lamp_message() == dict(type="fault_lamp_v1", lamp="ack", count=1, unacknowledged=1)
    assert "raised" in monitor.history_lines()[0]


def test_display_shows_the_banner_and_a_faults_page():
    from collections import deque
    from types import SimpleNamespace as NS
    from unittest.mock import Mock, patch
    from common.hud_telemetry import HudView
    from rpi.display.menu import Menu, Page, Settings
    from rpi.operator_display import OperatorDisplay

    display = OperatorDisplay.__new__(OperatorDisplay)
    display.status = SystemStatus()
    display.faults = FaultMonitor(board_with(), repairs=Calls().repairs(), started_s=0)
    display.menu = Menu(Page("Menu", items=(Page("Faults", items=display._fault_items),)), Settings({}, None))
    display.config_menu = NS(active=False, screen="root")
    display.roi_editor = NS(active=False)
    display.visual_roi_trial = False
    display.roi_workflow = NS(state="camera", active=False)
    display._sim_roi_source_available = lambda now: False
    display.hud_state = NS(view=lambda *args, **kwargs: HudView("UNAVAILABLE", ""))
    display.hud_renderer = NS(render=lambda *args: [], elements=(), feedforward="")
    display.video = NS(frame_size=(1280, 720), set_overlay=Mock(), recovery_status=lambda: dict(state="live"))
    display._boxes = lambda: ()
    display._drawn_key = None
    display.render_ms = deque(maxlen=3)
    display.faults.board.condition("video", True, "VIDEO LOST", now_s=1, wall_s=0, severity="critical")
    with patch("rpi.operator_display.render", return_value=[]) as render:
        display._draw(5.0)
    alerts = render.call_args.kwargs["alerts"]
    assert alerts[0] == "VIDEO LOST - CLICK TO ACK" and "VIDEO LOST" not in alerts[1:]
    items = display._fault_items()
    assert items[0].label == "Acknowledge & retry fixes" and items[0].value == "1"
    assert items[1].title == "* VIDEO LOST" and "State     ACTIVE, not acknowledged" in items[1].lines()
    items[0].run()
    assert display.faults.board.lamp() == "active"
    assert display.status.current_notice(display.status.notice_until_s - 1).startswith("Acknowledged 1")
