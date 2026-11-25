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


def switches(values):
    return sum(a != b for a, b in zip(values, values[1:]))


def test_fault_lamp_patterns_are_relay_friendly_and_unknown_when_stale():
    lamp = FaultLamp(stale_s=0.5)
    assert lamp.pattern(0) == "unknown"
    unknown = [lamp.red(t / 100) for t in range(0, 1000)]  # 10 s, no lease
    assert 58 <= sum(unknown) <= 62 and switches(unknown) <= 4  # a 0.3 s flash every 5 s
    assert lamp.observe(lease("clear"), 10.0)
    assert not lamp.red(10.1)
    assert lamp.pattern(10.6) == "unknown"
    ack = []
    for t in range(0, 1000):  # 10 s of a fresh ack lease
        now = 20.0 + t / 100
        lamp.observe(lease("ack"), now)
        ack.append(lamp.red(now))
    assert 480 <= sum(ack) <= 520 and switches(ack) <= 10  # 1 s on / 1 s off, not 4 Hz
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


def test_jetson_reboot_is_a_fault_and_acknowledging_restores_the_lost_mode(tmp_path):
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
    assert set(monitor.board.ids()) == {"jetson_restart", "mode_lost"}
    assert monitor.board.get("mode_lost").text == "MODE LOST IN RESTART: was SIM/ROI"
    assert monitor.board.lamp() == "ack"
    assert monitor.on_panel(dict(fault_ack=dict(session="r1", count=0)), 1031) is False  # baseline
    assert monitor.on_panel(dict(fault_ack=dict(session="r1", count=1)), 1032, now) is True
    assert ("mode", "sim", "single") in calls2
    assert monitor.board.lamp() == "active"  # the mode is still lost while it is being restored
    now += 1
    monitor.evaluate(live_status(now, agent_state(source="sim", processing="yolo", boot="b2", pid=3)), now, 1033)
    assert ("processing", "roi") in calls2
    now += 1
    monitor.evaluate(live_status(now, agent_state(source="sim", processing="roi", boot="b2", pid=3)), now, 1034)
    assert ("notice", "Restored the mode from before the restart") in calls2
    assert monitor.board.lamp() == "clear"


def test_hardware_backend_is_never_restored(tmp_path):
    calls = Calls()
    monitor = monitor_at(tmp_path, calls)
    monitor.evaluate(live_status(20, agent_state(source="camera", backend="hardware")), 20, 0)
    monitor.evaluate(live_status(21, agent_state(source="none", boot="b2", pid=3)), 21, 0)
    monitor.acknowledge(1, source="menu", now_s=21)
    assert not any(isinstance(c, tuple) and c[0] == "mode" for c in calls)
    lost = monitor.board.get("mode_lost")
    assert lost.active and lost.resolution.startswith("hardware modes are not restored")
    # The operator chooses the mode again: nothing is lost any more.
    monitor.evaluate(live_status(30, agent_state(source="camera", backend="hardware", boot="b2", pid=3)), 30, 0)
    assert monitor.board.faults() == []


def test_coordinator_restart_and_update_are_history_not_faults(tmp_path):
    monitor = FaultMonitor(board_with(tmp_path), state_path=tmp_path / "fault-monitor.json",
                           repairs=Calls().repairs(), started_s=0)
    monitor.evaluate(live_status(20, agent_state(source="none")), 20, 0)
    monitor.evaluate(live_status(21, agent_state(source="none", pid=11)), 21, 0)
    monitor.evaluate(live_status(22, agent_state(source="none", pid=12, root="/r/resident-51")), 22, 0)
    assert monitor.board.faults() == [] and monitor.board.lamp() == "clear"
    records = monitor.board.log.tail(5)
    assert [(r["action"], r["text"]) for r in records] == [
        ("info", "Jetson coordinator restarted"), ("info", "Jetson updated to resident-51")]


def test_a_restarted_coordinator_gets_time_to_reconnect(tmp_path):
    monitor = monitor_at(tmp_path, Calls())
    monitor.evaluate(live_status(20, agent_state()), 20, 0)
    monitor.evaluate(live_status(30, agent_state()), 30, 0)
    # Restarted: for a moment it has not seen the PC yet.
    monitor.evaluate(live_status(31, agent_state(pid=11, pc_online=False, clock_peer_online=False)), 31, 0)
    monitor.evaluate(live_status(33, agent_state(pid=11, pc_online=False, clock_peer_online=False)), 33, 0)
    assert monitor.board.faults() == []
    monitor.evaluate(live_status(37, agent_state(pid=11, pc_online=False)), 37, 0)
    assert set(monitor.board.ids()) == {"pc_link"}


def test_short_blips_are_not_faults():
    board = board_with(debounce_s=1.0)
    board.condition("route", True, "ROUTE", now_s=10.0, wall_s=100.0)
    board.condition("route", False, "ROUTE", now_s=10.23, wall_s=100.23)
    board.condition("route", True, "ROUTE", now_s=20.0, wall_s=110.0)
    board.condition("route", True, "ROUTE", now_s=20.5, wall_s=110.5)
    assert board.faults() == []
    board.condition("route", True, "ROUTE", now_s=21.0, wall_s=111.0)
    fault = board.get("route")
    assert fault.active and fault.first_s == 20.0 and fault.first_wall_s == 110.0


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
    monitor.acknowledge(0, source="joystick", now_s=now + SETTLE_S)
    assert "reconnect" in calls


def test_quarantined_input_uses_the_source_stalled_ladder_ending_in_perception_restart(tmp_path):
    # Bench 2026-11-25: after the SIM renderer moved to another PC the Jetson SIM input stayed quarantined until
    # idcs-perception was restarted by hand; the generic runtime_error fault had no repair step.
    monitor = monitor_at(tmp_path, Calls())
    state = agent_state()
    state["runtime"]["error"] = "HIL transition failed: input branch quarantined: sim"
    monitor.evaluate(live_status(20, state), 20, 0)
    monitor.evaluate(live_status(26, state), 26, 0)
    assert "source_stalled" in monitor.board.ids() and "runtime_error" not in monitor.board.ids()
    assert ("restart", "jetson", "idcs-perception.service") in monitor.ladder("source_stalled")


def test_agent_reported_faults(tmp_path):
    monitor = monitor_at(tmp_path, Calls())
    state = agent_state(pc_online=False,
                        auxiliary=dict(hosts=dict(pc=dict(healthy=False, error="disk full"))))
    state["runtime"]["error"] = "renderer prepare timed out"
    state["runtime"]["rpc_timing"] = {"bridge/status": dict(failures=0)}
    monitor.evaluate(live_status(20, state), 20, 0)
    assert monitor.board.faults() == []  # first sight of the coordinator: it may still be connecting
    monitor.evaluate(live_status(26, state), 26, 0)
    assert {"pc_link", "recorder_pc", "runtime_error"} <= set(monitor.board.ids())
    assert monitor.board.get("recorder_pc").text == "PC RECORDER: disk full"
    state["runtime"]["rpc_timing"] = {"bridge/status": dict(failures=2, last_error="timeout")}
    state["message"] = "mode Simulator failed: renderer refused"
    monitor.evaluate(live_status(27, state), 27, 0)
    assert monitor.board.get("rpc_bridge/status").event
    assert monitor.board.get("mode_failed").text.startswith("MODE SIMULATOR FAILED")
    state["message"] = "mode Simulator failed: incoming source not progressing"
    state["runtime"]["error"] = "incoming resident source not progressing; 0 frames"
    monitor.evaluate(live_status(28, state), 28, 0)
    assert {"source_stalled", "source_stalled:mode"} <= set(monitor.board.ids())


# --- service reports and restart ladders -----------------------------------------------


class FakeRouter:
    def __init__(self):
        self.sent = []

    def send_multipart(self, frames, flags=0):
        self.sent.append((frames[0].decode(), json.loads(frames[1])))

    def recv_multipart(self, flags=0):
        import zmq
        raise zmq.Again()


def hub_at(clock):
    from rpi.display.repair_hub import RepairHub
    return RepairHub(socket=FakeRouter(), clock=lambda: clock[0])


def report(hub, host, now, units, restartable=()):
    hub.receive(host, json.dumps(dict(type="repair_status_v1", ok=True, host=host, units=units,
                                      restartable=list(restartable))).encode(), now)


def unit_row(active="active", restarts=0, pid=100):
    return dict(active=active, sub="running", result="success", restarts=restarts, pid=pid)


JETSON_RESTARTABLE = ("idcs-operator-agent.service", "idcs-perception.service", "idcs-recorder.service")
PC_RESTARTABLE = ("idcs-sim-runtime.service", "idcs-pc-mode-agent.service")


def test_lost_video_climbs_the_ladder_until_it_is_fixed(tmp_path):
    clock = [0.0]
    hub = hub_at(clock)
    calls = Calls()
    monitor = FaultMonitor(board_with(), repairs=calls.repairs(), started_s=0, hub=hub)
    state = agent_state()

    def lost(now):
        status = live_status(now, state)
        status.video.last_s = 0
        return status

    for now in (20.0, 30.0):
        clock[0] = now
        report(hub, "jetson", now, {"idcs-perception.service": unit_row()}, JETSON_RESTARTABLE)
        report(hub, "pc", now, {"idcs-sim-runtime.service": unit_row()}, PC_RESTARTABLE)
        monitor.evaluate(lost(now), now, now)
    assert monitor.board.get("video").active
    monitor.acknowledge(30, source="joystick", now_s=30)
    assert calls == ["reconnect"] and monitor.board.get("video").resolution == "links reopened, waiting for data"
    monitor.evaluate(lost(35), 35, 35)
    assert hub.socket.sent == []  # the reconnect still has time
    clock[0] = 41
    report(hub, "jetson", 41, {"idcs-perception.service": unit_row()}, JETSON_RESTARTABLE)
    report(hub, "pc", 41, {"idcs-sim-runtime.service": unit_row()}, PC_RESTARTABLE)
    monitor.evaluate(lost(41), 41, 41)
    (host, request), = hub.socket.sent
    assert host == "jetson" and request["unit"] == "idcs-perception.service" and request["reason"] == "video"
    assert monitor.board.get("video").resolution == "restarting PERCEPTION on the Jetson"
    # The perception restart did not bring the video back: the SIM renderer is next.
    clock[0] = 87
    report(hub, "jetson", 87, {"idcs-perception.service": unit_row(pid=101)}, JETSON_RESTARTABLE)
    report(hub, "pc", 87, {"idcs-sim-runtime.service": unit_row()}, PC_RESTARTABLE)
    monitor.evaluate(lost(87), 87, 87)
    assert hub.socket.sent[-1] == ("pc", hub.socket.sent[-1][1]) and \
        hub.socket.sent[-1][1]["unit"] == "idcs-sim-runtime.service"
    # The PC helper refuses: it restarted that twice in ten minutes already.
    hub.receive("pc", json.dumps(dict(type="repair_reply_v1", ok=False, limit=True, error="restart limit reached",
                                      unit="idcs-sim-runtime.service",
                                      request_id=hub.socket.sent[-1][1]["request_id"])).encode(), 88)
    clock[0] = 88
    monitor.evaluate(lost(88), 88, 88)
    assert monitor.board.get("video").resolution == "SIM RUNTIME restarted twice already; needs attention"
    # The video comes back: the fault recovers and leaves the board.
    status = live_status(90, state)
    clock[0] = 90
    report(hub, "jetson", 90, {"idcs-perception.service": unit_row(pid=101)}, JETSON_RESTARTABLE)
    report(hub, "pc", 90, {"idcs-sim-runtime.service": unit_row(pid=7)}, PC_RESTARTABLE)
    monitor.evaluate(status, 90, 90)
    assert "video" not in monitor.board.ids() and monitor.board.lamp() == "clear"


def test_a_refused_switch_is_retried_then_its_source_then_perception(tmp_path):
    clock = [0.0]
    hub = hub_at(clock)
    calls = Calls()
    monitor = FaultMonitor(board_with(), repairs=calls.repairs(), started_s=0, hub=hub)
    state = agent_state(source="none", backend="disabled", processing="yolo")
    state["runtime"]["last_requested"] = dict(source="sim", scene="fast", processing="yolo", backend="simulated")
    state["runtime"]["error"] = "incoming resident source not progressing; {}"

    def tick(now):
        clock[0] = now
        report(hub, "jetson", now, {"idcs-perception.service": unit_row()}, JETSON_RESTARTABLE)
        report(hub, "pc", now, {"idcs-sim-runtime.service": unit_row()}, PC_RESTARTABLE)
        monitor.evaluate(live_status(now, state), now, now)

    tick(20.0)
    tick(26.0)
    assert monitor.board.get("source_stalled").active
    monitor.acknowledge(26, source="menu", now_s=26)
    assert calls == [("mode", "sim", "fast")]  # first just ask again: the stream may have been late
    assert monitor.board.get("source_stalled").resolution == "asked for SIM/YOLO again"
    tick(37.0)
    assert hub.socket.sent[-1][0] == "pc" and hub.socket.sent[-1][1]["unit"] == "idcs-sim-runtime.service"
    tick(83.0)
    assert calls[-1] == ("mode", "sim", "fast")
    tick(94.0)
    assert hub.socket.sent[-1][0] == "jetson" and hub.socket.sent[-1][1]["unit"] == "idcs-perception.service"
    tick(140.0)
    assert calls.count(("mode", "sim", "fast")) == 3
    # The switch goes through: the fault recovers.
    state["runtime"]["error"] = None
    state["runtime"]["selection"] = dict(source="sim", scene="fast", backend="simulated")
    tick(142.0)
    assert "source_stalled" not in monitor.board.ids()


def test_standby_or_hardware_requests_are_never_retried(tmp_path):
    calls = Calls()
    monitor = monitor_at(tmp_path, calls)
    state = agent_state(source="none", backend="disabled", processing="yolo")
    state["runtime"]["error"] = "incoming resident source not progressing; {}"
    for requested in (dict(source="none", scene="single", backend="disabled"),
                      dict(source="camera", scene="single", backend="hardware")):
        state["runtime"]["last_requested"] = requested
        monitor.evaluate(live_status(20, state), 20, 0)
        monitor.evaluate(live_status(26, state), 26, 0)
        assert monitor.board.get("source_stalled").active
        monitor._ladders.clear()
        monitor.acknowledge(26, source="menu", now_s=26)
        assert not any(isinstance(c, tuple) and c[0] == "mode" for c in calls)


def test_acknowledging_a_recovered_fault_runs_no_fix(tmp_path):
    clock = [0.0]
    hub = hub_at(clock)
    calls = Calls()
    monitor = FaultMonitor(board_with(), repairs=calls.repairs(), started_s=0, hub=hub)
    state = agent_state(return_route=dict(error="perception RPC deadline"))
    for now in (20.0, 26.0):
        clock[0] = now
        report(hub, "jetson", now, {"idcs-perception.service": unit_row()}, JETSON_RESTARTABLE)
        monitor.evaluate(live_status(now, state), now, now)
    assert monitor.board.get("return_route").active
    state["return_route"] = dict(error=None)
    monitor.evaluate(live_status(28.0, state), 28.0, 28.0)
    assert not monitor.board.get("return_route").active  # recovered, still listed until seen
    monitor.acknowledge(600, source="pc", now_s=600)
    assert hub.socket.sent == [] and calls == []
    assert "return_route" not in monitor.board.ids()


def test_service_reports_crashes_give_ups_and_deliberate_restarts(tmp_path):
    clock = [20.0]
    hub = hub_at(clock)
    board = board_with(tmp_path)
    monitor = FaultMonitor(board, repairs=Calls().repairs(), started_s=0, hub=hub)
    state = agent_state(source="none")
    units = {"idcs-perception.service": unit_row(), "idcs-controller.service": unit_row(pid=200)}
    report(hub, "jetson", 20, units, JETSON_RESTARTABLE)
    report(hub, "pc", 20, {}, PC_RESTARTABLE)
    monitor.evaluate(live_status(20, state), 20, 20)
    # A deliberate restart: new PID, restart count unchanged -> history only.
    units["idcs-perception.service"] = unit_row(pid=101)
    report(hub, "jetson", 21, units, JETSON_RESTARTABLE)
    monitor.evaluate(live_status(21, state), 21, 21)
    assert board.faults() == [] and board.log.tail(1)[0]["text"] == "PERCEPTION restarted"
    # A crash: systemd restarted it.
    units["idcs-perception.service"] = unit_row(pid=102, restarts=1)
    # The controller gave up restarting: it is never restarted automatically.
    units["idcs-controller.service"] = unit_row(active="failed", pid=0)
    report(hub, "jetson", 22, units, JETSON_RESTARTABLE)
    for now in (22, 23):
        clock[0] = now
        monitor.evaluate(live_status(now, state), now, now)
    assert board.get("crash:jetson:idcs-perception.service").text == "PERCEPTION CRASHED"
    stopped = board.get("unit_failed:jetson:idcs-controller.service")
    assert stopped.text == "CONTROLLER STOPPED (gave up restarting)" and stopped.active
    monitor.acknowledge(23, source="joystick", now_s=23)
    assert hub.socket.sent == [] and stopped.resolution == "no automatic fix; see Check"
    assert "crash:jetson:idcs-perception.service" not in board.ids()  # seen; systemd already fixed it


def test_a_service_that_gave_up_is_restarted_once_acknowledged():
    clock = [20.0]
    hub = hub_at(clock)
    monitor = FaultMonitor(board_with(), repairs=Calls().repairs(), started_s=0, hub=hub)
    state = agent_state(source="none")
    report(hub, "pc", 20, {"idcs-pc-mode-agent.service": unit_row(active="failed")}, PC_RESTARTABLE)
    report(hub, "jetson", 20, {}, JETSON_RESTARTABLE)
    monitor.evaluate(live_status(20, state), 20, 20)
    monitor.acknowledge(20, source="joystick", now_s=20)
    (host, request), = hub.socket.sent
    assert (host, request["unit"]) == ("pc", "idcs-pc-mode-agent.service")


def test_a_missing_restart_helper_is_a_warning():
    clock = [20.0]
    hub = hub_at(clock)
    monitor = FaultMonitor(board_with(), repairs=Calls().repairs(), started_s=0, hub=hub)
    report(hub, "jetson", 20, {}, JETSON_RESTARTABLE)
    monitor.evaluate(live_status(20, agent_state(source="none")), 20, 20)
    fault = monitor.board.get("helper_pc")
    assert fault.text == "PC RESTART HELPER NOT CONNECTED" and fault.severity == "warning"
    assert "helper_jetson" not in monitor.board.ids()


# --- restart helper ----------------------------------------------------------------------


class FakeSystemctl:
    def __init__(self):
        self.calls = []

    def __call__(self, argv):
        self.calls.append(list(argv))
        if "show" in argv:
            return ("Id=idcs-perception.service\nActiveState=active\nSubState=running\nResult=success\n"
                    "NRestarts=2\nMainPID=55\n\nId=idcs-bridge.service\nActiveState=failed\n"
                    "SubState=failed\nResult=exit-code\nNRestarts=5\nMainPID=0\n")
        return ""


def repair_policy(**extra):
    from tools.resident_repair import RepairPolicy
    return RepairPolicy.from_mapping(dict(dict(host="jetson", systemctl="system",
                                               watch=["idcs-perception.service", "idcs-bridge.service"],
                                               restart=["idcs-perception.service"]), **extra))


def test_restart_helper_never_restarts_the_motor_path():
    import pytest
    for unit in ("idcs-bridge.service", "idcs-serial.service", "idcs-controller.service", "idcs-manual.service"):
        with pytest.raises(ValueError, match="may not restart"):
            repair_policy(watch=[unit], restart=[unit])
    from tools.resident_repair import RepairService
    run = FakeSystemctl()
    service = RepairService(repair_policy(), run=run)
    assert service.restart("idcs-bridge.service")["error"] == "not restartable here"
    assert not any("restart" in call for call in run.calls)


def test_restart_helper_reports_units_and_limits_restarts():
    from tools.resident_repair import RepairService
    clock = [0.0]
    run = FakeSystemctl()
    service = RepairService(repair_policy(), run=run, clock=lambda: clock[0])
    status = service.status()
    assert status["units"]["idcs-perception.service"] == dict(active="active", sub="running", result="success",
                                                              restarts=2, pid=55)
    assert status["units"]["idcs-bridge.service"]["active"] == "failed"
    assert run.calls[0][:2] == ["systemctl", "show"]  # reading needs no sudo
    assert service.restart("idcs-perception.service", "video")["ok"]
    assert run.calls[-2:] == [["sudo", "-n", "systemctl", "reset-failed", "idcs-perception.service"],
                              ["sudo", "-n", "systemctl", "restart", "--no-block", "idcs-perception.service"]]
    assert service.restart("idcs-perception.service")["ok"]
    refused = service.restart("idcs-perception.service")
    assert refused["limit"] and not refused["ok"]
    clock[0] = 601
    assert service.restart("idcs-perception.service")["ok"]


def test_restart_helper_dials_the_pi_hub_and_restarts_on_request():
    import threading
    import zmq
    from rpi.display.repair_hub import RepairHub
    from tools.resident_repair import RepairService, serve

    ctx = zmq.Context()
    hub = RepairHub.bind(ctx, "tcp://127.0.0.1:*")
    endpoint = hub.socket.getsockopt_string(zmq.LAST_ENDPOINT)
    run = FakeSystemctl()
    stop = threading.Event()
    worker = threading.Thread(target=serve, args=(RepairService(repair_policy(), run=run), endpoint, stop),
                              kwargs=dict(context=ctx, report_s=0.1))
    worker.start()
    try:
        import time
        deadline = time.monotonic() + 5
        while hub.report("jetson") is None and time.monotonic() < deadline:
            hub.poll()
            time.sleep(0.02)
        assert hub.report("jetson").restartable == ("idcs-perception.service",)
        request_id, error = hub.restart("jetson", "idcs-perception.service", "video")
        assert error is None
        while not hub.replies and time.monotonic() < deadline:
            hub.poll()
            time.sleep(0.02)
        reply, = hub.take_replies()
        assert reply["ok"] and reply["request_id"] == request_id and reply["host"] == "jetson"
        assert ["sudo", "-n", "systemctl", "restart", "--no-block", "idcs-perception.service"] in run.calls
        assert hub.restart("pc", "idcs-ui.service", "x")[1] == "pc restart helper not connected"
    finally:
        stop.set()
        worker.join(5)
        hub.close()
        ctx.term()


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
    display.hud_renderer = NS(render=lambda *args, **kwargs: [], elements=(), feedforward="")
    display.video = NS(frame_size=(1280, 720), set_overlay=Mock(), recovery_status=lambda: dict(state="live"))
    display._boxes = lambda: ()
    display._drawn_key = None
    display.render_ms = deque(maxlen=3)
    display.faults.board.condition("video", True, "VIDEO LOST", now_s=1, wall_s=0, severity="critical")
    with patch("rpi.operator_display.render", return_value=[]) as render:
        display._draw(5.0)
    alerts, fault = render.call_args.kwargs["alerts"], render.call_args.kwargs["fault"]
    assert fault.text == "VIDEO LOST - CLICK: RECONNECT" and fault.lamp == "ack"
    assert "VIDEO LOST" not in alerts  # the fault line already says it
    items = display._fault_items()
    assert items[0].label == "Panel lights" and items[0].key == "panel_lights"
    assert items[1].label == "Acknowledge & retry fixes" and items[1].value == "1"
    assert items[2].title == "* VIDEO LOST" and "State     ACTIVE, not acknowledged" in items[2].lines()
    items[1].run()
    assert display.faults.board.lamp() == "active"
    assert display.status.current_notice(display.status.notice_until_s - 1).startswith("Acknowledged 1")


# --- the same faults on the PC --------------------------------------------------------------


def test_pc_k_key_is_a_fault_acknowledgement_not_a_menu_key():
    from rpi.display.menu_link import FAULT_ACK, cv_key_name, key_event
    assert cv_key_name(ord("k")) == cv_key_name(ord("K")) == "ack"
    assert key_event("ack", text_entry=False) == key_event("ack", text_entry=True) == FAULT_ACK


def test_fault_state_travels_in_the_menu_view():
    import pytest
    from rpi.display.menu_link import VIEW_TYPE, parse_view, view_payload
    faults = dict(type="fault_lamp_v1", lamp="ack", count=2, unacknowledged=1,
                  banner="MODE LOST IN RESTART: was SIM/ROI (+1) - CLICK TO ACK")
    remote = parse_view(dict(view_payload(None, notice=None, faults=faults), type=VIEW_TYPE))
    assert remote.faults == dict(banner=faults["banner"], lamp="ack", count=2, unacknowledged=1,
                                 maintenance=False)
    assert parse_view(dict(view_payload(None, notice=None), type=VIEW_TYPE)).faults is None  # older display
    bad = dict(view_payload(None, notice=None, faults=dict(faults, lamp="ack")), type=VIEW_TYPE)
    bad["faults"]["lamp"] = "panic"
    with pytest.raises(ValueError, match="faults"):
        parse_view(bad)


def test_display_acknowledges_from_the_pc_and_publishes_its_faults():
    from types import SimpleNamespace as NS
    from rpi.display.menu_link import FAULT_ACK
    from rpi.operator_display import OperatorDisplay
    display = OperatorDisplay.__new__(OperatorDisplay)
    display.status = SystemStatus()
    display.faults = FaultMonitor(board_with(), repairs=Calls().repairs(), started_s=0)
    display.faults.board.event("jetson_restart", "JETSON REBOOTED", now_s=1, wall_s=1, severity="critical")
    display.menu_link = NS(poll=lambda **kwargs: [FAULT_ACK], panel_input=None, panel_received_s=None)
    display.remote_panel_pub = None
    display._text_entry = lambda: False
    display._handle_navigation = lambda event: (_ for _ in ()).throw(AssertionError("not a menu key"))
    display._remote_menu_keys()
    assert display.faults.board.faults() == []  # an event leaves once acknowledged
    assert display.status.current_notice(display.status.notice_until_s - 1) == "Acknowledged 1 from the PC"


def test_pc_draws_the_banner_and_blinks_like_the_panel_light():
    from pc.fault_banner import banner_text, fault_line, lamp_lit
    from rpi.display.render import FaultLine, render
    faults = dict(banner="VIDEO LOST - CLICK TO ACK", lamp="ack", count=1, unacknowledged=1)
    assert banner_text(faults) == "VIDEO LOST - K TO ACK"
    assert [lamp_lit("ack", t) for t in (0.0, .9, 1.1, 2.0)] == [True, True, False, True]
    assert lamp_lit("active", 0.0) and lamp_lit("active", 3.3) and not lamp_lit("clear", 0)
    assert fault_line(faults) == FaultLine("VIDEO LOST - K TO ACK", "ack")
    assert fault_line(dict(faults, lamp="clear")) is None and fault_line(None) is None
    assert fault_line(dict(faults, lamp="clear", maintenance=True)).maintenance
    lit, dark = (render(1280, 720, bar=None, alerts=[], menu=None, fault=fault_line(faults), fault_lit=on)
                 for on in (True, False))
    assert len(lit) == len(dark) == 1 and lit[0].data != dark[0].data  # the dot blinks


def test_quiet_mutes_the_red_pattern_and_the_yellow_relay_but_not_estop():
    lamp = FaultLamp(stale_s=0.5)
    lamp.observe(json.dumps(dict(type="fault_lamp_v1", lamp="ack", quiet=True)), 1.0)
    assert lamp.quiet(1.2) and not any(lamp.red(1.0 + t / 100) for t in range(0, 40))
    assert not lamp.quiet(2.0)  # a stale lease is not quiet: the display is not saying so
    assert not lamp.observe(json.dumps(dict(type="fault_lamp_v1", lamp="ack", quiet="yes")), 3.0)

    fake = FakeGPIO()
    sys.modules["RPi"] = types.SimpleNamespace(GPIO=fake)
    sys.modules["RPi.GPIO"] = fake
    switch = ManualSwitchIO(
        enabled=True, poll_dt=0.005, debounce_s=0.0,
        gpio_config={"inputs": {"control_switch": 5, "emergency": 6},
                     "outputs": {"red_light": 24, "yellow_light": 23, "green_light": 18},
                     "input_pull": "up", "input_pulls": {"control_switch": "down"},
                     "input_active_levels": {"emergency": "high"},
                     "input_modes": {"control_switch": "latch"}, "output_active_level": "low"},
        log=logging.getLogger("test"))
    fake.inputs = {5: fake.LOW, 6: fake.LOW}
    assert switch.setup()
    switch.set_indicators(IndicatorState(yellow_light=True))
    switch.update()
    assert fake.outputs[23] == fake.LOW  # active-low: yellow on
    switch.quiet_lights = True
    switch.update()
    assert fake.outputs[23] == fake.HIGH  # muted relay
    assert switch.indicators.yellow_light  # still reported: motor feedback available
    fake.inputs[6] = fake.HIGH  # E-stop
    switch.update()
    assert fake.outputs[24] == fake.LOW  # E-stop still lights red while quiet


def test_optional_pc_absence_has_no_fault_banner_or_lamp_in_standalone(tmp_path):
    monitor = monitor_at(tmp_path, Calls())
    offline = dict(pc_online=False, pc_connected=False, clock_peer_online=False,
                   auxiliary=dict(hosts=dict(pc=dict(recording=None, error="PC offline"))))
    for now, source in ((20, "none"), (30, "none"), (40, "camera"), (50, "camera")):
        state = agent_state(source=source, backend="disabled", **offline)
        monitor.evaluate(live_status(now, state), now, now)
        assert monitor.board.ids() == ()
        assert monitor.banner() is None
        assert monitor.lamp_message()["lamp"] == "clear"

    state = agent_state(source="sim", **offline)
    monitor.evaluate(live_status(60, state), 60, 60)
    assert {"pc_link", "clock_link"} <= set(monitor.board.ids())
    assert monitor.lamp_message()["lamp"] == "ack"


def applied_standby(**extra):
    state = agent_state(source="none", backend="disabled", **extra)
    state["runtime"].update(revision=2, inhibited=True, last_requested={"source": "none"})
    return state


def test_planned_release_parks_prior_camera_without_a_lost_mode_fault(tmp_path):
    monitor = monitor_at(tmp_path, Calls())
    monitor.evaluate(live_status(20, agent_state(source="camera", backend="disabled")), 20, 0)
    monitor.set_maintenance({"release": "resident-51-sealed"}, 21)
    monitor.set_maintenance(None, 22)
    state = applied_standby(pid=11, root="/r/resident-51")
    monitor.evaluate(live_status(23, state), 23, 23)
    assert monitor.board.ids() == () and monitor.board.lamp() == "clear"
    assert json.loads(monitor.state_path.read_text())["applied"] is None


def test_explicit_standby_retires_last_mode_but_unplanned_update_does_not(tmp_path):
    monitor = monitor_at(tmp_path, Calls())
    monitor.evaluate(live_status(20, agent_state(source="camera", backend="disabled")), 20, 0)
    monitor.evaluate(live_status(21, applied_standby()), 21, 0)
    monitor.evaluate(live_status(22, agent_state(source="none", pid=11)), 22, 0)
    assert monitor.board.get("mode_lost") is None

    monitor.evaluate(live_status(23, agent_state(source="camera", backend="disabled", pid=11)), 23, 0)
    monitor.evaluate(live_status(24, applied_standby(pid=12, root="/r/resident-52")), 24, 0)
    assert monitor.board.get("mode_lost").active
