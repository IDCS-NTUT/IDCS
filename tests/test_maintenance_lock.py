"""Operator inputs are locked while a release installs (rpi.display.maintenance)."""
import json
from types import SimpleNamespace as NS


from rpi.display import maintenance as lock
from rpi.display.faults import FaultMonitor
from rpi.display.menu_link import FAULT_ACK, VIEW_TYPE, parse_view, view_payload
from rpi.display.status import SystemStatus
from tests.test_faults import Calls, agent_state, board_with, live_status


def write(path, **fields):
    path.write_text(json.dumps(dict(dict(type=lock.LEASE_TYPE, release="resident-20261026-56",
                                         action="activate", until_wall_s=1000.0), **fields)))


def test_only_a_live_well_formed_lease_counts(tmp_path):
    path = tmp_path / lock.LEASE_NAME
    assert lock.lease_path(tmp_path / "faults.jsonl") == path
    assert lock.read_lease(path, 900) is None  # no file
    write(path)
    assert lock.read_lease(path, 900) == dict(release="resident-20261026-56", action="activate", until_wall_s=1000.0)
    assert lock.banner(lock.read_lease(path, 900)) == "INSTALLING resident-20261026-56: INPUTS LOCKED"
    assert lock.read_lease(path, 1000) is None  # expired: a dead install cannot keep it locked
    write(path, until_wall_s=900 + lock.MAX_LEASE_S + 1)
    assert lock.read_lease(path, 900) is None  # too far ahead to believe
    for bad in (dict(type="other"), dict(action="reboot"), dict(release=""), dict(until_wall_s="soon")):
        write(path, **bad)
        assert lock.read_lease(path, 900) is None
    path.write_text("{")
    assert lock.read_lease(path, 900) is None
    write(path, action="rollback")
    assert lock.banner(lock.read_lease(path, 900)).startswith("ROLLING BACK")


def test_monitor_raises_nothing_and_fixes_nothing_while_locked_then_settles(tmp_path):
    calls = Calls()
    monitor = FaultMonitor(board_with(), repairs=calls.repairs(), started_s=0)
    lease = dict(release="r56", action="activate", until_wall_s=1e12)
    monitor.set_maintenance(lease, 20.0)
    silent = live_status(20, agent_state())
    silent.video.last_s = silent.perception.last_s = silent.panel.last_s = 0  # services stopped
    for now in (20.0, 30.0, 60.0):
        monitor.evaluate(silent, now, now)
    assert monitor.board.faults() == [] and monitor.lamp_message()["lamp"] == "clear"
    # A joystick click during the install is never counted afterwards.
    assert not monitor.on_panel(dict(fault_ack=dict(session="r", count=0)), 61, 61)
    assert not monitor.on_panel(dict(fault_ack=dict(session="r", count=3)), 62, 62)
    assert monitor.acknowledge(62, source="pc", now_s=62) == [] and calls == []
    monitor.set_maintenance(None, 70.0)
    monitor.evaluate(silent, 75.0, 75.0)
    assert monitor.board.faults() == []  # links get the startup grace after an install
    assert not monitor.on_panel(dict(fault_ack=dict(session="r", count=3)), 76, 76)
    monitor.evaluate(silent, 85.0, 85.0)
    monitor.evaluate(silent, 87.0, 87.0)
    assert "panel_link" in monitor.board.ids()  # still silent after the grace: a real fault


def test_display_ignores_keys_and_pc_ack_and_says_why():
    from rpi.operator_display import OperatorDisplay
    display = OperatorDisplay.__new__(OperatorDisplay)
    display.status = SystemStatus()
    display.faults = FaultMonitor(board_with(), repairs=Calls().repairs(), started_s=0)
    display.faults.board.event("jetson_restart", "JETSON REBOOTED", now_s=1, wall_s=1, severity="critical")
    display.maintenance = dict(release="r56", action="activate", until_wall_s=1e12)
    display._locked_notice_s = 0.0
    display.faults.set_maintenance(display.maintenance, 1.0)
    display.menu_link = NS(poll=lambda **kwargs: [FAULT_ACK, "up"], panel_input=None, panel_received_s=None)
    display.remote_panel_pub = None
    display._text_entry = lambda: False
    display.roi_editor = NS(active=True)  # would be reached by a key that got through
    display._remote_menu_keys()
    assert len(display.faults.board.faults()) == 1  # not acknowledged
    assert display.status.current_notice(display.status.notice_until_s - 1) == "INSTALLING r56: INPUTS LOCKED"


def test_pc_shows_the_install_banner_without_a_dot():
    from pc.fault_banner import fault_line
    from rpi.display.render import render
    faults = dict(banner="INSTALLING r56: INPUTS LOCKED", lamp="clear", count=0, unacknowledged=0, maintenance=True)
    remote = parse_view(dict(view_payload(None, notice=None, faults=faults), type=VIEW_TYPE))
    assert remote.faults["maintenance"] is True
    line = fault_line(remote.faults)
    assert line is not None and line.maintenance and line.lamp == "clear"
    assert len(render(1280, 720, bar=None, alerts=[], menu=None, fault=line)) == 1
