"""Recording indicator on the Pi status bar, Pi alerts and the PC copy."""
import pytest

from rpi.display.menu_link import VIEW_TYPE, parse_view, view_payload
from rpi.display.render import AMBER, DIM, RED, _field_colour
from rpi.display.status import SystemStatus

HEALTHY = dict(jetson=dict(recording=True, healthy=True, error=None), pc=dict(recording=True, healthy=True, error=None))


def indicator(**state):
    status = SystemStatus()
    status.on_agent(state, 1.0)
    return status.recording_indicator(1.1), status


@pytest.mark.parametrize("state,expected", [
    (dict(recording=True, auxiliary=dict(hosts=HEALTHY)), ("● REC", "on")),
    (dict(recording=False, auxiliary=dict(hosts={})), ("REC OFF", "off")),
    (dict(recording=None, auxiliary=dict(hosts={})), ("REC ?", "unknown")),
    (dict(recording=None, auxiliary=dict(busy="recording", hosts={})), ("REC ...", "unknown")),
    (dict(recording=True, auxiliary=dict(hosts=dict(HEALTHY, pc=dict(recording=True, healthy=False, error="disk full")))),
     ("REC FAULT: pc", "fault")),
    (dict(recording=None, auxiliary=dict(hosts=dict(jetson=dict(recording=True), pc=dict(recording=False)))),
     ("REC PARTIAL: jetson on", "fault")),
])
def test_indicator_follows_the_confirmed_state(state, expected):
    assert indicator(**state)[0] == expected


def test_faults_raise_an_alert_and_a_silent_agent_is_unknown():
    (text, level), status = indicator(recording=None, auxiliary=dict(hosts=dict(jetson=dict(recording=True))))
    assert text in status.alerts(1.1)
    assert "REC" not in " ".join(indicator(recording=True, auxiliary=dict(hosts=HEALTHY))[1].alerts(1.1))
    assert status.recording_indicator(30.0) == ("REC ?", "unknown")
    assert status.agent_text(1.1).endswith("REC PARTIAL: jetson on")


def test_status_bar_colours_and_pc_copy():
    assert _field_colour("sim ● REC") == RED and _field_colour("sim REC ?") == AMBER
    assert _field_colour("sim REC OFF") == DIM
    remote = parse_view(dict(view_payload(None, notice=None, recording=("● REC", "on")),
                             type=VIEW_TYPE, last_key=None))
    assert remote.recording == ("● REC", "on")
    assert parse_view(dict(view_payload(None, notice=None), type=VIEW_TYPE, last_key=None)).recording is None
    with pytest.raises(ValueError):
        parse_view(dict(view_payload(None, notice=None, recording=("x", "loud")), type=VIEW_TYPE, last_key=None))
