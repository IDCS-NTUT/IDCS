import json
from pathlib import Path

from tools import hil_grant_draft as tool

ENV = (Path(__file__).resolve().parents[1] / "deploy/hil/envelope-yaw-b-20261123.json").read_text()
OWNER = dict(real_capable=True, bridge_session="bridge", panel_session="panel", token=dict(coordinator_session="coord"))
ATTEST = dict(wiring=True, motors=True, stop=True)


def build(**changes):
    kw = dict(boot_id="boot", owner=OWNER, serial=dict(serial_session="serial"), envelope_text=ENV,
              digests=("a" * 64,), sources=("sim",), calibration="c" * 64, qualification="d" * 64,
              attest=ATTEST, minutes=50, now_ns=10)
    kw.update(changes)
    return tool.assemble(**kw)


def test_complete_inputs_give_a_valid_grant_bound_to_the_live_sessions():
    grant, missing = build()
    assert missing == [] and grant["panel_session"] == "panel" and grant["coordinator_session"] == "coord"
    assert grant["envelope"]["axes"][1]["address"] == 3 and grant["expires_ns"] - grant["issued_ns"] == 50 * 60e9


def test_gaps_are_reported_not_filled():
    _g, missing = build(owner=dict(OWNER, real_capable=False, panel_session=None), serial=None,
                        attest=dict(ATTEST, stop=False))
    text = " ".join(missing)
    assert "not HIL-capable" in text and "panel_session" in text and "serial_session" in text and "attestations" in text


def test_owner_status_reports_the_panel_session(monkeypatch):
    from tests import test_resident_hil as hil
    from jetson.motion.runtime import OwnerCommand
    f = hil.fixture(monkeypatch)
    hil.physical(f)
    status = f.bridge.handle(OwnerCommand(request_id="s", phase="status"), now_ns=f.now[0])
    assert status["panel_session"] == "panel"


def test_coordinator_session_from_operator_status_when_owner_has_no_token():
    grant, missing = build(owner=dict(OWNER, token=None), coordinator_session="from-operator")
    assert missing == [] and grant["coordinator_session"] == "from-operator"
