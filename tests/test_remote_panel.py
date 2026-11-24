"""PC panel window -> Pi panel runtime: gate, E-stop latch, merge, link and window model."""
import json
import time
from types import SimpleNamespace as NS

import pytest
import zmq

from pc.panel_window import F_KEYS, PanelModel, STICK_CENTER, STICK_RADIUS, SWITCHES, ESTOP, FIRE
from rpi.display.menu_link import VIEW_TYPE, panel_feedback, parse_view, view_payload
from rpi.remote_panel import (INPUT_TYPE, PanelInput, RemotePanelMerge, gate, input_message, parse_input)
from tests.test_menu_link import ctx, link  # noqa: F401  (fixture)

SIM = NS(backend="simulated")
ON = PanelInput(control=True, auto=True, safety=True, manual=False, fire=True, joystick=(0.5, -0.25))
TAKE = PanelInput(control=True, manual=True)  # matches PHYSICAL: a bumpless take
PHYSICAL = dict(manual=True, emergency=False, auto=False, auto_valid=False, safety=False, safety_valid=False,
                fire=False, joystick=(0.1, 0.2), max_rate_rad_s=1.0, hardware_live=False)


def message(state=ON, *, now=10.0, received=10.0, selection=SIM, status=9.0):
    return gate(state, received, now, selection=selection, status_received_s=status)


def merged(merge, **changes):
    return merge.merge(time.monotonic_ns(), **dict(PHYSICAL, **changes))


def observe(merge, raw_message):
    raw_message = dict(raw_message, mono_ns=time.monotonic_ns())
    return merge.observe(json.dumps(raw_message), time.monotonic_ns())


# --- gate (display) ----------------------------------------------------------

def test_pc_counts_with_control_on_and_fresh_pc_real_backend_included():
    """User 2026-11-23: the PC panel backs up the physical one, real motors included."""
    assert message()["in_control"] and message()["reason"] is None
    assert message(selection=NS(backend="disabled"))["in_control"]
    assert message(selection=NS(backend="real"))["in_control"]
    cases = {"PC control off": dict(state=PanelInput(auto=True)),
             "PC panel not connected": dict(received=9.0),
             "coordinator state unknown": dict(status=1.0)}
    for reason, change in cases.items():
        result = message(**change)
        assert not result["in_control"] and result["reason"] == reason, reason
    assert message(selection=None)["reason"] == "coordinator state unknown"


def test_a_silent_pc_keeps_its_last_estop_but_is_not_connected():
    result = message(PanelInput(estop=True), received=9.0)
    assert result["estop"] and not result["connected"] and not result["in_control"]
    assert not message(None, received=None)["estop"]


def test_input_validation():
    assert parse_input(input_message("s", 1, ON)) == ON
    good = input_message("s", 1, ON)
    for change in (dict(type="x"), dict(auto=1), dict(control=None), dict(joystick=[2, 0]),
                   dict(joystick=[0]), dict(joystick=[float("nan"), 0]), dict(joystick=[True, 0])):
        with pytest.raises(ValueError):
            parse_input(dict(good, **change))


# --- merge (runtime) -----------------------------------------------------------

def test_pc_estop_latches_until_a_connected_release():
    merge = RemotePanelMerge()
    assert observe(merge, message(PanelInput(estop=True)))
    assert merged(merge).emergency and merged(merge).status["estop"]
    observe(merge, message(PanelInput(estop=False), received=9.0))  # silent PC: not a release
    assert merged(merge).emergency
    merge.latest = None  # display silent too
    assert merged(merge).emergency
    assert observe(merge, message(PanelInput(estop=False, control=False)))  # connected release
    assert not merged(merge).emergency
    assert merged(merge, emergency=True).emergency  # physical E-stop untouched


def take(merge):
    observe(merge, message(TAKE))
    assert merged(merge).status["in_control"]


def test_pc_takes_control_only_when_its_switches_match_the_panel():
    merge = RemotePanelMerge()
    assert merged(merge).manual is True and merged(merge).joystick == (0.1, 0.2)  # no PC: physical
    observe(merge, message())  # PC switches differ from the panel: no jump, no control
    result = merged(merge)
    assert not result.status["in_control"] and (result.manual, result.auto) == (True, False)
    assert result.status["reason"] == "set PC MANUAL, FIRE CTRL, SAFETY, FIRE to match the panel"
    observe(merge, message(PanelInput(control=True, manual=True, joystick=(0.3, 0.0))))
    assert merged(merge).status["reason"] == "centre the PC joystick"
    take(merge)
    observe(merge, message())
    result = merged(merge)
    assert (result.manual, result.auto, result.auto_valid, result.safety, result.fire) == (False, True, True, True, True)
    assert result.joystick == (0.5, -0.25) and result.status["in_control"]
    observe(merge, message(PanelInput(control=True, auto=True, joystick=(0.0, 0.0))))
    assert merged(merge).joystick == (0.0, 0.0)  # PC in control: only the PC stick counts (2026-11-24)


def test_given_back_controls_wait_for_their_physical_switch():
    merge = RemotePanelMerge()
    take(merge)
    observe(merge, message(PanelInput(control=True, manual=False, auto=True, safety=True, fire=True)))
    merged(merge)
    observe(merge, message(PanelInput(control=False)))  # PC gives control back
    result = merged(merge)
    # manual keeps the PC's OFF; AUTO/SAFETY/FIRE go to the physical OFF at once; stick still.
    assert not result.status["in_control"]
    assert (result.manual, result.auto, result.safety, result.fire) == (False, False, False, False)
    assert result.joystick == (0.0, 0.0)
    assert result.status["pending"] == ["MANUAL OFF", "centre joystick"]
    assert merged(merge, manual=False, joystick=(0.0, 0.0)).status["pending"] == []
    result = merged(merge, manual=True, auto=True)  # picked up: the physical panel counts again
    assert (result.manual, result.auto, result.joystick) == (True, True, (0.1, 0.2))


def test_a_switch_left_on_does_not_turn_its_control_on_after_a_give_back():
    merge = RemotePanelMerge()
    take(merge)
    observe(merge, message(PanelInput(control=False)))
    result = merged(merge, auto=True, safety=True, fire=True, joystick=(0.0, 0.0))
    assert (result.auto, result.safety, result.fire) == (False, False, False)
    assert result.status["pending"] == ["FIRE CTRL OFF", "SAFETY OFF", "release FIRE"]
    merged(merge, auto=False, safety=True, fire=False, joystick=(0.0, 0.0))
    result = merged(merge, auto=True, safety=True, fire=False, joystick=(0.0, 0.0))
    assert (result.auto, result.safety) == (True, False) and result.status["pending"] == ["SAFETY OFF"]


def test_a_link_blip_gives_back_and_the_unchanged_pc_takes_again():
    merge = RemotePanelMerge(stale_s=0.05)
    take(merge)
    time.sleep(0.08)
    result = merged(merge)
    assert not result.status["in_control"] and result.manual is True and result.joystick == (0.0, 0.0)
    take(merge)  # the panel kept the PC's values, so they still match


def test_live_motors_keep_pc_control_but_a_stale_pc_drops_it_and_fire_ctrl_with_it():
    merge = RemotePanelMerge(stale_s=0.05)
    observe(merge, message(TAKE, selection=NS(backend="real")))     # bumpless take with real motors
    result = merged(merge, hardware_live=True)
    assert result.status["in_control"]             # real motors live: the PC still counts
    observe(merge, message(PanelInput(control=True, manual=True, auto=True), selection=NS(backend="real")))
    assert merged(merge, hardware_live=True).auto is True
    time.sleep(0.08)
    result = merged(merge, hardware_live=True)
    assert not result.status["in_control"] and result.auto is False  # silent PC: FIRE CTRL off at once
    result = merged(merge)
    assert not result.status["in_control"] and result.status["reason"] == "PC panel not connected"


def test_runtime_refuses_bad_old_or_inconsistent_messages():
    merge = RemotePanelMerge()
    now = time.monotonic_ns()
    assert not merge.observe(json.dumps(dict(message(), mono_ns=now - 10**9)), now)    # stale
    assert not merge.observe(json.dumps(dict(message(), mono_ns=now + 10**9)), now)    # future
    assert not merge.observe(json.dumps(dict(message(), mono_ns=now, auto="yes")), now)
    assert not merge.observe(json.dumps(dict(message(), mono_ns=now, connected=False)), now)
    assert not merge.observe(b"not json", now)
    assert merge.refused == 5 and merge.latest is None
    assert merge.observe(json.dumps(dict(message(), mono_ns=now)), now)
    assert not merge.observe(json.dumps(dict(message(), mono_ns=now - 1)), now)  # out of order


# --- link ----------------------------------------------------------------------

def test_panel_state_crosses_the_menu_link_without_menu_events(ctx):
    server, client = link(ctx)
    deadline = time.monotonic() + 2
    while server.panel_input is None and time.monotonic() < deadline:
        client.send_panel(ON)
        assert server.poll(text_entry=False, now_s=time.monotonic()) == []
        time.sleep(.01)
    assert server.panel_input == ON and server.panel_accepted >= 1
    assert server.accepted == 0 and server.last_key is None  # not a key, no key ack
    raw = client.keys
    raw.send(json.dumps(input_message(client.panel_session, 1, PanelInput(estop=True))).encode())
    time.sleep(.05)
    server.poll(text_entry=False, now_s=time.monotonic())
    assert server.panel_input == ON and server.refused["panel replay"] == 1


def test_panel_from_another_address_is_refused(ctx):
    server, client = link(ctx, peers=("192.0.2.9",))
    for _ in range(20):
        client.send_panel(ON)
        server.poll(text_entry=False, now_s=time.monotonic())
        time.sleep(.01)
    assert server.panel_input is None and server.refused["peer"] >= 1


def test_view_carries_the_pi_panel_state_back():
    state = dict(type="PanelState", emergency=False, manual_active=False, control_cmd_enabled=True,
                 fire_arm=True, fire=False, lamp_outputs=dict(fire_control_lamp=True, safety_lamp=False,
                 green_light=True, yellow_light=False, red_light=True), remote_panel=dict(connected=True, in_control=True, reason=None,
                 estop=False, pending=["MANUAL ON"]))
    feedback = panel_feedback("ARMED", state)
    remote = parse_view(dict(view_payload(None, notice=None, panel=feedback), type=VIEW_TYPE, last_key=None))
    assert remote.panel == feedback and remote.panel["lamps"] == dict(fire_control_lamp=True, safety_lamp=False,
                                                                     green_light=True,yellow_light=False,red_light=True)
    assert parse_view(dict(view_payload(None, notice=None), type=VIEW_TYPE, last_key=None)).panel is None
    for bad in (dict(feedback, auto="on"), dict(feedback, lamps={}), dict(feedback, remote=None),
                dict(feedback, remote=dict(feedback["remote"], pending="MANUAL ON"))):
        with pytest.raises(ValueError):
            parse_view(dict(view_payload(None, notice=None, panel=bad), type=VIEW_TYPE, last_key=None))


# --- PC window model -------------------------------------------------------------

def test_window_switches_keys_fire_and_stick():
    model = PanelModel()
    f1 = next(code for code, name in F_KEYS.items() if name == "F1")
    assert model.key(f1, 0.0) and not model.switches["auto"]  # following the Pi: PC control is off
    model.toggle("control", 0.0)
    assert model.key(f1, 0.0) and model.switches["auto"]
    assert model.key(f1, 0.1) and model.switches["auto"]  # auto-repeat does not flip it back
    assert model.key(f1, 0.5) and not model.switches["auto"]
    assert not model.key(65362, 0.0)  # arrows stay menu keys
    rect = SWITCHES["control"][2]
    model.mouse("down", rect.x + 1, rect.y + 1, 1.0)
    assert not model.switches["control"]
    model.mouse("down", rect.x + 1, rect.y + 1, 1.5)
    assert model.switches["control"]
    model.mouse("down", ESTOP.x + 1, ESTOP.y + 1, 2.0)
    assert model.state(2.0).estop
    model.mouse("down", FIRE.x + 1, FIRE.y + 1, 3.0)
    assert model.fire(9.0)
    model.mouse("up", 0, 0, 9.0)
    assert not model.fire(9.0)
    model.key(ord("f"), 10.0)
    assert model.fire(10.1) and not model.fire(10.4)
    model.mouse("down", STICK_CENTER[0] + 3 * STICK_RADIUS // 4, STICK_CENTER[1], 11.0)
    assert model.joystick(11.0) == pytest.approx((0.75, 0.0), abs=.02)
    model.mouse("move", STICK_CENTER[0], STICK_CENTER[1] - 5 * STICK_RADIUS, 11.0)
    assert model.joystick(11.0) == pytest.approx((0.0, 1.0))
    model.mouse("up", 0, 0, 11.0)
    assert model.joystick(11.0) == (0.0, 0.0)


def test_window_follows_the_pi_until_pc_control_is_on():
    model = PanelModel()
    pi = dict(manual=True, auto=False, safety=True, fire=False, estop=False)
    model.follow(pi)
    assert (model.switches["manual"], model.switches["safety"]) == (True, True)
    model.toggle("control", 0.0)  # the take request now matches the Pi
    model.follow(dict(pi, manual=False))
    assert model.switches["manual"] and model.state(0.0) == PanelInput(control=True, manual=True, safety=True)


def test_window_sends_on_change_and_every_50_ms():
    model = PanelModel()
    assert model.due(0.0, None)
    sent = model.state(0.0)
    assert not model.due(0.03, sent)
    assert model.due(0.06, sent)
    model.toggle("estop", 0.07)
    assert model.due(0.075, sent)


# --- display end to end -----------------------------------------------------------

def test_display_forwards_the_gated_panel_to_the_runtime(ctx):
    from rpi.operator_display import OperatorDisplay
    display = OperatorDisplay.__new__(OperatorDisplay)
    display.menu_link, client = link(ctx)
    display.config_menu = NS(active=False, screen="root")
    resident = NS(selection=SIM, status_received_s=time.monotonic())
    display.hud_state = NS(resident=resident)
    display.remote_panel_pub = ctx.socket(zmq.PUB)
    display.remote_panel_pub.bind("tcp://127.0.0.1:*")
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt_string(zmq.SUBSCRIBE, "")
    sub.connect(display.remote_panel_pub.getsockopt_string(zmq.LAST_ENDPOINT))
    merge = RemotePanelMerge()

    def run(state, until):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            client.send_panel(state)
            display._remote_menu_keys()
            try:
                raw = sub.recv(zmq.NOBLOCK)
            except zmq.Again:
                time.sleep(.01)
                continue
            merge.observe(raw, time.monotonic_ns())
            if until(json.loads(raw)):
                return json.loads(raw)
            time.sleep(.01)
        raise AssertionError("no matching remote panel message")

    run(PanelInput(control=True), lambda m: m["in_control"])
    assert merged(merge, manual=False).status["in_control"]
    result = run(ON, lambda m: m["auto"])
    assert merged(merge, manual=False).auto is True
    resident.selection = NS(backend="real")
    result = run(ON, lambda m: m["backend"] == "real")
    assert result["in_control"] and merged(merge, manual=False).auto is True   # real motors: PC still drives
    run(PanelInput(estop=True), lambda m: m["estop"])
    assert merged(merge).emergency
    display.remote_panel_pub.close(0)
    sub.close(0)


# --- the real Pi runtime process (stub I2C, no GPIO) ----------------------------

def test_runtime_process_merges_the_gated_pc_panel_into_panel_state(tmp_path, ctx):
    import os
    import signal
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "smbus.py").write_text(
        "class SMBus:\n    def __init__(self, bus): pass\n"
        "    def write_byte(self, *a): raise OSError('no ADC in test')\n"
        "    def read_byte(self, *a): raise OSError('no ADC in test')\n"
        "    def read_byte_data(self, *a): raise OSError('no ADC in test')\n")
    remote = ctx.socket(zmq.PUB)
    remote_port = remote.bind_to_random_port("tcp://127.0.0.1")
    panel = ctx.socket(zmq.SUB)
    panel.setsockopt_string(zmq.SUBSCRIBE, "")
    panel_port = panel.bind_to_random_port("tcp://127.0.0.1")
    panel.unbind(panel.getsockopt_string(zmq.LAST_ENDPOINT))
    extra = tmp_path / "remote.yaml"
    extra.write_text(f'rpi:\n  operator_display:\n    remote_panel_endpoint: "tcp://127.0.0.1:{remote_port}"\n')
    env = dict(os.environ, PYTHONPATH=f"{tmp_path}:{root}", IDCS_RUNTIME_TOPOLOGY="legacy",
               IDCS_LIVE_CONFIG=str(tmp_path / "absent-live.yaml"))
    process = subprocess.Popen(
        [sys.executable, "-m", "rpi.runtime_control", "--config", str(root / "configs/base"),
         "--config-extra", str(extra), "--no-switch-io", "--session-lock-path", str(tmp_path / "lock"),
         "--manual-state-endpoint", "tcp://127.0.0.1:1", "--sim-panel-pub", "none",
         "--panel-state-pub", f"tcp://127.0.0.1:{panel_port}"],
        cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        panel.connect(f"tcp://127.0.0.1:{panel_port}")

        def wait(predicate, send):
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if send is not None:
                    remote.send_json(dict(send, mono_ns=time.monotonic_ns()))
                try:
                    state = json.loads(panel.recv(zmq.NOBLOCK))
                except zmq.Again:
                    assert process.poll() is None, process.stdout.read().decode()[-2000:]
                    time.sleep(.02)
                    continue
                if predicate(state):
                    return state
            raise AssertionError("PanelState never matched")

        state = wait(lambda s: s["remote_panel"].get("connected") is False, None)
        assert not state["control_cmd_enabled"] and not state["emergency"]
        wait(lambda s: s["remote_panel"].get("in_control"), message(PanelInput(control=True)))
        state = wait(lambda s: s["control_cmd_enabled"], message())
        assert state["control_cmd_enabled"] and state["fire_arm"] and state["inputs"]["fire_control"]
        assert state["inputs_valid"]["fire_control"] and state["joystick"] == pytest.approx([0.5, -0.25])
        state = wait(lambda s: s["emergency"], message(PanelInput(estop=True)))
        assert state["remote_panel"]["estop"] and not state["control_cmd_enabled"]  # given back: AUTO off
        assert "centre joystick" not in state["remote_panel"]["pending"]  # no ADC: physical stick reads centred
        state = wait(lambda s: s["remote_panel"].get("connected") is False and s["emergency"], None)
        state = wait(lambda s: not s["emergency"], message(PanelInput()))
    finally:
        process.send_signal(signal.SIGTERM)
        process.wait(10)
        remote.close(0)
        panel.close(0)


def test_joystick_click_selects_manual_without_a_separate_physical_switch():
    model=PanelModel();model.toggle('control',0.)
    assert 'manual' not in SWITCHES
    model.mouse('press',STICK_CENTER[0],STICK_CENTER[1],1.)
    assert model.state(1.).manual
    # Deflecting the stick is not another click or mode change.
    model.mouse('down',STICK_CENTER[0]+20,STICK_CENTER[1],2.)
    assert model.state(2.).manual
