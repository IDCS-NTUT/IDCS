from rpi.display.panel_check import PanelCheck, STEPS, HOLD_S, STEP_TIMEOUT_S, READY_WAIT_S


def panel(estop=False, fire=False, fire_valid=True, manual=False, stick=(0.0, 0.0)):
    return dict(emergency=estop, manual_active=manual, joystick=list(stick),
                inputs={"fire_control": fire}, inputs_valid={"fire_control": fire_valid})


SEQ = [panel(estop=True), panel(), panel(fire=False), panel(fire=True), panel(fire=False),
       panel(manual=True), panel(manual=False), panel()]


def run(check, states, t=0.0):
    sent = False
    for p in states:
        for _ in range(4):
            t += HOLD_S / 2
            sent |= check.update(p, True, t)
    return sent, t


def test_full_sequence_sends_enable_once_and_keeps_lamp_until_ready():
    c = PanelCheck("camera", 0.0)
    assert c.lamp_wanted(0.0)
    sent, t = run(c, SEQ)
    assert sent and c.state == "sent" and len(c.done) == len(STEPS)
    assert not c.update(panel(), True, t + 1)
    assert c.lamp_wanted(t + 1)
    c.note_hil("HIL PREPARING", t + 2); assert c.state == "sent"
    c.note_hil("HIL READY", t + 3); assert c.state == "ready" and not c.lamp_wanted(t + 3)


def test_fire_ctrl_unreadable_does_not_count_as_off():
    c = PanelCheck("sim", 0.0)
    _, t = run(c, SEQ[:2])
    run(c, [panel(fire_valid=False)] * 3, t)
    assert c.step == 2


def test_estop_after_release_fails_and_brief_glitch_does_not_advance():
    c = PanelCheck("sim", 0.0)
    assert not c.update(panel(estop=True), True, 0.1) and c.step == 0   # not held long enough
    _, t = run(c, SEQ[:3])
    c.update(panel(estop=True), True, t + 0.1)
    assert c.state == "failed" and "E-STOP" in c.reason and not c.lamp_wanted(t + 0.2)


def test_timeout_and_no_ready():
    c = PanelCheck("sim", 0.0)
    c.update(panel(), True, STEP_TIMEOUT_S + 1); assert c.state == "failed"
    c = PanelCheck("sim", 0.0); _, t = run(c, SEQ)
    c.note_hil("FAULT / STOP UNCONFIRMED", t + READY_WAIT_S + 1); assert c.state == "failed"


def test_stale_panel_does_not_advance():
    c = PanelCheck("sim", 0.0)
    for i in range(10):
        c.update(panel(estop=True), False, i * 0.1)
    assert c.step == 0
