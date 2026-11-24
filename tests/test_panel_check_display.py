"""Display wiring of the guided HIL panel check (built with the display's own positional call)."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

from rpi.display.menu import NavEvent
from rpi.display.panel_check import HOLD_S
from tests.test_managed_visual_lock import display_module  # noqa: F401 - fixture
from tests.test_roi_menu_navigation import console  # noqa: F401 - fixture


def build_like_init(d, mod, send):
    # Same argument shape as OperatorDisplay.__init__ (positional roi_release after roi_available).
    return mod.build_menu(d.status, d.settings, NS(), send,
                          lambda: [], d._start_roi_preview, False,
                          lambda: False, Mock(),
                          video_recovery=lambda: {}, video_retry=Mock(),
                          processing_mode=Mock(), hil_check=d._start_panel_check)


def panel(estop=False, fire=False, manual=False):
    return dict(emergency=estop, manual_active=manual, joystick=[0., 0.], control_cmd_enabled=False,
                inputs=dict(fire_control=fire), inputs_valid=dict(fire_control=True))


def test_enable_camera_runs_check_then_sends_hil_enable(console, display_module, monkeypatch):
    d, mod = console, display_module
    sent = []
    d._send = sent.append
    d.status.agent_state.update(runtime=dict(hil=dict(capable=True, state='HIL DISABLED')))
    d.panel_check, d._panel_check_page = None, None
    d.menu = build_like_init(d, mod, sent.append)
    d.menu._open()
    def labels():
        return [getattr(i, 'label', getattr(i, 'title', '')) for i in d.menu._stack[-1].page.current_items()]
    d.menu._stack[-1].cursor = labels().index('Operations'); d.menu.handle(NavEvent.SELECT)
    d.menu._stack[-1].cursor = labels().index('Enable Camera real')
    d.menu.handle(NavEvent.SELECT)                 # confirm page (Cancel first)
    d.menu.handle(NavEvent.DOWN); d.menu.handle(NavEvent.SELECT)
    assert d.panel_check is not None and not sent
    t = 100.
    live = Mock(return_value=True)
    monkeypatch.setattr(d.status, 'panel', NS(live=live), raising=False)
    for p in (panel(estop=True), panel(), panel(), panel(fire=True), panel(), panel(manual=True), panel(), panel()):
        d.status.panel_state = p
        for _ in range(4):
            t += HOLD_S / 2
            d._service_panel_check(t)
    # The passed check is the grant until power-down (user 2026-11-24), then the enable.
    assert [c.command for c in sent] == ['hil_panel_test', 'hil_enable'] and sent[1].mode == 'camera'
    assert d.panel_check.lamp_wanted(t)


def test_display_init_call_binds_to_build_menu_signature(display_module):
    import ast, inspect
    src = inspect.getsource(display_module.OperatorDisplay.__init__)
    tree = ast.parse("class _X:\n" + "\n".join("    " + l for l in src.splitlines()))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'build_menu']
    assert len(calls) == 1
    call = calls[0]
    sig = inspect.signature(display_module.build_menu)
    bound = sig.bind(*[object()] * len(call.args), **{k.arg: object() for k in call.keywords})
    assert 'hil_check' in bound.arguments and 'roi_release' in bound.arguments
