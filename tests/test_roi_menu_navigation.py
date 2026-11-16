"""Offline PC-key/Pi-stick regressions for ROI menu input ownership."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from rpi.display.inputs import PanelNavigator
from rpi.display.menu import NavEvent, Settings
from rpi.display.menu_link import key_event
from rpi.display.roi_editor import RoiEditor
from rpi.display.roi_panel import RoiPanelWorkflow
from rpi.display.status import SystemStatus
from tests.test_managed_visual_lock import display_module


@pytest.fixture
def console(display_module, monkeypatch):
    monkeypatch.setattr(display_module.time, 'monotonic', lambda: 100.)
    display = display_module.OperatorDisplay.__new__(display_module.OperatorDisplay)
    display.visual_roi_trial = False
    display.status = SystemStatus()
    display.status.on_agent(dict(mode='camera', roi_capable=True, processing_mode='roi'), 100.)
    display.status.on_video_frame(100.)
    display.settings = Settings(display_module.SETTINGS, None)
    display.roi_editor, display.roi_workflow = RoiEditor(), RoiPanelWorkflow()
    display._processing_status = dict(processing_mode='roi')
    display._sim_roi_source_available = lambda now: True
    display.roi_source = NS(session='source-session')
    display.video = NS(frame_size=(1280, 720), frame_identity=NS(latest=lambda: None),
                       set_identity_enabled=Mock())
    display.roi_seed, display.roi_lamp_pub = Mock(), None
    display._roi_select, display._roi_select_sent_s = None, 0.
    display._roi_request_session, display._pending_roi_request = None, None
    display._roi_open_cache, display._roi_manual_seen = False, False
    display.config_menu, display.remote_panel_pub = NS(active=False), None
    display.panel_nav = PanelNavigator()
    display.menu = display_module.build_menu(display.status, display.settings, NS(),
        roi_preview=display._start_roi_preview, processing_mode=Mock())
    return display


def panel(manual=False, fire=False, emergency=False, valid=True):
    return dict(manual_active=manual, control_cmd_enabled=fire, emergency=emergency,
                inputs=dict(fire_control=fire), inputs_valid=dict(fire_control=valid),
                joystick=[0., 0.])


def navigate(display, driver, name):
    if driver == 'pc':
        display.menu_link = NS(poll=lambda **kw: [key_event(name, text_entry=False)])
        display._remote_menu_keys()
    else:
        # Each gesture returns to centre; use the same routing as _read_messages.
        state = display.status.panel_state
        display.panel_nav.update(dict(state, joystick=[0., 0.]), 100.,
                                 roi_editing=display.roi_editor.active)
        axes = dict(right=[1., 0.], left=[-1., 0.], down=[0., 1.], up=[0., -1.])
        for event in display.panel_nav.update(dict(state, joystick=axes[name]), 100.1,
                                             roi_editing=display.roi_editor.active):
            display._handle_navigation(event)


@pytest.mark.parametrize('source', ['camera', 'sim'])
@pytest.mark.parametrize('driver', ['pc', 'pi'])
@pytest.mark.parametrize('fire', [False, True])
@pytest.mark.parametrize('manual', [False, True])
@pytest.mark.parametrize('emergency', [False, True])
def test_select_roi_entry_and_menu_recovery(console, source, driver, fire, manual, emergency):
    display = console
    display.status.agent_state['mode'] = source
    # Physical stick navigation happens with Manual off; configured buttons/PC
    # keys can choose the action with Manual on or E-stop active.
    display.status.on_panel(panel(), 100.)
    for name in ('right', 'right', 'down'):
        navigate(display, driver, name)  # Targets -> Select ROI
    assert display.menu.highlighted().label == 'Select ROI'
    display.status.on_panel(panel(manual, fire, emergency), 100.)
    if driver == 'pi' and (manual or emergency):
        for event in display.panel_nav.update(dict(display.status.panel_state,
                inputs=dict(fire_control=fire, menu_select=True)), 100.2):
            display._handle_navigation(event)
    else:
        navigate(display, driver, 'right')
    assert display.roi_editor.active is (manual and not emergency)
    if manual and not emergency:
        assert display.roi_workflow.active and not display.menu.is_open
        assert display.roi_workflow.request_id is None
        return
    assert display.menu.is_open
    assert not display.roi_workflow.active
    display.roi_seed.send_json.assert_not_called()
    if not emergency:
        assert 'Select ROI needs Manual' in display.status.notice
    display.status.on_panel(panel(), 100.)
    navigate(display, driver, 'down')
    assert display.menu.highlighted().label == 'Release ROI'
    navigate(display, driver, 'left')
    navigate(display, driver, 'left')
    assert not display.menu.is_open
    navigate(display, driver, 'right')
    assert display.menu.view().title == 'Menu'


@pytest.mark.parametrize('source', ['camera', 'sim'])
@pytest.mark.parametrize('driver', ['pc', 'pi'])
@pytest.mark.parametrize('fire', [False, True])
@pytest.mark.parametrize('panel_tick_before_off', [False, True])
def test_manual_off_abandons_unsubmitted_editor(console, source, driver, fire, panel_tick_before_off):
    display = console
    display.status.agent_state['mode'] = source
    display.status.on_panel(panel(manual=True, fire=fire), 100.)
    display._start_roi_preview()
    if panel_tick_before_off:
        display._update_roi_panel(100.)
    display.status.on_panel(panel(fire=fire), 100.)
    display._update_roi_panel(100.)
    assert not display.roi_editor.active and not display.roi_workflow.active
    assert display._roi_select is None and not display._roi_open_cache
    navigate(display, driver, 'right')
    assert display.menu.is_open
    navigate(display, driver, 'down')
    assert display.menu.highlighted().title == 'Operations'


@pytest.mark.parametrize('valid', [False, True])
def test_manual_entry_keeps_readable_off_to_on_lock_trigger(console, valid):
    display = console
    display.status.on_panel(panel(manual=True, fire=True), 100.)
    display._start_roi_preview()
    display._request_roi = Mock()
    display._update_roi_panel(100.)  # initial ON is never a lock
    display._request_roi.assert_not_called()
    display.status.on_panel(panel(manual=True, valid=valid), 100.)
    display._update_roi_panel(100.)
    display.status.on_panel(panel(manual=True, fire=True), 100.)
    display._update_roi_panel(100.)
    assert display._request_roi.call_count == int(valid)


@pytest.mark.parametrize('source', ['camera', 'sim'])
@pytest.mark.parametrize('driver', ['pc', 'pi'])
@pytest.mark.parametrize('state', ['pending', 'tracking'])
def test_manual_off_keeps_explicit_lock_and_refuses_reselection(console, source, driver, state):
    display = console
    display.status.agent_state['mode'] = source
    display.status.on_panel(panel(manual=True), 100.)
    display._start_roi_preview()
    display._update_roi_panel(100.)
    display.status.on_panel(panel(manual=True, fire=True), 100.)
    display._request_roi = lambda now: display.roi_workflow.submitted('explicit-lock')
    display._update_roi_panel(100.)
    if state == 'tracking':
        assert display.roi_workflow.result('explicit-lock', True)
    display.status.on_panel(panel(fire=True), 100.)
    display.roi_seed.send_json.reset_mock()
    display._update_roi_panel(100.)
    assert display.roi_editor.active and display.roi_workflow.state == state
    assert display.roi_workflow.request_id == 'explicit-lock'
    if driver == 'pc':
        navigate(display, driver, 'm')
    else:
        for event in display.panel_nav.update(dict(display.status.panel_state,
                inputs=dict(fire_control=True, menu=True)), 100.1):
            display._handle_navigation(event)
    for name in ('right', 'down', 'right'):
        navigate(display, driver, name)
    assert display.menu.is_open and display.menu.highlighted().label == 'Select ROI'
    assert 'Select ROI needs Manual' in display.status.notice
    assert display.roi_workflow.state == state
    assert display.roi_workflow.request_id == 'explicit-lock'
    display.roi_seed.send_json.assert_not_called()
