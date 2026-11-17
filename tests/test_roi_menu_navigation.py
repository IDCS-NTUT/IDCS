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
    monkeypatch.setattr(display_module, 'TargetBox', lambda box, label, style: NS(box=box, label=label, style=style))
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



def sample(display, state, now=100.):
    display.status.on_panel(state, now)
    display._update_roi_panel(now)


def open_roi(display, driver):
    for name in ('right', 'right', 'down', 'right'):
        navigate(display, driver, name)
    assert display.roi_editor.active and not display.menu.is_open


@pytest.mark.parametrize('source', ['camera', 'sim'])
@pytest.mark.parametrize('driver', ['pc', 'pi'])
@pytest.mark.parametrize('fire', [False, True])
def test_panel_only_open_move_lock_release_reselect(console, source, driver, fire):
    """No keyboard/menu buttons in the Pi branch, including lock/reselection."""
    d = console
    d.status.agent_state['mode'] = source
    d.status.on_panel(panel(fire=fire), 100.)
    open_roi(d, driver)
    assert d._roi_hint() == 'waiting_manual'
    assert d._boxes()[0].style == 'dim'
    assert not d.roi_workflow.saw_readable_off
    assert not d._roi_select  # waiting does not open the seed cache
    sample(d, panel(manual=True, fire=True))
    assert d._roi_hint() == 'waiting_off'
    d._request_roi = Mock(side_effect=lambda now: d.roi_workflow.submitted('panel-lock'))
    sample(d, panel(manual=True))
    assert d._roi_hint() == 'move'
    assert d._boxes()[0].style == 'cursor'
    x = d.roi_editor.x
    moving = dict(panel(manual=True), joystick=[1., 0.])
    sample(d, moving, 100.1)
    assert d.roi_editor.x > x
    sample(d, panel(manual=True, fire=True))
    d._request_roi.assert_called_once()
    assert d.roi_workflow.result('panel-lock', True)
    # Existing explicit resident locks survive Manual OFF.
    sample(d, panel(fire=True))
    assert d.roi_workflow.state == 'tracking'
    assert d._boxes()
    # Readable OFF releases; Manual OFF restores the physical menu.
    sample(d, panel())
    assert d.roi_workflow.request_id is None
    open_roi(d, driver)
    assert d._roi_hint() == 'waiting_manual'


@pytest.mark.parametrize('source', ['camera', 'sim'])
@pytest.mark.parametrize('driver', ['pc', 'pi'])
@pytest.mark.parametrize('valid', [False, True])
def test_manual_toggle_and_contact_require_a_new_readable_edge(console, source, driver, valid):
    d = console
    d.status.agent_state['mode'] = source
    d.status.on_panel(panel(), 100.)
    open_roi(d, driver)
    sample(d, panel(manual=True))
    sample(d, panel())
    assert d.roi_editor.active and d.roi_workflow.state == 'camera'
    assert d.roi_workflow.request_id is None and not d.roi_workflow.saw_readable_off
    navigate(d, driver, 'right')
    assert d.menu.is_open
    navigate(d, driver, 'left')
    assert not d.menu.is_open
    d._request_roi = Mock()
    sample(d, panel(manual=True, fire=True))
    d._request_roi.assert_not_called()  # OFF before leaving Manual is stale
    sample(d, panel(manual=True, valid=valid))
    assert d._roi_hint() == ('move' if valid else 'waiting_contact')
    assert d._boxes()[0].style == ('cursor' if valid else 'dim')
    sample(d, panel(manual=True, fire=True))
    assert d._request_roi.call_count == int(valid)


@pytest.mark.parametrize('source', ['camera', 'sim'])
@pytest.mark.parametrize('driver', ['pc', 'pi'])
def test_estop_blocks_seed_and_recovers_using_only_panel_controls(console, source, driver):
    d = console
    d.status.agent_state['mode'] = source
    d.status.on_panel(panel(), 100.)
    open_roi(d, driver)
    sample(d, panel(manual=True))
    d._request_roi = Mock()
    sample(d, panel(manual=True, emergency=True))
    sample(d, panel(manual=True, fire=True, emergency=True))
    d._request_roi.assert_not_called()
    assert d._boxes()
    sample(d, panel())
    navigate(d, driver, 'right')
    assert d.menu.is_open
    navigate(d, driver, 'left')
    sample(d, panel(manual=True, fire=True))
    d._request_roi.assert_not_called()
    sample(d, panel(manual=True))
    sample(d, panel(manual=True, fire=True))
    d._request_roi.assert_called_once()


@pytest.mark.parametrize('manual', [False, True])
def test_entry_allowed_with_both_manual_positions_but_estop_refuses(console, manual):
    console.status.on_panel(panel(manual=manual), 100.)
    console._start_roi_preview()
    assert console.roi_editor.active
    console.roi_editor.active = False
    console.status.on_panel(panel(manual=manual, emergency=True), 100.)
    console._start_roi_preview()
    assert not console.roi_editor.active
    assert 'E-stop' in console.status.notice


def test_waiting_never_captures_any_stick_navigation(console):
    console.status.on_panel(panel(), 100.)
    open_roi(console, 'pi')
    navigate(console, 'pi', 'right')
    assert console.menu.view().title == 'Menu'
    navigate(console, 'pi', 'down')
    assert console.menu.highlighted().title == 'Operations'
    navigate(console, 'pi', 'left')
    assert not console.menu.is_open


def test_panel_only_box_size_and_exact_displayed_frame_seed(console):
    d = console
    d.status.on_panel(panel(), 100.)
    # Presets are the physical panel's size control; Enter remains a PC shortcut.
    for name in ('right', 'right', 'down', 'down', 'down', 'right'):
        navigate(d, 'pi', name)
    assert d.settings['roi_box_size'] == 'Large'
    for name in ('up', 'up', 'right'):
        navigate(d, 'pi', name)
    assert d.roi_editor.w == 160
    sample(d, panel(manual=True))
    frame = NS(tracker_session='displayed-session', frame_id=42,
               source_time_ns=123456789, source_clock_domain='pc_monotonic')
    d.video.frame_identity.latest = lambda: frame
    d.roi_source.live = lambda now, value: value is frame
    sample(d, dict(panel(manual=True), joystick=[1., 0.]), 100.1)
    geometry = (d.roi_editor.x, d.roi_editor.y, d.roi_editor.w, d.roi_editor.h)
    d.roi_seed.send_json.reset_mock()
    sample(d, panel(manual=True, fire=True))
    seed = d.roi_seed.send_json.call_args.args[0]
    assert seed['frame_id'] == 42 and seed['tracker_session'] == frame.tracker_session
    assert seed['source_time_ns'] == frame.source_time_ns
    assert tuple(seed[k] for k in ('x', 'y', 'w', 'h')) == geometry
    assert d.roi_workflow.state == 'pending'


@pytest.mark.parametrize('source', ['camera', 'sim'])
@pytest.mark.parametrize('processing', ['yolo', 'roi'])
def test_every_operator_menu_workflow_is_completable_with_physical_stick_only(
        console, display_module, source, processing):
    """Enumerate the real software operator menu, including every confirmation.

    Motor/HIL actions are absent without their separate capability grant.
    Endpoint callbacks are spies; the complete ROI transition is tested above.
    This fails if any reachable page needs a key or an unwired menu button.
    """
    from rpi.display.menu import Action, Choice, Page
    d = console
    d.status.agent_state.update(mode=source, processing_mode=processing,
        sim_scene='swarm', roi_capable=True, recording=None,
        modes=[dict(name=n, label=n) for n in ('standby', 'camera', 'sim')],
        sim_scenes=[dict(name=n, label=n) for n in ('single', 'fast', 'swarm')],
        class_names=['drone', 'bird'], target_classes=['drone'])
    callbacks = [Mock() for _ in range(5)]
    def build():
        return display_module.build_menu(d.status, d.settings, NS(), callbacks[0],
            roi_preview=callbacks[1], roi_release=callbacks[2],
            video_recovery=lambda: dict(state='failed'), video_retry=callbacks[3],
            processing_mode=callbacks[4])
    paths = []
    def collect(page, prefix=()):
        for i, item in enumerate(page.current_items()):
            path = prefix + (i,)
            paths.append((path, item))
            if isinstance(item, Page):
                collect(item, path)
    collect(build().root)
    assert len(paths) > 20
    for path, item in paths:
        d.menu = build()
        d.roi_editor.active = False
        d.status.on_panel(panel(), 100.)
        before = sum(c.call_count for c in callbacks)
        setting = d.settings[item.key] if isinstance(item, Choice) else None
        navigate(d, 'pi', 'right')
        for index in path:
            for _ in range(index):
                navigate(d, 'pi', 'down')
            navigate(d, 'pi', 'right')
        if isinstance(item, Action) and item.confirm:
            assert d.menu.view().rows[0].label == 'Cancel'
            navigate(d, 'pi', 'down')
            navigate(d, 'pi', 'right')
        if isinstance(item, Action):
            assert sum(c.call_count for c in callbacks) == before + 1
        if isinstance(item, Choice):
            assert d.settings[item.key] != setting
        for _ in range(len(path) + 2):
            if not d.menu.is_open:
                break
            navigate(d, 'pi', 'left')
        assert not d.menu.is_open
