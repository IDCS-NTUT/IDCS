"""Software-only ROI switch authority and direct box steering."""

import pytest

from rpi.display.roi_editor import RoiEditor
from rpi.display.roi_panel import RoiPanelWorkflow


def panel(*, on=False, valid=True, manual=True, emergency=False):
    return dict(control_cmd_enabled=False, inputs={"fire_control": on},
                inputs_valid={"fire_control": valid},
                manual_active=manual, emergency=emergency)


def test_manual_off_selects_and_readable_rising_on_locks_without_camera_follow():
    workflow = RoiPanelWorkflow()
    workflow.open()
    assert workflow.state == "camera"
    assert workflow.update(panel(on=True), available=True) is None
    assert workflow.update(panel(on=True), available=True) is None
    assert workflow.update(panel(), available=True) is None
    assert workflow.state == "selecting"
    assert workflow.update(panel(on=True), available=True) == "lock"
    workflow.submitted("seed-a")
    assert workflow.result("seed-a", True)
    assert workflow.state == "tracking"
    assert workflow.sim_lease() == dict(type="roi_sim_lease_v1", enabled=False,
                                        request_id=None)
    assert workflow.update(panel(on=True), available=True) is None
    assert workflow.update(panel(), available=True) == "release"
    assert workflow.state == "selecting"
    assert workflow.sim_lease()["enabled"] is False
    assert workflow.update(panel(on=True), available=True) == "lock"


def test_unreadable_auto_emergency_or_loss_release_without_false_off_edge():
    for unsafe in (panel(on=False, valid=False), panel(on=True, manual=False),
                   panel(on=True, emergency=True)):
        workflow = RoiPanelWorkflow()
        workflow.open()
        workflow.update(panel(), available=True)
        assert workflow.update(panel(on=True), available=True) == "lock"
        workflow.submitted("seed-b")
        assert workflow.update(unsafe, available=True) == "release"
        assert workflow.state == "camera"
        assert workflow.update(panel(on=True), available=True) is None
        assert workflow.update(panel(), available=True) is None
        assert workflow.update(panel(on=True), available=True) == "lock"
    workflow = RoiPanelWorkflow()
    workflow.open()
    workflow.update(panel(), available=True)
    workflow.update(panel(on=True), available=True)
    workflow.submitted("seed-c")
    assert workflow.update(panel(on=True), available=False) == "release"
    assert workflow.update(panel(on=True), available=True) is None


def test_delayed_seed_ack_cannot_rearm_after_off():
    workflow = RoiPanelWorkflow()
    workflow.open()
    workflow.update(panel(), available=True)
    workflow.update(panel(on=True), available=True)
    workflow.submitted("seed-d")
    assert workflow.update(panel(), available=True) == "release"
    assert not workflow.result("seed-d", True)
    assert workflow.state == "selecting"


def test_resident_auto_can_keep_explicit_lock_but_cannot_seed():
    workflow=RoiPanelWorkflow()
    workflow.open()
    assert workflow.update(panel(on=False,manual=False),available=True,allow_auto=True) is None
    assert workflow.update(panel(on=True,manual=False),available=True,allow_auto=True) is None
    assert workflow.request_id is None
    workflow.update(panel(),available=True,allow_auto=True)
    assert workflow.update(panel(on=True),available=True,allow_auto=True)=='lock'
    workflow.submitted('explicit');workflow.result('explicit',True)
    assert workflow.update(panel(on=True,manual=False),available=True,allow_auto=True) is None
    assert workflow.state=='tracking' and workflow.request_id=='explicit'
    assert workflow.update(panel(on=False,manual=False),available=True,allow_auto=True)=='release'
    assert workflow.update(panel(on=True,manual=False),available=True,allow_auto=True) is None
    assert workflow.request_id is None


def test_unreadable_off_and_initial_on_never_lock():
    workflow = RoiPanelWorkflow()
    workflow.open()
    assert workflow.update(panel(on=True), available=True) is None
    assert workflow.update(panel(on=False, valid=False), available=True) is None
    assert workflow.update(panel(on=True), available=True) is None
    assert workflow.update(panel(on=False), available=True) is None
    assert workflow.update(panel(on=True), available=True) == "lock"


def test_direct_joystick_moves_box_in_two_axes_without_resizing():
    editor = RoiEditor()
    editor.open(1280, 720, tracking_trial=True, direct_select=True)
    original = (editor.x, editor.y, editor.w, editor.h)
    editor.move_joystick(1.0, 1.0, 1.0)
    editor.move_joystick(1.0, 1.0, 1.1)
    assert editor.x > original[0] and editor.y < original[1]
    assert (editor.w, editor.h) == original[2:]
    assert editor.view() is None
    editor.move_joystick(1.0, -1.0, 100.0)
    assert editor.x - original[0] < 100  # a stalled panel cannot cause a large jump


def test_roi_lamp_stays_available_for_an_explicit_lock_outside_manual():
    # Bench 2026-11-25: the lamp (which powers the FIRE CTRL contact) was only requested in Manual, so Manual OFF
    # made the contact unreadable and every lock released -> SAFE. A lock may follow outside Manual.
    from rpi.display.roi_panel import RoiPanelWorkflow, roi_lamp_available
    live = dict(editor_active=True, source_ok=True, video_live=True, panel_live=True)
    w = RoiPanelWorkflow(); w.open()
    selecting = dict(manual_active=True, emergency=False)
    auto = dict(manual_active=False, emergency=False)
    assert roi_lamp_available(workflow=w, panel=selecting, **live)             # selecting needs Manual
    assert not roi_lamp_available(workflow=w, panel=auto, **live)              # no lock: no lamp outside Manual
    w.state, w.request_id = 'tracking', 'req-1'
    assert roi_lamp_available(workflow=w, panel=auto, **live)                  # lock follows outside Manual
    assert not roi_lamp_available(workflow=w, panel=dict(auto, emergency=True), **live)   # E-stop drops it
    assert not roi_lamp_available(workflow=w, panel=auto, **dict(live, video_live=False))  # stale video drops it
    w.close()
    assert not roi_lamp_available(workflow=w, panel=auto, **dict(live, editor_active=False))
