"""ROI bench: the parts that do not need OpenGL or the Jetson tracker."""
import random

import pytest

from tools.roi_bench import FollowingMount, H, W, inside, operator_box, summarize


def test_operator_box_is_the_default_size_around_the_target_and_inside_the_frame():
    rng = random.Random(1)
    x, y, w, h = operator_box((600, 300, 40, 20), rng, 8)
    assert (w, h) == (96, 72)
    assert abs(x + w / 2 - 620) <= 8 and abs(y + h / 2 - 310) <= 8
    x, y, w, h = operator_box((W - 10, H - 10, 10, 10), rng, 0)
    assert x + w <= W and y + h <= H
    assert inside((100, 100, 30, 30)) and not inside((2, 100, 30, 30)) and not inside(None)


def test_following_mount_turns_toward_the_target_within_its_limits():
    mount = FollowingMount(1000., 1000., delay_frames=0)
    pose = dict(pan=0., tilt=0.)
    for _ in range(120):  # target far right and below, held still
        pose = mount.step((W / 2 + 400, H / 2 + 200), pose, 1 / 60)
    assert pose["pan"] > 0 and pose["tilt"] > 0
    assert abs(pose["pan_rate"]) <= .8 + 1e-9 and abs(pose["tilt_rate"]) <= .8 + 1e-9
    still = FollowingMount(1000., 1000., delay_frames=0)
    held = still.step((W / 2 + 20, H / 2), dict(pan=0., tilt=0.), 1 / 60)
    assert held["pan_rate"] == 0.  # below half the slowest F6 speed: the motor is told 0


def test_summary_counts_acquired_held_and_why_the_rest_were_lost():
    locks = [dict(acquired=True, tracked_frames=180, reason="held", error_px=dict(p95=2.)),
             dict(acquired=True, tracked_frames=40, reason="weak DCF response", error_px=dict(p95=3.)),
             dict(acquired=False, tracked_frames=0, reason="catch-up: weak DCF response", error_px=None)]
    summary = summarize(locks, 180)
    assert (summary["locks"], summary["acquired"], summary["held_full_window"]) == (3, 2, 1)
    assert summary["error_p95_px_median"] == pytest.approx(2.5)
    assert summary["losses"] == {"weak DCF response": 1, "catch-up: weak DCF response": 1}
