import random

import pytest

from tools.roi_live_trial import (MOUNT_TRACKING_MIN_FRACTION, OPERATOR_BOX, inside,
                                  mount_failure_streak, operator_box, summarize_mount)


def test_operator_box_is_jittered_around_the_target_and_kept_in_frame():
    rng = random.Random(1)
    truth = [.5, .5, 20 / 1280, 10 / 720]
    for _ in range(50):
        x, y, w, h = operator_box(truth, 1280, 720, rng, 8)
        assert (w, h) == OPERATOR_BOX
        assert abs(x + w / 2 - 650) <= 8.5 and abs(y + h / 2 - 365) <= 8.5
    x, y, w, h = operator_box([0., 0., .01, .01], 1280, 720, rng, 8)
    assert (x, y) == (0, 0)
    x, y, w, h = operator_box([.99, .99, .01, .01], 1280, 720, rng, 8)
    assert (x + w, y + h) == (1280, 720)


def test_targets_at_the_frame_edge_are_not_seeded():
    assert inside([.5, .5, .02, .02], 1280, 720)
    assert not inside([.0, .5, .02, .02], 1280, 720)
    assert not inside([.5, .99, .005, .01], 1280, 720)


def test_following_mount_passes_when_tracking_and_coasting_clear_the_threshold():
    record = dict(acquired=True, lost=False)
    summarize_mount(record, [(0., 0., "tracking")] * 3 + [(0., 0., "coasting")] * 2
                    + [(0., 0., "clock_unavailable")] * 4)

    assert record["lost"] is False
    assert record["mount"]["tracking_fraction"] == pytest.approx(5 / 9)
    assert record["mount"]["tracking_fraction"] >= MOUNT_TRACKING_MIN_FRACTION


def test_following_mount_fails_below_tracking_threshold():
    record = dict(acquired=True, lost=False)
    summarize_mount(record, [(0., 0., "tracking")] * 4 + [(0., 0., "inactive")] * 5)

    assert record["lost"] is True
    assert record["reason"] == "mount not tracking"
    assert record["mount"]["tracking_fraction"] == pytest.approx(4 / 9)


def test_following_mount_fails_when_activity_is_missing():
    record = dict(acquired=True, lost=False)
    summarize_mount(record, [])

    assert record["lost"] is True
    assert record["reason"] == "mount not tracking"
    assert record["mount"] == dict(activity={}, activity_ticks=0, tracking_ticks=0,
                                    tracking_fraction=None)


def test_two_consecutive_mount_failures_request_an_early_stop():
    assert mount_failure_streak([dict(lost=True, reason="mount not tracking"),
                                 dict(lost=True, reason="mount not tracking")]) == 2
    assert mount_failure_streak([dict(lost=True, reason="mount not tracking"),
                                 dict(lost=False)]) == 0
