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


def test_capture_clip_keeps_the_live_bytes_and_maps_every_frame_to_its_live_id(tmp_path):
    import json
    from types import SimpleNamespace
    from tools.roi_bench import capture_clip
    capture = tmp_path / "cap"
    capture.mkdir()
    (capture / "clip.h264").write_bytes(b"\x00\x00\x00\x01AU")
    (capture / "index.jsonl").write_text("".join(json.dumps(dict(frame_id=i, source_time_ns=1000 + i, size=1,
                                                             keyframe=i == 10)) + "\n" for i in (10, 11, 12)))
    head = dict(type="roi_live_lock_v1", index=0, request=dict(frame_id=11), record={})
    rows = [dict(frame_id=i, pose=[.1, .2], boxes=[[.5, .5, .1, .1]]) for i in (11, 12)]
    trace = tmp_path / "lock-000.jsonl"
    trace.write_text("".join(json.dumps(r) + "\n" for r in [head, *rows]))
    args = SimpleNamespace(from_trace=trace, capture=capture, output=tmp_path / "clip")
    assert capture_clip(args) == 0
    truth = [json.loads(line) for line in (args.output / "truth.jsonl").read_text().splitlines()]
    assert [r["live_frame_id"] for r in truth] == [10, 11, 12]
    assert truth[0]["box"] is None and truth[1]["box"] == pytest.approx([W * .5, H * .5, W * .1, H * .1])
    assert (args.output / "clip.h264").read_bytes() == b"\x00\x00\x00\x01AU"
    head["request"]["frame_id"] = 99  # the seed is not in the capture
    trace.write_text("".join(json.dumps(r) + "\n" for r in [head, *rows]))
    with pytest.raises(ValueError, match="seed"):
        capture_clip(SimpleNamespace(from_trace=trace, capture=capture, output=tmp_path / "clip2"))
