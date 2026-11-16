import json

import pytest
import zmq

from jetson.deepstream.mount_pose import MountPoseHistory


def _pose(stamp_ns, pan, tilt, offset_ns=None):
    message = {"state": {"pan": pan, "tilt": tilt, "pan_sample_monotonic_ns": stamp_ns,
                         "tilt_sample_monotonic_ns": stamp_ns}}
    if offset_ns is not None:
        message["clock_mapping"] = {"offset_min_ns": offset_ns - 1000, "offset_max_ns": offset_ns + 1000}
    return json.dumps(message).encode()


@pytest.fixture
def history():
    ctx = zmq.Context()
    h = MountPoseHistory("tcp://127.0.0.1:9", context=ctx)
    yield h
    h.close()
    ctx.term()


def test_interpolates_pose_at_a_jetson_frame_time(history):
    for i in range(5):
        history.ingest(_pose(1_000_000_000 + i * 5_000_000, 0.1 * i, -0.05 * i))
    t, pan, tilt = history.pose_at(1_007_500_000, "jetson_monotonic")
    assert (t, pan, tilt) == pytest.approx((1.0075, 0.15, -0.075))


def test_maps_pc_source_time_through_the_clock_mapping(history):
    offset = 3_000_000_000  # PC minus Jetson
    for i in range(5):
        history.ingest(_pose(1_000_000_000 + i * 5_000_000, 0.1 * i, 0.0, offset_ns=offset))
    t, pan, _ = history.pose_at(offset + 1_010_000_000, "pc_monotonic")
    assert (t, pan) == pytest.approx((1.010, 0.2))


def test_no_bearing_without_mapping_bracketing_samples_or_known_domain(history):
    for i in range(3):
        history.ingest(_pose(1_000_000_000 + i * 5_000_000, 0.0, 0.0))
    assert history.pose_at(1_002_000_000, "pc_monotonic") is None      # no clock mapping yet
    assert history.pose_at(1_002_000_000, "synthetic") is None
    assert history.pose_at(999_000_000, "jetson_monotonic") is None     # before the first sample
    assert history.pose_at(1_020_000_000, "jetson_monotonic") is None   # after the newest
    history.ingest(_pose(1_200_000_000, 0.0, 0.0))
    assert history.pose_at(1_100_000_000, "jetson_monotonic") is None   # 90 ms from both samples


def test_ignores_malformed_and_out_of_order_messages(history):
    assert history.ingest(b"not json") == 0
    assert history.ingest(_pose(2_000_000_000, 0.0, 0.0)) == 1
    assert history.ingest(_pose(1_000_000_000, 0.0, 0.0)) == 0


def test_poll_bounds_malformed_backlog_without_disabling_later_receives():
    # All malformed messages must consume budget too; a bad publisher cannot
    # turn one poll into an unbounded loop inside selection scheduling.
    from types import SimpleNamespace
    history = MountPoseHistory.__new__(MountPoseHistory)
    class Receiver:
        reads = 0
        def recv(self, flags):
            self.reads += 1
            return b'invalid'
    receiver = Receiver()
    history._socket = receiver
    history._zmq = SimpleNamespace(NOBLOCK=1, Again=zmq.Again)
    assert history.poll(max_messages=7) == 0 and receiver.reads == 7
    assert history.poll(max_messages=3) == 0 and receiver.reads == 10
    for bad in [0, -1, True, 1.5]:
        with pytest.raises(ValueError): history.poll(max_messages=bad)
