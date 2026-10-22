from __future__ import annotations

import numpy as np
import time

from pc.streamer import Gst, GstVideoWriter


def test_appsrc_end_of_stream_uses_available_gobject_signal() -> None:
    Gst.init(None)
    writer = GstVideoWriter(
        "appsrc name=src is-live=true format=time "
        "caps=video/x-raw,format=BGR,width=2,height=2,framerate=30/1 ! "
        "fakesink sync=false",
        fps=30,
    )
    try:
        before=time.monotonic_ns()
        assert writer.write(np.zeros((2, 2, 3), dtype=np.uint8))
        report=writer.identity_report()
        assert before<=report['first_input_local_ns']<=time.monotonic_ns()
        assert report['first_packet_local_ns'] is report['first_marker_local_ns'] is None
        writer.end_of_stream()
        message = writer._pipeline.get_bus().timed_pop_filtered(
            2 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR
        )
        assert message is not None and message.type == Gst.MessageType.EOS
    finally:
        writer.release()


def test_resident_clock_includes_idle_time_not_only_pushed_frame_count() -> None:
    Gst.init(None)
    writer = GstVideoWriter(
        "appsrc name=src is-live=true format=time "
        "caps=video/x-raw,format=BGR,width=2,height=2,framerate=30/1 ! fakesink sync=false",
        fps=30, continuous_clock=True,
    )
    try:
        image=np.zeros((2,2,3),dtype=np.uint8)
        assert writer.write(image)
        first=writer._last_pts
        time.sleep(.12)
        assert writer.write(image)
        assert writer._last_pts-first>=100_000_000
    finally:
        writer.release()
