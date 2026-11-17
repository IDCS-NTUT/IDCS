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


def test_va_device_selection_is_explicit_and_rejects_pipeline_fragments(tmp_path):
    import json
    import pytest
    from pc.video_writer import va_encoder_factory
    path=tmp_path/'host-context.json'
    assert va_encoder_factory(path)=='vah264enc'
    path.write_text(json.dumps(dict(va_encoder_factory='varenderD129h264enc')))
    assert va_encoder_factory(path)=='varenderD129h264enc'
    for value in ['vah264enc ! fakesink','x264enc',None]:
        path.write_text(json.dumps(dict(va_encoder_factory=value)))
        with pytest.raises(ValueError,match='sealed VA'):
            va_encoder_factory(path)


def test_private_warm_frames_are_fenced_and_resume_requests_serialized_idr():
    from types import SimpleNamespace
    from pc.video_writer import GstVideoWriter
    Gst.init(None)
    writer=object.__new__(GstVideoWriter)
    writer._frame_id_caps=Gst.Caps.from_string('timestamp/x-idcs-frame-counter')
    writer._standby_frames=0;writer._standby_error=None;writer._resume_keyframe=False
    def info(identity):
        buffer=Gst.Buffer.new_allocate(None,1,None);buffer.pts=123
        if identity is not None:buffer.add_reference_timestamp_meta(writer._frame_id_caps,identity,Gst.CLOCK_TIME_NONE)
        return SimpleNamespace(get_buffer=lambda:buffer)
    events=[];pad=SimpleNamespace(push_event=lambda e:events.append(e) or True)
    warm=info(0)
    assert writer._standby_probe(None,warm)==Gst.PadProbeReturn.DROP
    assert writer._standby_frames==1
    writer._resume_probe(pad,warm)
    live=info(99)
    writer._resume_probe(pad,live)
    assert len(events)==1
    structure=events[0].get_structure()
    assert structure.get_name()=='GstForceKeyUnit' and structure.get_value('all-headers')
    assert writer._standby_probe(None,live)==Gst.PadProbeReturn.OK
    writer._resume_probe(pad,live);assert len(events)==1
    assert writer._standby_probe(None,info(None))==Gst.PadProbeReturn.DROP
    assert writer._standby_error=='encoded frame lost identity before standby fence'
