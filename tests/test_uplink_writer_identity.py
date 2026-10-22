"""Native CPU payloader contract, independent full-packet marker oracle."""
import pytest


def test_fragmented_h264_lists_have_one_tail_marker_and_preserve_exact_identity():
    gi=pytest.importorskip('gi')
    try:gi.require_version('Gst','1.0')
    except ValueError:pytest.skip('Gst typelib unavailable')
    from gi.repository import Gst
    import numpy as np
    from pc.video_writer import GstVideoWriter
    from common.rtp_identity import parse_rtp_identity
    Gst.init(None)
    if Gst.ElementFactory.find('openh264enc') is None:pytest.skip('CPU encoder unavailable')
    pipeline=('appsrc name=src is-live=true format=time '
        'caps=video/x-raw,format=BGR,width=512,height=384,framerate=60/1 ! '
        'videoconvert ! video/x-raw,format=I420 ! openh264enc gop-size=1 bitrate=8000000 ! '
        'h264parse ! rtph264pay name=rtp_pay pt=96 mtu=400 aggregate-mode=none ! '
        'fakesink sync=false async=false')
    writer=GstVideoWriter(pipeline,fps=60,verified_rtp_headers=True)
    oracle=[];counts=[];violations=[]
    def inspect(_pad,info):
        if info.type & Gst.PadProbeType.BUFFER_LIST:
            buffers=info.get_buffer_list();items=[buffers.get(i) for i in range(buffers.length())]
            counts.append(len(items))
        else:items=[info.get_buffer()];counts.append(1)
        for i,buffer in enumerate(items):
            packet=parse_rtp_identity(buffer.extract_dup(0,12))
            if packet.marker:
                if i!=len(items)-1:violations.append('non-tail marker')
                frame=buffer.get_reference_timestamp_meta(writer._frame_id_caps)
                stamp=buffer.get_reference_timestamp_meta(writer._source_time_caps)
                oracle.append((packet.key.ssrc,packet.key.timestamp,
                    None if frame is None else int(frame.timestamp),
                    None if stamp is None else int(stamp.timestamp)))
        return Gst.PadProbeReturn.OK
    writer._pipeline.get_by_name('rtp_pay').get_static_pad('src').add_probe(
        Gst.PadProbeType.BUFFER|Gst.PadProbeType.BUFFER_LIST,inspect)
    try:
        for index in range(3):
            frame=np.random.default_rng(index).integers(0,256,(384,512,3),dtype=np.uint8)
            assert writer.write(frame,frame_id=index+11,source_time_ns=10_000_000_000+index)
        writer.end_of_stream()
        message=writer._pipeline.get_bus().timed_pop_filtered(5*Gst.SECOND,Gst.MessageType.EOS|Gst.MessageType.ERROR)
        assert message is not None and message.type==Gst.MessageType.EOS
        headers=[writer.wait_identity_header(.1) for _ in range(3)]
        assert all(header is not None for header in headers)
        actual=[(h['rtp_ssrc'],h['rtp_timestamp'],h['frame_id'],h['source_time_ns']) for h in headers]
        assert actual==oracle and len(oracle)==3 and not violations
        assert max(counts)>20  # Exercise genuinely fragmented keyframes.
        assert [(h['frame_id'],h['source_time_ns']) for h in headers]==[
            (i+11,10_000_000_000+i) for i in range(3)]
        assert writer.identity_report()['rtp_packets']==sum(counts)
        assert writer.identity_report()['rtp_missing_meta']==0
    finally:writer.release()
