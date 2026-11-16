"""CPU native RTP session/queue contract: no device or network sockets."""
import pytest
import struct
import threading

from common.return_rtp import sender_rtp_path


def test_final_wire_resync_preserves_bytes_and_pts_while_grouping_complete_aus():
    gi=pytest.importorskip('gi')
    try:gi.require_version('Gst','1.0')
    except ValueError:pytest.skip('Gst typelib unavailable')
    from gi.repository import Gst
    import numpy as np
    Gst.init(None)
    if Gst.ElementFactory.find('openh264enc') is None:pytest.skip('CPU encoder unavailable')
    pipeline=Gst.parse_launch('appsrc name=source format=time is-live=true '
        'caps=video/x-raw,format=I420,width=512,height=384,framerate=30/1 ! '
        'openh264enc bitrate=8000000 gop-size=1 ! h264parse ! '
        +sender_rtp_path(pay_name='pay')+'fakesink sync=false async=false '
        'appsrc name=feedback format=time is-live=true caps=application/x-rtcp ! return_session.recv_rtcp_sink_0')
    pipeline.get_by_name('pay').set_property('ssrc',0x10203040)
    batches={name:[] for name in ('pay','return_session','return_wire')}
    first=threading.Event();key_requested=threading.Event()
    def observe(_pad,info,name):
        if info.type&Gst.PadProbeType.BUFFER_LIST:
            buffers=info.get_buffer_list();items=[buffers.get(i) for i in range(buffers.length())]
        else:items=[info.get_buffer()]
        batches[name].append([(int(b.pts),int(b.dts),int(b.duration),int(b.get_flags()),
            b.extract_dup(0,b.get_size())) for b in items])
        if name=='return_wire':first.set()
        return Gst.PadProbeReturn.OK
    for name in batches:
        pad=pipeline.get_by_name(name).get_static_pad('send_rtp_src_0' if name=='return_session' else 'src')
        pad.add_probe(Gst.PadProbeType.BUFFER|Gst.PadProbeType.BUFFER_LIST,observe,name)
    def event(_pad,info):
        value=info.get_event().get_structure()
        if value is not None and value.get_name()=='GstForceKeyUnit':key_requested.set()
        return Gst.PadProbeReturn.OK
    pipeline.get_by_name('pay').get_static_pad('sink').add_probe(Gst.PadProbeType.EVENT_UPSTREAM,event)
    try:
        pipeline.set_state(Gst.State.PLAYING);source=pipeline.get_by_name('source')
        for index in range(3):
            first.clear()
            data=np.random.default_rng(index).integers(0,256,512*384*3//2,dtype=np.uint8).tobytes()
            buffer=Gst.Buffer.new_wrapped(data);buffer.pts=index*33_333_333;buffer.duration=33_333_333
            assert source.emit('push-buffer',buffer)==Gst.FlowReturn.OK
            assert first.wait(2)
        assert first.wait(2)
        # Native compound RR+PLI for this exact sender, no UDP/network sockets.
        # Removing the sender capsfilter must not remove keyframe recovery.
        rr=struct.pack('!BBHI',0x80,201,1,0x55667788)
        pli=struct.pack('!BBHII',0x81,206,2,0x55667788,0x10203040)
        assert pipeline.get_by_name('feedback').emit('push-buffer',Gst.Buffer.new_wrapped(rr+pli))==Gst.FlowReturn.OK
        assert key_requested.wait(2)
        source.emit('end-of-stream');pipeline.get_by_name('feedback').emit('end-of-stream')
        message=pipeline.get_bus().timed_pop_filtered(5*Gst.SECOND,Gst.MessageType.EOS|Gst.MessageType.ERROR)
        assert message is not None and message.type==Gst.MessageType.EOS
        assert [item for batch in batches['return_session'] for item in batch]==[item for batch in batches['return_wire'] for item in batch]
        assert list(map(len,batches['pay']))==list(map(len,batches['return_session']))
        assert max(map(len,batches['return_wire']))>20
        assert sum(map(len,batches['return_wire']))>10*len(batches['return_wire'])
        queue=pipeline.get_by_name('return_wire')
        with queue.mailbox.condition:
            assert queue.mailbox.pending is None and not queue.mailbox.partial
            assert queue.mailbox.counts['admitted']==3
    finally:pipeline.set_state(Gst.State.NULL);pipeline.get_state(Gst.SECOND)
