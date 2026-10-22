"""CPU native RTP session/queue contract: no device or network sockets."""
import pytest

from common.return_rtp import RETURN_WIRE_QUEUE


def test_final_wire_queue_preserves_native_batches_bytes_and_pts():
    gi=pytest.importorskip('gi')
    try:gi.require_version('Gst','1.0')
    except ValueError:pytest.skip('Gst typelib unavailable')
    from gi.repository import Gst
    import numpy as np
    Gst.init(None)
    if Gst.ElementFactory.find('openh264enc') is None:pytest.skip('CPU encoder unavailable')
    pipeline=Gst.parse_launch('appsrc name=source format=time is-live=true '
        'caps=video/x-raw,format=I420,width=512,height=384,framerate=30/1 ! '
        'openh264enc bitrate=8000000 gop-size=1 ! h264parse ! rtph264pay name=pay pt=97 mtu=400 ! '
        'session.send_rtp_sink_0 rtpbin name=session rtp-profile=avpf '
        'session.send_rtp_src_0 ! '+RETURN_WIRE_QUEUE+'fakesink sync=false async=false')
    batches={name:[] for name in ('session','return_wire')}
    def observe(_pad,info,name):
        if info.type&Gst.PadProbeType.BUFFER_LIST:
            buffers=info.get_buffer_list();items=[buffers.get(i) for i in range(buffers.length())]
        else:items=[info.get_buffer()]
        batches[name].append([(int(b.pts),int(b.dts),int(b.duration),int(b.get_flags()),
            b.extract_dup(0,b.get_size())) for b in items])
        return Gst.PadProbeReturn.OK
    for name in batches:
        pad=pipeline.get_by_name(name).get_static_pad('send_rtp_src_0' if name=='session' else 'src')
        pad.add_probe(Gst.PadProbeType.BUFFER|Gst.PadProbeType.BUFFER_LIST,observe,name)
    try:
        pipeline.set_state(Gst.State.PLAYING);source=pipeline.get_by_name('source')
        for index in range(3):
            data=np.random.default_rng(index).integers(0,256,512*384*3//2,dtype=np.uint8).tobytes()
            buffer=Gst.Buffer.new_wrapped(data);buffer.pts=index*33_333_333;buffer.duration=33_333_333
            assert source.emit('push-buffer',buffer)==Gst.FlowReturn.OK
        source.emit('end-of-stream')
        message=pipeline.get_bus().timed_pop_filtered(5*Gst.SECOND,Gst.MessageType.EOS|Gst.MessageType.ERROR)
        assert message is not None and message.type==Gst.MessageType.EOS
        assert batches['session']==batches['return_wire']
        assert max(map(len,batches['return_wire']))>20
        assert sum(map(len,batches['return_wire']))>10*len(batches['return_wire'])
        queue=pipeline.get_by_name('return_wire')
        assert queue.get_property('leaky')==0
        assert queue.get_property('max-size-bytes')==524288
        assert queue.get_property('max-size-time')==100_000_000
    finally:pipeline.set_state(Gst.State.NULL);pipeline.get_state(Gst.SECOND)
