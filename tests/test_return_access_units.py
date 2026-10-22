"""Native CPU queue contract: bounded backpressure, original packet bytes/PTS."""
import threading
import time

import pytest

from common.return_rtp import RETURN_PACKET_QUEUE


def test_decoder_stall_does_not_immediately_block_packet_drain_or_drop_aus():
    gi=pytest.importorskip('gi')
    try:gi.require_version('Gst','1.0')
    except ValueError:pytest.skip('Gst typelib unavailable')
    from gi.repository import Gst
    Gst.init(None)
    pipeline=Gst.parse_launch('appsrc name=source format=time ! '+RETURN_PACKET_QUEUE+
        'fakesink name=consumer sync=false async=false')
    source=pipeline.get_by_name('source');queue=pipeline.get_by_name('return_packets')
    source.set_property('caps',Gst.Caps.from_string('application/x-rtp,media=video,encoding-name=H264,clock-rate=90000,payload=97'))
    entered=threading.Event();release=threading.Event();complete=threading.Event()
    input_seen=[];output=[];errors=[]
    originals=[(i*33_333_333,bytes([i])*8) for i in range(8)]

    def upstream(_pad,info):
        input_seen.append(int(info.get_buffer().pts))
        return Gst.PadProbeReturn.OK

    def consume(_pad,info):
        if not output:
            entered.set()
            if not release.wait(2):errors.append('test consumer release timed out')
        buffer=info.get_buffer()
        output.append((int(buffer.pts),buffer.extract_dup(0,buffer.get_size())))
        if len(output)==len(originals):complete.set()
        return Gst.PadProbeReturn.OK

    source.get_static_pad('src').add_probe(Gst.PadProbeType.BUFFER,upstream)
    pipeline.get_by_name('consumer').get_static_pad('sink').add_probe(Gst.PadProbeType.BUFFER,consume)
    try:
        pipeline.set_state(Gst.State.PLAYING)
        for pts,payload in originals:
            buffer=Gst.Buffer.new_wrapped(payload);buffer.pts=pts;buffer.duration=33_333_333
            assert source.emit('push-buffer',buffer)==Gst.FlowReturn.OK
        assert entered.wait(1)
        deadline=time.monotonic()+1
        while queue.get_property('current-level-buffers')<4 and time.monotonic()<deadline:
            time.sleep(.001)
        assert queue.get_property('current-level-buffers')==4
        # Three nominal intervals plus Gst's crossing buffer; no timed wait.
        assert len(input_seen)>=5
        assert queue.get_property('leaky')==0
        time.sleep(.02)
        assert len(input_seen)<=6  # In-flight sink call plus bounded queue, never all eight.
        release.set()
        assert complete.wait(1)
        assert not errors and output==originals
        assert pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR) is None
    finally:
        release.set();pipeline.set_state(Gst.State.NULL);pipeline.get_state(Gst.SECOND)
