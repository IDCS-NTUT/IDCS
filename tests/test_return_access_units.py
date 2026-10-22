"""Native CPU queue contract: bounded backpressure, original packet bytes/PTS."""
import threading
import time

import pytest

from common.return_rtp import RETURN_PACKET_QUEUE
from common.uplink_rtp import UPLINK_PACKET_QUEUE


@pytest.mark.parametrize('description,name,interval,capacity',[
    (RETURN_PACKET_QUEUE,'return_packets',33_333_333,4),
    (UPLINK_PACKET_QUEUE,'rtp_packets',16_666_666,7),
])
def test_decoder_stall_does_not_immediately_block_packet_drain_or_drop_aus(description,name,interval,capacity):
    gi=pytest.importorskip('gi')
    try:gi.require_version('Gst','1.0')
    except ValueError:pytest.skip('Gst typelib unavailable')
    from gi.repository import Gst
    Gst.init(None)
    pipeline=Gst.parse_launch('appsrc name=source format=time ! '+description+
        'fakesink name=consumer sync=false async=false')
    source=pipeline.get_by_name('source');queue=pipeline.get_by_name(name)
    source.set_property('caps',Gst.Caps.from_string('application/x-rtp,media=video,encoding-name=H264,clock-rate=90000,payload=97'))
    entered=threading.Event();release=threading.Event();complete=threading.Event()
    input_seen=[];output=[];errors=[]
    originals=[(i*interval,bytes([i])*8) for i in range(capacity+4)]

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
            buffer=Gst.Buffer.new_wrapped(payload);buffer.pts=pts;buffer.duration=interval
            assert source.emit('push-buffer',buffer)==Gst.FlowReturn.OK
        assert entered.wait(1)
        deadline=time.monotonic()+1
        while queue.get_property('current-level-buffers')<capacity and time.monotonic()<deadline:
            time.sleep(.001)
        assert queue.get_property('current-level-buffers')==capacity
        # Bounded media-time capacity plus Gst's crossing buffer; no timed wait.
        assert len(input_seen)>=capacity+1
        assert queue.get_property('leaky')==0
        time.sleep(.02)
        assert len(input_seen)<=capacity+2  # In-flight sink call plus bounded queue.
        release.set()
        assert complete.wait(1)
        assert not errors and output==originals
        assert pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR) is None
    finally:
        release.set();pipeline.set_state(Gst.State.NULL);pipeline.get_state(Gst.SECOND)
