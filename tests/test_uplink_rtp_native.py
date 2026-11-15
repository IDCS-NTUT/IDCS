"""Independent native RTP oracle: cold task stalls cannot evict NAL fragments."""
import struct
import threading

import pytest


@pytest.mark.parametrize('evict', [True, False])
def test_cold_native_task_preserves_packets_only_without_latency_eviction(evict):
    gi = pytest.importorskip('gi')
    try:
        gi.require_version('Gst', '1.0')
    except ValueError:
        pytest.skip('Gst typelib unavailable')
    from gi.repository import Gst
    Gst.init(None)
    if Gst.ElementFactory.find('rtpjitterbuffer') is None:
        pytest.skip('native RTP plugin unavailable')
    p = Gst.parse_launch(
        'appsrc name=src is-live=true format=time '
        'caps="application/x-rtp,media=video,encoding-name=H264,payload=96,clock-rate=90000" ! '
        'rtpjitterbuffer name=j latency=50 drop-on-latency=' + str(evict).lower() +
        ' ! appsink name=out sync=false async=false')
    entered, release = threading.Event(), threading.Event()
    first = True
    def stall(_pad, _info):
        nonlocal first
        if first:
            first = False
            entered.set()
            release.wait(3)
        return Gst.PadProbeReturn.OK
    p.get_by_name('j').get_static_pad('src').add_probe(Gst.PadProbeType.BUFFER, stall)
    received = []
    try:
        p.set_state(Gst.State.PLAYING)
        src = p.get_by_name('src')
        def send(i):
            raw = struct.pack('!BBHII', 0x80, 96, i, i * 1500, 42) + b'\x67fixture'
            b = Gst.Buffer.new_wrapped(raw)
            b.pts = i * Gst.SECOND // 60
            assert src.emit('push-buffer', b) == Gst.FlowReturn.OK
        send(0)
        assert entered.wait(2), 'native output task did not start'
        # Queue >50ms of independent RTP timestamps while the output task is
        # held. Wait for native input processing, rather than assuming a sleep
        # proves the input task consumed the last packet.
        consumed = threading.Event()
        def last(_pad, info):
            if struct.unpack('!H', info.get_buffer().extract_dup(2, 2))[0] == 19:
                consumed.set()
            return Gst.PadProbeReturn.OK
        p.get_by_name('j').get_static_pad('sink').add_probe(Gst.PadProbeType.BUFFER, last)
        for i in range(1, 20):
            send(i)
        assert consumed.wait(2), 'native input task did not consume fixture'
        # EOS follows the last chain call, fencing its insertion into jitter.
        eos = threading.Event()
        def fence(_pad, info):
            if info.get_event().type == Gst.EventType.EOS:
                eos.set()
            return Gst.PadProbeReturn.OK
        p.get_by_name('j').get_static_pad('sink').add_probe(Gst.PadProbeType.EVENT_DOWNSTREAM, fence)
        src.emit('end-of-stream')
        assert eos.wait(2), 'native input task did not fence final packet'
        release.set()
        sink = p.get_by_name('out')
        while True:
            sample = sink.emit('try-pull-sample', Gst.SECOND)
            if sample is None:
                break
            received.append(struct.unpack('!H', sample.get_buffer().extract_dup(2, 2))[0])
        if evict:
            assert len(received) < 20 and received != list(range(20))
            assert p.get_by_name('j').get_property('stats').get_value('num-lost') == 0
        else:
            assert received == list(range(20))
    finally:
        release.set()
        p.set_state(Gst.State.NULL)
