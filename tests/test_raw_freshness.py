"""CPU-only final hand-off faults; no sockets, GPU or live owner."""
import threading
import time
import pytest
from common.raw_freshness import RawFreshness

def gst():
    gi=pytest.importorskip('gi');gi.require_version('Gst','1.0')
    from gi.repository import Gst
    Gst.init(None);return Gst

def until(fn):
    end=time.monotonic()+3
    while not fn():
        assert time.monotonic()<end
        time.sleep(.001)

@pytest.mark.parametrize('hold_ms',[100,250,1000])
def test_blocked_consumer_rejects_held_frame_then_delivers_latest(hold_ms):
    Gst=gst();p=Gst.parse_launch('appsrc name=src is-live=true format=time ! '
        'queue name=latest max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream ! '
        'identity name=consumer ! fakesink sync=false async=false')
    entered=threading.Event();release=threading.Event();seen=[];source=p.get_by_name('src')
    sink=p.get_by_name('consumer').get_static_pad('sink');period=Gst.SECOND//60
    guard=RawFreshness(Gst,p.get_by_name('latest').get_static_pad('sink'),sink,period_ns=period+1)
    def block(_pad,info):
        if not entered.is_set():entered.set();release.wait(3)
        return Gst.PadProbeReturn.PASS
    sink.add_probe(Gst.PadProbeType.BLOCK|Gst.PadProbeType.BUFFER,block)
    def output(_pad,info):seen.append(int(info.get_buffer().pts));return Gst.PadProbeReturn.OK
    p.get_by_name('consumer').get_static_pad('src').add_probe(Gst.PadProbeType.BUFFER,output)
    def send(i):
        b=Gst.Buffer.new();b.pts=i*period;assert source.emit('push-buffer',b)==Gst.FlowReturn.OK
    try:
        p.set_state(Gst.State.PLAYING);send(0);assert entered.wait(2)
        count=max(3,hold_ms//10)
        for i in range(1,count+1):
            send(i);until(lambda:guard.snapshot()['observed']==i+1);time.sleep(.01)
        release.set()
        # A live source keeps producing: under load the newest queued frame may itself have aged past one
        # period by the time the consumer runs, and the guard rightly rejects it too. Keep sending fresh frames
        # (60 fps) until one is delivered; it is never the held frame and never older than the newest queued.
        end=time.monotonic()+3;i=count
        while not seen:
            assert time.monotonic()<end
            i+=1;send(i);time.sleep(period/1e9)
        assert seen[0]>=count*period and seen[0]!=0
        assert guard.snapshot()['dropped']>=1
    finally:release.set();p.set_state(Gst.State.NULL)

def test_inflight_converter_buffer_is_rejected_even_with_empty_pending_queue():
    Gst=gst();p=Gst.parse_launch('appsrc name=src is-live=true format=time ! identity name=observe ! '
        'queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream ! '
        'identity name=convert ! identity name=consumer ! fakesink sync=false async=false')
    entered=threading.Event();release=threading.Event();seen=[]
    guard=RawFreshness(Gst,p.get_by_name('observe').get_static_pad('sink'),p.get_by_name('consumer').get_static_pad('sink'),period_ns=20_000_000)
    def convert(_pad,info):
        if not entered.is_set():entered.set();release.wait(2)
        return Gst.PadProbeReturn.OK
    p.get_by_name('convert').get_static_pad('src').add_probe(Gst.PadProbeType.BUFFER,convert)
    def output(_pad,info):seen.append(int(info.get_buffer().pts));return Gst.PadProbeReturn.OK
    p.get_by_name('consumer').get_static_pad('src').add_probe(Gst.PadProbeType.BUFFER,output)
    try:
        p.set_state(Gst.State.PLAYING);src=p.get_by_name('src')
        for i in range(20):
            b=Gst.Buffer.new();b.pts=i*20_000_000;assert src.emit('push-buffer',b)==Gst.FlowReturn.OK
            if i==0:assert entered.wait(2)
            until(lambda:guard.snapshot()['observed']==i+1)
        release.set();until(lambda:seen)
        assert seen==[19*20_000_000]
    finally:release.set();p.set_state(Gst.State.NULL)

def test_idle_stale_frame_is_rejected_without_new_source():
    Gst=gst();p=Gst.parse_launch('appsrc name=src is-live=true format=time ! identity name=observe ! identity name=consumer ! fakesink sync=false async=false')
    guard=RawFreshness(Gst,p.get_by_name('observe').get_static_pad('sink'),p.get_by_name('consumer').get_static_pad('sink'),period_ns=10_000_000)
    def hold(_pad,info):time.sleep(.04);return Gst.PadProbeReturn.PASS
    p.get_by_name('consumer').get_static_pad('sink').add_probe(Gst.PadProbeType.BLOCK|Gst.PadProbeType.BUFFER,hold)
    try:
        p.set_state(Gst.State.PLAYING);b=Gst.Buffer.new();b.pts=0;p.get_by_name('src').emit('push-buffer',b)
        until(lambda:guard.snapshot()['dropped']==1);assert guard.snapshot()['passed']==0
    finally:p.set_state(Gst.State.NULL)


@pytest.mark.parametrize('hold_ms',[100,250,1000])
def test_pi_decode_availability_continues_while_overlay_consumer_is_held(monkeypatch,hold_ms):
    Gst=gst()
    import gi
    try:gi.require_version("GstVideo","1.0")
    except ValueError:pytest.skip("GstVideo typelib unavailable; run Pi CPU fixture on target")
    import rpi.display.video as video
    required=['videotestsrc','videoconvert','overlaycomposition','input-selector']
    if any(Gst.ElementFactory.find(n) is None for n in required):pytest.skip('CPU Pi display fixture plugins unavailable')
    monkeypatch.setattr(video,'receiver_description',lambda **kw:
        'videotestsrc is-live=true ! video/x-raw,format=I420,width=64,height=64,framerate=30/1 ! '
        'identity name=return_depay ! identity name=return_parse ! identity name=return_decoder ! '
        'queue name=return_decoded max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream ! identity name=decoded')
    class Recovery:
        def __init__(self,*args,**kwargs):pass
        def close(self):pass
    monkeypatch.setattr(video,'ReceiverRecovery',Recovery)
    available=[];entered=threading.Event();release=threading.Event();armed=threading.Event();output=[]
    v=video.ReturnVideo(port=5002,jitter_ms=0,sink='fakesink sync=false async=false',width=64,height=64,on_frame=lambda:available.append(time.monotonic_ns()),identity_enabled=False)
    def hold(_pad,info):
        if armed.is_set() and not entered.is_set():entered.set();release.wait(3)
        return Gst.PadProbeReturn.PASS
    def seen(_pad,info):output.append(int(info.get_buffer().pts));return Gst.PadProbeReturn.OK
    overlay=v.pipeline.get_by_name('overlay')
    overlay.get_static_pad('sink').add_probe(Gst.PadProbeType.BLOCK|Gst.PadProbeType.BUFFER,hold)
    overlay.get_static_pad('src').add_probe(Gst.PadProbeType.BUFFER,seen)
    try:
        v.start();v.show_live(True)
        until(lambda:len(available)>=3 and len(output)>=3)
        armed.set();assert entered.wait(2)
        initial=len(available);time.sleep(hold_ms/1000)
        assert len(available)-initial>=max(1,hold_ms//50)
        release.set();until(lambda:len(output)>=5)
        assert len(set(output[-5:]))==5
    finally:release.set();v.stop()


@pytest.mark.parametrize('hold_ms',[100,250,1000])
def test_pc_actual_reader_resumes_with_fresh_frame_after_gui_stall(monkeypatch,hold_ms):
    Gst=gst()
    for name in ['videotestsrc','openh264enc','avdec_h264','videoconvert']:
        if Gst.ElementFactory.find(name) is None:pytest.skip('CPU reader fixture plugin '+name)
    import common.return_rtp as transport
    import pc.ui as ui
    monkeypatch.setattr(transport,'receiver_head',lambda *a,**kw:
        'videotestsrc is-live=true pattern=ball ! video/x-raw,format=I420,width=64,height=64,framerate=30/1 ! '
        'openh264enc gop-size=15 complexity=low ! ')
    class Recovery:
        def __init__(self,*a,**kw):pass
        def on_message(self,*a):pass
    monkeypatch.setattr(transport,'ReceiverRecovery',Recovery)
    monkeypatch.setattr(ui,'return_decoder_description',lambda Gst:('CPU fixture','avdec_h264 name=return_decoder max-threads=1'))
    reader=ui.GstReturnVideo(5002,Gst.SECOND//10)
    try:
        until(lambda:reader._raw_freshness.snapshot()['passed']>=3)
        assert reader.read()[0]
        time.sleep(hold_ms/1000)
        # The untouched production appsink drops while the GUI does not read.
        sample=reader._appsink.emit('try-pull-sample',Gst.SECOND//10)
        assert sample is not None
        running=reader._pipeline.get_clock().get_time()-reader._pipeline.get_base_time()
        assert 0<=running-int(sample.get_buffer().pts)<Gst.SECOND//10
        assert reader.read()[0] and not reader.eos
    finally:reader.release()
