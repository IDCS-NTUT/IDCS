"""CPU decode receipts for a bounded native canary, never a control input."""
import time


def timestamp_progress(samples,count=30):
    if len(samples)<count:return False
    recent=samples[-count:]
    return (all(0<=item['pts_ns']<(1<<63)-1 for item in recent)
        and all(right['pts_ns']>left['pts_ns']
            and 0<right['received_ns']-left['received_ns']<=100_000_000
            for left,right in zip(recent,recent[1:])))


def decode_window(samples,*,start_ns,end_ns):
    if end_ns<=start_ns:raise ValueError('positive decode window required')
    warm=[item for item in samples if start_ns<=item['received_ns']<=end_ns]
    stamps=[item['received_ns'] for item in warm]
    pts=[item['pts_ns'] for item in warm]
    gaps=([stamps[0]-start_ns]+[right-left for left,right in zip(stamps,stamps[1:])]
        +[end_ns-stamps[-1]]) if stamps else [end_ns-start_ns]
    fps=len(warm)*1e9/(end_ns-start_ns)
    max_gap=max(gaps)/1e6
    strict=(all(right>left for left,right in zip(stamps,stamps[1:]))
        and all(right>left for left,right in zip(pts,pts[1:])))
    return dict(passed=bool(len(warm)>=20 and fps>=28 and max_gap<=100 and strict),
        decoded_frames=len(warm),fps=fps,max_gap_ms=max_gap,strict_decode_receipts_and_pts=strict,
        window_start_ns=start_ns,window_end_ns=end_ns,clock='jetson-local monotonic_ns',
        limits=dict(min_fps=28,max_gap_ms=100,min_decoded_frames=20),
        scope='actual loopback CPU decode of native return; not optical/Pi/network-loss qualification')


class ReturnDecodeMonitor:
    def __init__(self):
        import gi
        gi.require_version('Gst','1.0')
        from gi.repository import Gst
        from common.return_rtp import receiver_head,ReceiverRecovery
        from common.rtp_identity import parse_rtp_identity
        Gst.init(None);self.Gst=Gst;self.samples=[];self.errors=[];self.encoded=[];self.markers=[];self.parsed=[]
        self.drop_events=[]
        self.started_ns=time.monotonic_ns();self.warm_ready_ns=None
        self.pipeline=Gst.parse_launch(receiver_head(15997,20,feedback_host='127.0.0.1',
            feedback_port=15998,sender_report_port=15999)+
            'h264parse name=return_parse ! openh264dec name=canary_decoder ! fakesink name=decoded sync=false async=false')
        self.decoder=self.pipeline.get_by_name('canary_decoder')
        self.recovery=ReceiverRecovery(self.pipeline)
        def bus_message(_bus,message,_data):
            if message.type==Gst.MessageType.ELEMENT:
                data=message.get_structure()
                if data is not None and data.get_name()=='drop-msg':
                    self.drop_events.append(dict(posted_ns=time.monotonic_ns(),details=data.to_string()))
            return Gst.BusSyncReply.PASS
        self.pipeline.get_bus().set_sync_handler(bus_message,None)
        def decoded(_pad,info):
            buffer=info.get_buffer()
            if buffer is not None:
                self.samples.append(dict(received_ns=time.monotonic_ns(),pts_ns=int(buffer.pts)))
            return Gst.PadProbeReturn.OK
        self.pipeline.get_by_name('decoded').get_static_pad('sink').add_probe(Gst.PadProbeType.BUFFER,decoded)
        def encoded(_pad,info):
            buffer=info.get_buffer()
            if buffer is not None:self.encoded.append(dict(received_ns=time.monotonic_ns(),pts_ns=int(buffer.pts)))
            return Gst.PadProbeReturn.OK
        def packet(_pad,info):
            buffer=info.get_buffer()
            if buffer is not None:
                header=parse_rtp_identity(buffer.extract_dup(0,min(12,buffer.get_size())))
                if header.marker:self.markers.append(dict(received_ns=time.monotonic_ns(),pts_ns=int(buffer.pts),
                    rtp_timestamp=header.key.timestamp,ssrc=header.key.ssrc,sequence=header.sequence))
            return Gst.PadProbeReturn.OK
        depay=self.pipeline.get_by_name('return_depay')
        depay.get_static_pad('src').add_probe(Gst.PadProbeType.BUFFER,encoded)
        depay.get_static_pad('sink').add_probe(Gst.PadProbeType.BUFFER,packet)
        def parsed(_pad,info):
            buffer=info.get_buffer()
            if buffer is not None:self.parsed.append(dict(received_ns=time.monotonic_ns(),pts_ns=int(buffer.pts),
                dts_ns=int(buffer.dts),duration_ns=int(buffer.duration)))
            return Gst.PadProbeReturn.OK
        self.pipeline.get_by_name('return_parse').get_static_pad('src').add_probe(Gst.PadProbeType.BUFFER,parsed)
        if self.pipeline.set_state(Gst.State.PLAYING)==Gst.StateChangeReturn.FAILURE:
            self.close();raise RuntimeError('canary return decoder startup failed')

    def wait_warm(self,timeout_s=6):
        deadline=time.monotonic()+timeout_s
        while time.monotonic()<deadline:
            if all(timestamp_progress(list(values)) for values in (self.markers,self.parsed,self.samples)):
                self.warm_ready_ns=time.monotonic_ns();return
            time.sleep(.005)
        raise TimeoutError('return decoder did not acquire 30 consecutive valid progressing timestamps')

    def close(self):
        Gst=self.Gst;bus=self.pipeline.get_bus()
        while True:
            message=bus.pop_filtered(Gst.MessageType.ERROR|Gst.MessageType.ELEMENT)
            if message is None:break
            if message.type==Gst.MessageType.ERROR:self.errors.append(str(message.parse_error()))
            else:self.recovery.on_message(bus,message)
        stable=self.decoder==self.pipeline.get_by_name('canary_decoder')
        caps=self.decoder.get_static_pad('sink').get_current_caps()
        stats=self.recovery.stats();self.recovery.close()
        self.pipeline.set_state(Gst.State.NULL);self.pipeline.get_state(Gst.SECOND)
        self.pipeline.get_bus().set_sync_handler(None,None)
        return dict(samples=list(self.samples),encoded=list(self.encoded),parsed=list(self.parsed),rtp_markers=list(self.markers),
            errors=list(self.errors),receiver=stats,
            decoder_rebuilt=not stable,native=Gst.version_string(),decoder='openh264dec',
            drop_events=list(self.drop_events),
            encoded_caps=None if caps is None else caps.to_string(),warm_ready_ns=self.warm_ready_ns,
            cold_start_to_warm_ms=None if self.warm_ready_ns is None else (self.warm_ready_ns-self.started_ns)/1e6)
