"""Native input-selector handover with an admission-time epoch fence.

Gst/pyds are injected; importing this module opens no device. Call switch from
the owner-control thread, never from a streaming callback. The caller must
quiesce motion and retire source-scoped ROI/selector state before activation.

Camera/synthetic native handover is component-tested, not operationally
qualified: PC RTP identity, ROI retirement and production integration remain
separate gates. See docs/resident_runtime_implementation.md for retained
failures, their fixes and the bounded camera-only qualification evidence.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading
import time


@dataclass(frozen=True)
class NativeFrameStamp:
    source:str
    token:object
    pts_ns:int
    admitted_ns:int
    header:object | None=None


class NativeResetSender:
    """Official C reset/send APIs with GIL release during synchronous dispatch.

    Gst may drain an output callback while handling the serialized reset. A
    binding that holds Python's GIL while waiting can deadlock that callback.
    CDLL releases the GIL; the event is transferred directly to Gst, with no
    fabricated GI boxed object or cross-language ownership conversion.
    """
    def __init__(self):
        import ctypes
        import ctypes.util
        self.helper=ctypes.CDLL('/opt/nvidia/deepstream/deepstream/lib/libnvdsgst_helper.so')
        self.gst=ctypes.CDLL(ctypes.util.find_library('gstreamer-1.0'))
        self.new=self.helper.gst_nvevent_new_stream_reset
        self.new.argtypes=[ctypes.c_uint];self.new.restype=ctypes.c_void_p
        self.send=self.gst.gst_element_send_event
        self.send.argtypes=[ctypes.c_void_p,ctypes.c_void_p];self.send.restype=ctypes.c_int

    def __call__(self,element,source):
        event=self.new(source)
        if not event:raise RuntimeError('native stream-reset allocation failed')
        return bool(self.send(element,event))  # Gst takes ownership even on refusal.


class NativeSourceSwitch:
    def __init__(self,pipeline,Gst,pyds,*,sources=('camera','sim'),clock=time.monotonic_ns,
                 reset_sender=None,completion_pad=None,batch_pad=None,fixed_sources=(),header_source=None):
        self.pipeline,self.gst,self.pyds,self.clock=pipeline,Gst,pyds,clock
        self.selector=pipeline.get_by_name('source_selector')
        self.tracker=pipeline.get_by_name('tracker')
        if self.selector is None or self.tracker is None:raise ValueError('selector/tracker required')
        if not hasattr(pyds,'gst_element_send_nvevent_new_stream_reset'):
            raise ValueError('installed pyds cannot send native stream reset')
        self.reset_sender=reset_sender or pyds.gst_element_send_nvevent_new_stream_reset
        self.sources=tuple(sources)
        self.pads={name:self.selector.get_static_pad(f'sink_{index}') for index,name in enumerate(sources)}
        if any(pad is None for pad in self.pads.values()):raise ValueError('source selector pads missing')
        self.output=self.selector.get_static_pad('src')
        self.seen={}
        self.first_seen={}
        self.input_stages={}
        self.switch_timings=[]
        self.reconfigure_blocked={source:0 for source in fixed_sources}
        if not set(fixed_sources)<=set(sources):raise ValueError('unknown fixed capture source')
        self.current=None
        self.header_source=header_source
        self.epoch_rejected=0
        self.pending=OrderedDict()
        self.lock=threading.Lock()
        self.drained=threading.Condition(self.lock)
        self.inflight=set()
        self.encoding=set()
        self.batch_rekey=batch_pad is not None
        self.batch_keys=[]
        self.encoded_keys=[]
        self.drain_required=completion_pad is not None
        self.track_ingress=self.drain_required or batch_pad is not None
        self.fault=None
        self.input_faults={}
        self.encoded=0
        self.unmatched_completion=0
        self.last_encoded_pts=None
        self.switching=False
        self.reset_count=self.rejected=self.admitted=self.switch_dropped=0
        self.probes=[]
        for source,pad in self.pads.items():
            probe=pad.add_probe(Gst.PadProbeType.BUFFER,self._seen,source)
            self.probes.append((pad,probe))
            if source in fixed_sources:
                self.probes.append((pad,pad.add_probe(Gst.PadProbeType.EVENT_UPSTREAM,self._upstream,source)))
        self.probes.append((self.output,self.output.add_probe(Gst.PadProbeType.BUFFER,self._admit)))
        if completion_pad is not None:
            self.probes.append((completion_pad,completion_pad.add_probe(Gst.PadProbeType.BUFFER,self._encoded)))
        if batch_pad is not None:
            self.probes.append((batch_pad,batch_pad.add_probe(Gst.PadProbeType.BUFFER,self._batch)))

    def _seen(self,pad,info,source):
        with self.lock:
            if source not in self.input_faults:
                now=self.clock();self.seen[source]=now;self.first_seen.setdefault(source,now)
        return self.gst.PadProbeReturn.OK

    def input_diagnostics(self):
        """Actual local input/transport receipts; never a readiness substitute."""
        with self.lock:
            result=dict(clock='jetson-local monotonic_ns',first_decoded_ns=dict(self.first_seen),
                last_decoded_ns=dict(self.seen),
                stages={name:dict(value) for name,value in self.input_stages.items()},
                switch_timings=[dict(row) for row in self.switch_timings])
        jitter=self.pipeline.get_by_name('rtp_jitter')
        if jitter is None:
            session=self.pipeline.get_by_name('uplink_session')
            if session is not None:
                # rtpbin owns its SSRC-scoped jitterbuffer dynamically.
                iterator=session.iterate_recurse()
                while True:
                    iteration_result,element=iterator.next()
                    if iteration_result!=self.gst.IteratorResult.OK:break
                    factory=element.get_factory()
                    if factory is not None and factory.get_name()=='rtpjitterbuffer':
                        jitter=element;break
        from common.uplink_rtp import native_packet_counters
        result['stages'].update(native_packet_counters(self.pipeline))
        if jitter is not None:
            stats=jitter.get_property('stats')
            result['sim_rtp']={key:int(stats.get_value(key)) for key in
                ('num-pushed','num-lost','num-late','num-duplicates','avg-jitter') if stats.has_field(key)}
        queue=self.pipeline.get_by_name('sim_queue')
        if queue is not None:
            result['sim_decoded_queue_buffers']=(int(queue.get_property('current-level-buffers'))
                if queue.find_property('current-level-buffers') is not None else 0)
        result['decoded_handoffs']={}
        for name in ('camera_queue','sim_queue','latest_infer','latest_tracker','control_owner','roi_owner','return_raw'):
            element=self.pipeline.get_by_name(name)
            if element is not None:
                queued=element.find_property('current-level-buffers') is not None
                result['decoded_handoffs'][name]=dict(queued=queued,
                    buffers=int(element.get_property('current-level-buffers')) if queued else 0,
                    time_ns=int(element.get_property('current-level-time')) if queued else 0,
                    max_buffers=int(element.get_property('max-size-buffers')) if queued else 0,
                    leaky=int(element.get_property('leaky')) if queued else None)
        result['packet_handoffs']={}
        for name in ('rtp_receive','rtp_packets'):
            element=self.pipeline.get_by_name(name)
            if element is not None and element.find_property('current-level-buffers') is not None:
                result['packet_handoffs'][name]=dict(buffers=int(element.get_property('current-level-buffers')),
                    time_ns=int(element.get_property('current-level-time')),leaky=int(element.get_property('leaky')))
        result['encoded_handoffs']={}
        for name in ('rtp_packets','return_wire'):
            element=self.pipeline.get_by_name(name)
            if element is not None and hasattr(element,'mailbox'):
                with element.mailbox.condition:
                    box=element.mailbox
                    result['encoded_handoffs'][name]=dict(box.counts,
                        waiting_for_idr=box.waiting,pending_aus=int(box.pending is not None),
                        partial_packets=len(box.partial),max_age_ns=75_000_000)
        return result

    def gpu_input_current(self,buffer):
        """Fence queued old batches on the GPU elements' existing sink probes.

        A latest-frame hand-off after mux can outlive a source/reset barrier.
        Source PTS in NvDsFrameMeta remains the exact original join key. Never
        let that queued batch seed a tracker after its source was retired.
        """
        try:
            batch=self.pyds.gst_buffer_get_nvds_batch_meta(hash(buffer))
            head=batch.frame_meta_list
            if head is None or head.next is not None:raise ValueError('resident batch must contain one frame')
            frame=self.pyds.NvDsFrameMeta.cast(head.data)
            source_pts=int(frame.buf_pts)
        except Exception as exc:
            with self.lock:self.fault='GPU entry identity: '+str(exc)
            return False
        with self.lock:
            if self.switching:return False
            stamp=self.pending.get(source_pts)
            if self.current is None:return source_pts not in self.pending
            return (stamp is not None and self.current==(stamp.source,stamp.token)
                    and stamp.source not in self.input_faults)

    def observe_gpu_entry(self,pad):
        """A raw queue drop/switch cannot let retired work seed native history."""
        def guard(_pad,info):
            buffer=info.get_buffer()
            if buffer is not None and not self.gpu_input_current(buffer):
                with self.lock:self.epoch_rejected+=1
                return self.gst.PadProbeReturn.DROP
            return self.gst.PadProbeReturn.OK
        self.probes.append((pad,pad.add_probe(self.gst.PadProbeType.BUFFER,guard)))

    def observe_input_stage(self,name,pad):
        """Read-only cold-start counters, independent of selected-source admission."""
        if name not in ('sim_parsed','sim_decoded') or pad is None:
            raise ValueError('known native input stage and pad required')
        with self.lock:
            if name in self.input_stages:raise ValueError('input stage already observed')
            self.input_stages[name]=dict(buffers=0,first_ns=None,last_ns=None,
                first_pts_ns=None,last_pts_ns=None,first_nondelta_ns=None,last_size=None,caps=None)
        def observe(_pad,info):
            buffer=info.get_buffer()
            if buffer is not None:
                now=self.clock();pts=int(buffer.pts)
                delta=buffer.has_flags(self.gst.BufferFlags.DELTA_UNIT)
                with self.lock:
                    value=self.input_stages[name]
                    if value['first_ns'] is None:
                        caps=pad.get_current_caps()
                        value.update(first_ns=now,first_pts_ns=pts,
                            caps=None if caps is None else caps.to_string())
                    value.update(buffers=value['buffers']+1,last_ns=now,last_pts_ns=pts,
                        last_size=buffer.get_size())
                    if not delta and value['first_nondelta_ns'] is None:value['first_nondelta_ns']=now
            return self.gst.PadProbeReturn.OK
        self.probes.append((pad,pad.add_probe(self.gst.PadProbeType.BUFFER,observe)))

    def input_failed(self,source,reason):
        if source not in self.pads:raise ValueError('unknown failed input')
        with self.lock:
            self.input_faults[source]=str(reason)
            self.seen.pop(source,None)
            self.pending=OrderedDict((key,value) for key,value in self.pending.items()
                if value is not None and value.source!=source)

    def _upstream(self,pad,info,source):
        event=info.get_event()
        # input-selector sends RECONFIGURE to both old and new inputs during
        # active-pad changes. Once a fixed Argus capture is producing frames,
        # that renegotiation can recreate its CaptureSession while buffers are
        # still live. Initial negotiation and all other events remain intact.
        if event is not None and event.type==self.gst.EventType.RECONFIGURE:
            with self.lock:
                if source in self.seen:
                    self.reconfigure_blocked[source]+=1
                    return self.gst.PadProbeReturn.DROP
        return self.gst.PadProbeReturn.OK

    def _admit(self,pad,info):
        buffer=info.get_buffer()
        if buffer is not None:
            with self.lock:
                current=self.current
                if current is not None and current[0] in self.input_faults:
                    return self.gst.PadProbeReturn.DROP
            header=None
            if current is not None and current[0]=='sim' and self.header_source is not None:
                try:header=self.header_source(decoded_pts_ns=int(buffer.pts))
                except Exception as exc:
                    with self.lock:self.fault='resident input header: '+str(exc)
                    return self.gst.PadProbeReturn.DROP
                # A malformed header counts as a rejected epoch, not a probe fault.
                if (header is None or getattr(header,'runtime_token',None)!=current[1]
                        or getattr(header,'source_clock_domain',None)!='pc_monotonic'):
                    with self.lock:self.epoch_rejected+=1
                    return self.gst.PadProbeReturn.DROP
            with self.lock:
                if self.switching:
                    # The switch fence. An IDLE probe holds the stream only
                    # while its callback runs (GStreamer 1.24-1.28), so
                    # buffers keep arriving during a switch; none may enter
                    # the tracker around its reset under either token.
                    self.switch_dropped+=1
                    return self.gst.PadProbeReturn.DROP
                if current!=self.current or (current is not None and current[0] in self.input_faults):
                    self.epoch_rejected+=1
                    return self.gst.PadProbeReturn.DROP
                if self.track_ingress or self.drain_required:
                    if int(buffer.pts) in self.inflight:self.fault='duplicate admitted GPU-buffer PTS'
                    self.inflight.add(int(buffer.pts))
                    if len(self.inflight)>256:self.fault='encoded completion ledger overflow'
                if self.current is not None:
                    source,token=self.current
                    stamp=NativeFrameStamp(source,token,int(buffer.pts),self.clock(),header)
                    # A reused PTS is ambiguous, never overwritten as verified.
                    self.pending[stamp.pts_ns]=None if stamp.pts_ns in self.pending else stamp
                    self.admitted+=1
                    while len(self.pending)>256:self.pending.popitem(last=False)
        return self.gst.PadProbeReturn.OK

    def _encoded(self,pad,info):
        buffer=info.get_buffer()
        if buffer is not None:
            with self.drained:
                self.encoded+=1
                self.last_encoded_pts=int(buffer.pts)
                ledger=self.encoding if self.batch_rekey else self.inflight
                if int(buffer.pts) not in ledger:
                    self.unmatched_completion+=1
                    self.fault='encoded output has no exact outstanding buffer PTS'
                ledger.discard(int(buffer.pts))
                if len(self.encoded_keys)<12:self.encoded_keys.append(int(buffer.pts))
                self.drained.notify_all()
        return self.gst.PadProbeReturn.OK

    def _batch(self,pad,info):
        buffer=info.get_buffer()
        if buffer is not None:
            try:
                batch=self.pyds.gst_buffer_get_nvds_batch_meta(hash(buffer))
                head=batch.frame_meta_list
                if head is None:raise ValueError('empty mux batch')
                frame=self.pyds.NvDsFrameMeta.cast(head.data)
                if head.next is not None:raise ValueError('resident mux must have batch size one')
                source_pts,batch_pts=int(frame.buf_pts),int(buffer.pts)
                with self.drained:
                    if source_pts not in self.inflight:self.fault='mux frame has no exact admitted source PTS'
                    self.inflight.discard(source_pts)
                    if self.drain_required:
                        if batch_pts in self.encoding:self.fault='duplicate outstanding mux-buffer PTS'
                        self.encoding.add(batch_pts)
                    if len(self.batch_keys)<12:self.batch_keys.append((source_pts,batch_pts))
                    self.drained.notify_all()
            except Exception as exc:
                with self.drained:self.fault='mux ledger: '+str(exc)
        return self.gst.PadProbeReturn.OK

    def ready(self,source,*,max_age_ns=250_000_000):
        with self.lock:
            seen=self.seen.get(source)
            return source not in self.input_faults and seen is not None and 0<=self.clock()-seen<=max_age_ns

    def prime_unbound(self,source):
        """Cold-start an input before any logical source has been committed.

        An unselected NV decoder may need downstream allocation/negotiation to
        produce its first frame. With a missing default camera, waiting for
        that frame before selecting its pad is a bootstrap cycle. No token is
        assigned here; publication remains unbound/inhibited until switch().
        Never use this shortcut to hand over an already-committed source.
        """
        if source not in self.pads:raise ValueError('unknown input')
        with self.lock:
            if self.current is not None or self.switching:return False
            if source in self.input_faults:raise ValueError('input quarantined')
            self.switching=True
        try:
            self.selector.set_property('active-pad',self.pads[source])
            return True
        finally:
            with self.lock:self.switching=False

    def switch(self,source,token,*,on_reset=lambda token:None,timeout_s=.25,reset_tracker=True):
        if source not in self.pads or not self.ready(source):raise ValueError('incoming source not progressing')
        with self.lock:
            if self.switching:raise RuntimeError('source switch already pending')
            self.switching=True
        blocked=threading.Event()
        steps=[('start',time.monotonic_ns())]
        def idle(pad,info):
            # No push is in progress here, so no buffer is half way through
            # _admit; from now on the switching flag drops every buffer.
            blocked.set()
            return self.gst.PadProbeReturn.OK
        probe=None
        try:
            probe=self.output.add_probe(self.gst.PadProbeType.IDLE,idle)
            if not blocked.wait(timeout_s):raise TimeoutError('selected input did not reach idle barrier')
            steps.append(('idle',time.monotonic_ns()))
            if not self.ready(source):raise ValueError('incoming source went stale at barrier')
            with self.drained:
                if self.fault:raise RuntimeError(self.fault)
                # All admitted source buffers must reach the mux before its
                # serialized tracker reset. NvDCF can retain a final async
                # output until reset/new input, so an empty encoder queue is
                # not a valid prerequisite. Reset waits for the native removal
                # request; old downstream buffers keep their Gst refs and old
                # admission tokens, and their completion cannot be relabelled.
                if not self.drained.wait_for(lambda:not self.inflight,timeout_s):
                    raise TimeoutError('outgoing source images did not reach the mux: '
                        +str(sorted(self.inflight)[:8])+'; mux keys='+str(self.batch_keys))
                if self.fault:raise RuntimeError(self.fault)
            steps.append(('drained',time.monotonic_ns()))
            # Official native reset event, dispatched by the injected sender.
            # NativeResetSender releases the GIL without wrapping a C pointer
            # as a fabricated GI event. The reset serializes source-0 removal.
            if reset_tracker and not self.reset_sender(hash(self.tracker),0):
                raise RuntimeError('NvDCF did not accept stream-reset event')
            steps.append(('tracker_reset' if reset_tracker else 'no_tracker_reset',time.monotonic_ns()))
            on_reset(token)
            steps.append(('on_reset',time.monotonic_ns()))
            self.selector.set_property('active-pad',self.pads[source])
            steps.append(('active_pad',time.monotonic_ns()))
            with self.lock:
                self.current=(source,token)
                self.reset_count+=int(reset_tracker)
                # Read-only step timing of recent switches (diagnostics only).
                self.switch_timings.append(dict(source=source,
                    steps={name:round((t-steps[0][1])/1e6,3) for name,t in steps[1:]}))
                del self.switch_timings[:-16]
        finally:
            if probe is not None:self.output.remove_probe(probe)
            with self.lock:self.switching=False

    def enter_standby(self):
        """Keep passive video flowing without assigning a source/runtime token.

        The renderer stops SIM on departure. A warm graph must therefore
        select its camera again, including after failed unbound SIM priming.
        Old buffers retain their old admission stamps and cannot be published
        under the Standby token. The next operational switch still performs
        its normal barrier/drain/reset. No camera state/session is changed.
        """
        if 'idle' in self.pads:
            return self.enter_idle()
        with self.lock:
            if self.switching:raise RuntimeError('source switch already pending')
            self.current=None
            self.switching=True
        try:
            if 'camera' not in self.pads or not self.ready('camera'):
                return False  # Unbound/inhibited; never invent a replacement.
            self.selector.set_property('active-pad',self.pads['camera'])
            return True
        finally:
            with self.lock:self.switching=False

    def enter_idle(self,*,timeout_s=.25):
        """Select the private camera-off Standby source without assigning it a token.

        The idle source exists only to keep native liveness and the H.264 return
        path progressing while no real source is selected.  It is deliberately
        absent from the resident owner's available sources, and `current` stays
        `None`, so frames cannot acquire source identity or be published.
        """
        if 'idle' not in self.pads:return False
        if not self.ready('idle'):raise RuntimeError('camera-off idle source is not progressing')
        with self.lock:
            if self.switching:raise RuntimeError('source switch already pending')
            self.switching=True
        blocked=threading.Event();probe=None
        try:
            probe=self.output.add_probe(
                self.gst.PadProbeType.IDLE,
                lambda _pad,_info:(blocked.set(),self.gst.PadProbeReturn.OK)[1],
            )
            if not blocked.wait(timeout_s):raise TimeoutError('idle source did not reach idle barrier')
            with self.drained:
                if self.fault:raise RuntimeError(self.fault)
                if not self.drained.wait_for(lambda:not self.inflight,timeout_s):
                    raise TimeoutError('outgoing source images did not reach the mux before Standby')
            if not self.reset_sender(hash(self.tracker),0):
                raise RuntimeError('NvDCF did not accept Standby stream-reset event')
            self.selector.set_property('active-pad',self.pads['idle'])
            with self.lock:
                self.current=None
                self.reset_count+=1
            return True
        finally:
            if probe is not None:self.output.remove_probe(probe)
            with self.lock:self.switching=False

    def consume(self,pts_ns):
        with self.lock:
            stamp=self.pending.pop(int(pts_ns),None)
            if stamp is None or self.current!=(stamp.source,stamp.token) or stamp.source in self.input_faults:
                self.rejected+=1
                return None
            return stamp

    def close(self):
        for pad,probe in self.probes:pad.remove_probe(probe)
        self.probes.clear()
