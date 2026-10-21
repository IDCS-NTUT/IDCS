"""Native input-selector handover with an admission-time epoch fence.

Gst/pyds are injected; importing this module opens no device. Call switch from
the owner-control thread, never from a streaming callback. The caller must
quiesce motion and retire source-scoped ROI/selector state before activation.

EXPERIMENTAL / NOT QUALIFIED: native canaries reproduced an Argus/GPU fault.
Do not connect this helper to operational mode switching; see
docs/resident_runtime_implementation.md and retained native trial evidence.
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
                 reset_sender=None,completion_pad=None,batch_pad=None):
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
        self.current=None
        self.pending=OrderedDict()
        self.lock=threading.Lock()
        self.drained=threading.Condition(self.lock)
        self.inflight=set()
        self.encoding=set()
        self.batch_rekey=batch_pad is not None
        self.batch_keys=[]
        self.encoded_keys=[]
        self.drain_required=completion_pad is not None
        self.fault=None
        self.encoded=0
        self.unmatched_completion=0
        self.last_encoded_pts=None
        self.switching=False
        self.reset_count=self.rejected=self.admitted=0
        self.probes=[]
        for source,pad in self.pads.items():
            probe=pad.add_probe(Gst.PadProbeType.BUFFER,self._seen,source)
            self.probes.append((pad,probe))
        self.probes.append((self.output,self.output.add_probe(Gst.PadProbeType.BUFFER,self._admit)))
        if completion_pad is not None:
            self.probes.append((completion_pad,completion_pad.add_probe(Gst.PadProbeType.BUFFER,self._encoded)))
        if batch_pad is not None:
            self.probes.append((batch_pad,batch_pad.add_probe(Gst.PadProbeType.BUFFER,self._batch)))

    def _seen(self,pad,info,source):
        with self.lock:self.seen[source]=self.clock()
        return self.gst.PadProbeReturn.OK

    def _admit(self,pad,info):
        buffer=info.get_buffer()
        if buffer is not None:
            with self.lock:
                if self.drain_required:
                    if int(buffer.pts) in self.inflight:self.fault='duplicate admitted GPU-buffer PTS'
                    self.inflight.add(int(buffer.pts))
                    if len(self.inflight)>256:self.fault='encoded completion ledger overflow'
                if self.current is not None:
                    source,token=self.current
                    stamp=NativeFrameStamp(source,token,int(buffer.pts),self.clock())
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
            return seen is not None and 0<=self.clock()-seen<=max_age_ns

    def switch(self,source,token,*,on_reset=lambda token:None,timeout_s=.25):
        if source not in self.pads or not self.ready(source):raise ValueError('incoming source not progressing')
        with self.lock:
            if self.switching:raise RuntimeError('source switch already pending')
            self.switching=True
        blocked=threading.Event()
        def idle(pad,info):
            blocked.set()
            return self.gst.PadProbeReturn.OK
        probe=None
        try:
            probe=self.output.add_probe(self.gst.PadProbeType.IDLE,idle)
            if not blocked.wait(timeout_s):raise TimeoutError('selected input did not reach idle barrier')
            if not self.ready(source):raise ValueError('incoming source went stale at barrier')
            with self.drained:
                if self.fault:raise RuntimeError(self.fault)
                if not self.drained.wait_for(lambda:not self.inflight and not self.encoding,timeout_s):
                    raise TimeoutError('outgoing GPU images did not finish encoding')
                if self.fault:raise RuntimeError(self.fault)
            # Official installed pyds binding, not a guessed custom event or
            # ctypes/GI ownership conversion. It serializes a source-0 reset.
            if not self.reset_sender(hash(self.tracker),0):
                raise RuntimeError('NvDCF did not accept stream-reset event')
            on_reset(token)
            self.selector.set_property('active-pad',self.pads[source])
            with self.lock:
                self.current=(source,token)
                self.reset_count+=1
        finally:
            if probe is not None:self.output.remove_probe(probe)
            with self.lock:self.switching=False

    def consume(self,pts_ns):
        with self.lock:
            stamp=self.pending.pop(int(pts_ns),None)
            if stamp is None or self.current!=(stamp.source,stamp.token):
                self.rejected+=1
                return None
            return stamp

    def close(self):
        for pad,probe in self.probes:pad.remove_probe(probe)
        self.probes.clear()
