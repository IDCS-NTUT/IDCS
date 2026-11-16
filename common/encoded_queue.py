"""Bounded complete-AU mailbox and loss recovery for live H.264 transport.

No downstream call runs on the producer. RTP packets are assembled and validated
before admission; overflow retires whole AUs and fences deltas until SPS/PPS+IDR.
The 75ms bound is wall-clock residence, independent of PTS/clock mapping.
"""
from collections import Counter
from dataclasses import dataclass
import re
import struct
import threading
import time

MAX_AGE_NS = 75_000_000
MAX_AU_BYTES = 2 * 1024 * 1024
MAX_AU_PACKETS = 4096


@dataclass
class AccessUnit:
    buffers: list
    size: int
    started_ns: int
    keyframe: bool


class EncodedMailbox:
    """One pending AU, one bounded partial RTP AU, plus the consumer's AU.

    Callers serialize producer/admission and consumer/take with ``condition``.
    No method waits for a consumer. The keyframe-request thread is independent
    of a blocked downstream push. A missing/invalid AU always starts recovery.
    """
    def __init__(self, clock=time.monotonic_ns):
        self.clock = clock
        self.condition = threading.Condition()
        self.counts = Counter()
        self.reset()

    def reset(self):
        self.pending = None
        self.partial = []
        self.partial_key = None
        self.partial_size = 0
        self.partial_started = 0
        self.nals = set()
        self.fu = None
        self.sequence = None
        self.ssrc = None
        self.waiting = True
        self.request = False

    def loss(self, reason):
        self.counts[reason] += 1
        self.pending = None
        self.partial = []
        self.partial_key = None
        self.partial_size = 0
        self.nals = set()
        self.fu = None
        self.waiting = True
        self.request = True

    def admit(self, unit):
        now = self.clock()
        if unit.size > MAX_AU_BYTES or now-unit.started_ns > MAX_AGE_NS:
            self.loss('oversize_or_expired')
            return
        if self.pending is not None:
            self.loss('overruns')
        if self.waiting and not unit.keyframe:
            self.counts['delta_dropped'] += 1
            self.request = True
            return
        if unit.keyframe:
            self.waiting = False
            self.request = False
            self.counts['resyncs'] += 1
        self.pending = unit
        self.counts['admitted'] += 1

    def take(self):
        unit, self.pending = self.pending, None
        if unit is not None and self.clock()-unit.started_ns > MAX_AGE_NS:
            self.loss('expired_at_output')
            return None
        return unit

    def au(self, buffer, data):
        # Only parsed byte-stream/au caps are accepted by the Gst adapter.
        nals = [part[0] & 31 for part in re.split(b'\x00\x00(?:\x00)?\x01', data) if part]
        if not nals or nals[0] == 0:
            self.loss('malformed_au')
            return
        self.admit(AccessUnit([buffer], len(data), self.clock(), {5,7,8}.issubset(nals)))

    def rtp(self, buffer, data, discont=False):
        now = self.clock()
        try:
            if len(data)<13 or data[0]>>6 != 2:
                raise ValueError('header')
            offset = 12 + 4*(data[0]&15)
            if data[0]&16:
                if len(data)<offset+4:raise ValueError('extension')
                offset += 4+4*int.from_bytes(data[offset+2:offset+4], 'big')
            end = len(data)
            if data[0]&32:
                padding = data[-1]
                if not padding or padding>end-offset:raise ValueError('padding')
                end -= padding
            if offset>=end:raise ValueError('payload')
            seq, stamp, ssrc = struct.unpack_from('!HII', data, 2)
            key = (ssrc, stamp)
            gap = self.sequence is not None and seq != (self.sequence+1)&65535
            if discont or gap or (self.ssrc is not None and self.ssrc != ssrc):
                self.loss('packet_discontinuities')
            self.sequence = seq
            self.ssrc = ssrc
            if self.partial_key is not None and key != self.partial_key:
                self.loss('missing_marker')
            if not self.partial:
                self.partial_key, self.partial_started = key, now
            payload = data[offset:end]
            kind = payload[0]&31
            if 1<=kind<=23:
                if self.fu is not None:raise ValueError('unfinished FU')
                self.nals.add(kind)
            elif kind==24:  # STAP-A: every contained NAL must be complete.
                if self.fu is not None:raise ValueError('unfinished FU')
                if len(payload)<4:raise ValueError('empty STAP')
                i=1
                while i<len(payload):
                    if i+2>len(payload):raise ValueError('STAP size')
                    size=int.from_bytes(payload[i:i+2],'big');i+=2
                    if size<1 or i+size>len(payload):raise ValueError('STAP payload')
                    if not 1<=payload[i]&31<=23:raise ValueError('STAP NAL type')
                    self.nals.add(payload[i]&31);i+=size
            elif kind==28:  # FU-A: never admit a missing start/middle/end.
                if len(payload)<3:raise ValueError('FU payload')
                nal=payload[1]&31
                if not 1<=nal<=23 or payload[1]&32:raise ValueError('FU header')
                start=bool(payload[1]&128);finish=bool(payload[1]&64)
                if start:
                    if self.fu is not None or finish:raise ValueError('FU start')
                    self.fu=nal
                elif self.fu != nal:raise ValueError('FU continuation')
                if finish:self.nals.add(nal);self.fu=None
            else:
                raise ValueError('unsupported packetization')
            self.partial.append(buffer)
            self.partial_size += len(data)
            if (len(self.partial)>MAX_AU_PACKETS or self.partial_size>MAX_AU_BYTES
                    or now-self.partial_started>MAX_AGE_NS):
                self.loss('partial_bound')
                return
            if data[1]&128:
                if self.fu is not None:raise ValueError('marker before FU end')
                unit=AccessUnit(self.partial,self.partial_size,self.partial_started,
                                {5,7,8}.issubset(self.nals))
                self.partial=[];self.partial_key=None;self.partial_size=0;self.nals=set()
                self.admit(unit)
        except (ValueError, IndexError, struct.error):
            self.loss('malformed_packets')


_registered = False

def register():
    """Register explicitly in each process; no plugin search-path mutation."""
    global _registered
    if _registered:return
    import gi
    gi.require_version('Gst','1.0')
    from gi.repository import Gst, GObject
    Gst.init(None)

    class ResyncQueue(Gst.Bin):
        __gtype_name__ = 'IdcsEncodedResyncQueue'
        __gstmetadata__ = ('IDCS complete AU queue', 'Generic',
                           'Native bounded H264 queue with IDR recovery', 'IDCS')
        __gsttemplates__ = (
            Gst.PadTemplate.new('sink',Gst.PadDirection.SINK,Gst.PadPresence.ALWAYS,Gst.Caps.new_any()),
            Gst.PadTemplate.new('src',Gst.PadDirection.SRC,Gst.PadPresence.ALWAYS,Gst.Caps.new_any()))

        @GObject.Property(type=str,default='au')
        def mode(self):return self._mode

        @mode.setter
        def mode(self,value):
            if value not in ('au','rtp'):raise ValueError('queue mode must be au or rtp')
            if hasattr(self,'_native') and not self._lib.idcs_queue_set_mode(self._native,int(value=='rtp')):
                raise RuntimeError('cannot change an active encoded queue mode')
            self._mode=value

        def __init__(self):
            super().__init__()
            from common.encoded_queue_native import load,NativeMailbox
            self._mode='au';self._lib=load()
            self.sinkpad=Gst.Pad.new_from_template(self.__gsttemplates__[0],'sink')
            self.srcpad=Gst.Pad.new_from_template(self.__gsttemplates__[1],'src')
            fields={field.get_name():field for field in Gst.Event.__info__.get_fields()}
            offset=fields['type'].get_offset()
            if not 0<=offset<=256:raise RuntimeError('unsupported public GstEvent.type field offset')
            # Validate the public GI offset on this exact architecture/runtime.
            for event in (Gst.Event.new_eos(),Gst.Event.new_flush_start(),Gst.Event.new_flush_stop(False),
                          Gst.Event.new_caps(Gst.Caps.from_string('video/x-h264,stream-format=byte-stream,alignment=au'))):
                if self._lib.idcs_event_type(hash(event),offset)!=int(event.type):
                    raise RuntimeError('public GstEvent.type metadata does not match native ABI')
            self._native=self._lib.idcs_queue_attach(hash(self.sinkpad),hash(self.srcpad),0,
                int(Gst.BufferFlags.DISCONT),int(Gst.BufferFlags.CORRUPTED),int(Gst.EventType.CUSTOM_UPSTREAM),
                offset,int(Gst.EventType.FLUSH_START),int(Gst.EventType.FLUSH_STOP),
                int(Gst.EventType.EOS),int(Gst.EventType.CAPS))
            if not self._native:raise RuntimeError('native encoded queue allocation failed')
            self.mailbox=NativeMailbox(self._lib,self._native)
            lib,pointer=self._lib,self._native
            self.weak_ref(lambda:lib.idcs_queue_unref(pointer))
            # Streaming data, serialized loss/caps events and feedback are all
            # native. Python participates only in construction/state activation.
            self.srcpad.set_activatemode_function_full(self._activate)
            self.add_pad(self.sinkpad);self.add_pad(self.srcpad)

        def _activate(self,pad,parent,mode,active):
            if mode!=Gst.PadMode.PUSH:return False
            return bool(self._lib.idcs_queue_activate(self._native,int(active)))

    GObject.type_register(ResyncQueue)
    if not Gst.Element.register(None,'idcsresyncqueue',Gst.Rank.NONE,ResyncQueue):
        raise RuntimeError('complete-AU resync queue registration failed')
    _registered=True


def encoded_queue(name, *, rtp=False):
    # Description-only callers also run on hosts without GI. Every real Gst
    # owner has GI and registers before parse_launch; no data-path fallback.
    try:import gi
    except ModuleNotFoundError:pass
    else:register()
    if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*',name):raise ValueError('invalid queue name')
    return f'idcsresyncqueue name={name} mode={"rtp" if rtp else "au"} ! '
