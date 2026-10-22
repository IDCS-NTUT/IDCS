"""Display-only decoded-return cadence watchdog; never grants control authority."""
from collections import deque
from dataclasses import dataclass, field
from threading import Lock
import time


class DecodedCadence:
    """Bounded raw LOCAL Gst-buffer receipts, never a source/display-time claim."""
    def __init__(self,capacity=512):
        if type(capacity) is not int or capacity<2:raise ValueError('bounded sample capacity required')
        self.samples=deque(maxlen=capacity);self.lock=Lock();self.count=0
        self.invalid_pts=self.nonmonotonic_pts=self.clock_regressions=self.generation_changes=0

    def mark(self,received_ns,pts_ns,generation=0):
        with self.lock:
            self.count+=1
            if type(pts_ns) is not int or not 0<=pts_ns<(1<<63)-1:self.invalid_pts+=1;return
            if self.samples:
                previous=self.samples[-1]
                if received_ns<=previous[0]:self.clock_regressions+=1;return
                if generation!=previous[2]:self.generation_changes+=1
                elif pts_ns<=previous[1]:self.nonmonotonic_pts+=1
            self.samples.append((received_ns,pts_ns,generation))

    def snapshot(self):
        with self.lock:
            return dict(scope='decoded Gst buffer receipts; not optical/display latency or exact source join',
                clock='local monotonic_ns',count=self.count,invalid_pts=self.invalid_pts,
                nonmonotonic_pts=self.nonmonotonic_pts,clock_regressions=self.clock_regressions,
                generation_changes=self.generation_changes,
                samples=[dict(received_ns=t,pts_ns=p,generation=g) for t,p,g in self.samples])


class VideoBufferTrace:
    """Bounded local pad receipts; not frame identity or atomic pipeline state."""
    STAGES=('decode','infer_input','return_input','return_output','encoded_output')

    def __init__(self,capacity=256):
        if type(capacity) is not int or not 2<=capacity<=512:
            raise ValueError('video trace capacity must be in 2..512')
        self.stages={name:DecodedCadence(capacity) for name in self.STAGES}

    def mark(self,stage,received_ns,pts_ns):
        self.stages[stage].mark(received_ns,pts_ns)

    def snapshot(self):
        result={}
        for name,cadence in self.stages.items():
            value=cadence.snapshot()
            value['scope']='local Gst pad receipts; not source identity, display time or atomic cross-stage state'
            result[name]=value
        return result


class ReceiverBufferTrace(VideoBufferTrace):
    """Separate complete H264 input and raw decoder output from UI delivery.

    Diagnostic only: the historical delivery probe remains the acceptance
    boundary. These callbacks do not change packets, timestamps or admission.
    """
    STAGES=('access_unit','decoder_output')

    def attach(self,gst,element,stage,*,generation=0,current=lambda:True):
        cadence=self.stages[stage]
        pad=None if element is None else element.get_static_pad('src')
        if pad is None:raise ValueError('receiver trace pad missing: '+stage)
        def observe(_pad,info):
            buffer=info.get_buffer()
            if buffer is not None and current():
                cadence.mark(time.monotonic_ns(),int(buffer.pts),generation)
            return gst.PadProbeReturn.OK
        return pad.add_probe(gst.PadProbeType.BUFFER,observe)


@dataclass
class ReturnVideoHealth:
    threshold_fps: float = 20.0
    hold_s: float = 1.0
    window_s: float = 1.0
    stale_s: float = 1.0
    _frames: deque = field(default_factory=lambda: deque(maxlen=240))
    _started: float | None = None
    _low_since: float | None = None
    _lock: object = field(default_factory=Lock,init=False,repr=False,compare=False)

    def mark(self, now_s: float) -> None:
        # Pi invokes this on the GStreamer callback thread; warning/fps are UI
        # thread reads. Keep reconnect reset and timestamps one coherent sample.
        with self._lock:
            if self._frames and now_s <= self._frames[-1]:
                return  # Duplicate/out-of-order callbacks cannot improve cadence.
            if self._frames and now_s-self._frames[-1] > self.stale_s:
                self._frames.clear()
                self._started = None
                self._low_since = None
            if self._started is None:
                self._started = now_s
            self._frames.append(now_s)

    def fps(self, now_s: float) -> float:
        # Fixed elapsed window includes gaps; inter-frame-only rates hide stalls.
        with self._lock:
            return self._fps(now_s)

    def _fps(self, now_s: float) -> float:
        return sum(now_s-self.window_s < t <= now_s for t in self._frames) / self.window_s

    def warning(self, now_s: float) -> str | None:
        with self._lock:
            if not self._frames:
                self._low_since = None
                return 'NO VIDEO'
            if now_s-self._frames[-1] > self.stale_s:
                self._low_since = None
                return 'VIDEO LOST'
            if now_s-self._started < self.window_s or self._fps(now_s) >= self.threshold_fps:
                self._low_since = None
                return None
            if self._low_since is None:
                self._low_since = now_s
            return 'LOW VIDEO FPS' if now_s-self._low_since > self.hold_s else None
