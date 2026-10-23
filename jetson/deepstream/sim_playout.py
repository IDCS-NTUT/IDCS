"""Even playout of decoded SIM frames; timing only, no image/PTS/identity change.

The PC renders SIM frames on an even schedule, but they reach the Jetson in
bursts (encoder/network/jitterbuffer pass-through: rtpjitterbuffer forwards
in-order packets immediately). The resident muxer then stamps frames by
arrival, so the return-rate selector sees uneven media time and skips pairs:
2026-10-23 study14 (candidate29) had SIM decode PTS gaps <=50 ms but 17
encoded-return gaps >80 ms (max 118 ms). Replaying its receipts, releasing
each frame at its own PTS plus a self-calibrated base plus 30 ms brings the
worst encoded gap to 52-66 ms at 29.9-30.2 fps.

The base is the minimum recent (arrival - PTS), so the hold is relative to the
earliest-arriving frames and adapts to clock offset/drift. A frame that arrives
later than base+delay passes at once (never reordered, never dropped). Camera
input does not pass through this branch.
"""
from collections import deque
import threading
import time

SIM_PLAYOUT_DELAY_NS = 30_000_000
_WINDOW = 120            # ~2 s at the SIM render rate
_DISCONTINUITY_NS = 1_000_000_000
# A source switch restarts the SIM stream: frames resume after a pause and
# arrive in a start-up burst. Recalibrate then, and hold nothing until the
# base has seen a few frames (holding during the burst made the small leaky
# sim_queue drop frames: study15 SIM-switch gaps grew from <80 to 104-115 ms).
_RESTART_GAP_NS = 150_000_000
_WARMUP_FRAMES = 12


class SimPlayoutPacer:
    def __init__(self, delay_ns=SIM_PLAYOUT_DELAY_NS, *, clock=time.monotonic_ns, sleep=time.sleep):
        if not 0 <= delay_ns <= 100_000_000:
            raise ValueError('SIM playout delay must be 0..100 ms')
        self.delay_ns, self.clock, self.sleep = int(delay_ns), clock, sleep
        self._offsets = deque(maxlen=_WINDOW)
        self._last_pts = None
        self._last_arrival = None
        self._warmup = _WARMUP_FRAMES
        self.lock = threading.Lock()
        self.frames = self.held = self.resets = 0
        self.held_ns = self.max_hold_ns = 0

    def wait_ns(self, pts_ns, now_ns):
        """Hold time for a frame with ``pts_ns`` arriving at ``now_ns``."""
        with self.lock:
            self.frames += 1
            if (self._last_pts is not None and (pts_ns <= self._last_pts
                    or pts_ns - self._last_pts > _DISCONTINUITY_NS
                    or now_ns - self._last_arrival > _RESTART_GAP_NS)):
                self._offsets.clear(); self.resets += 1; self._warmup = _WARMUP_FRAMES
            self._last_pts, self._last_arrival = pts_ns, now_ns
            self._offsets.append(now_ns - pts_ns)
            if self._warmup:
                self._warmup -= 1
                return 0
            hold = pts_ns + min(self._offsets) + self.delay_ns - now_ns
            hold = max(0, min(hold, self.delay_ns))
            if hold:
                self.held += 1; self.held_ns += hold
                self.max_hold_ns = max(self.max_hold_ns, hold)
            return hold

    def restart(self):
        """A source/processing switch is draining in-flight frames: stop holding
        now (a held frame lengthens the drain) and recalibrate afterwards."""
        with self.lock:
            self._offsets.clear(); self._warmup = _WARMUP_FRAMES; self.resets += 1

    def probe(self, gst):
        def pace(_pad, info):
            buffer = info.get_buffer()
            if buffer is not None and buffer.pts != gst.CLOCK_TIME_NONE:
                hold = self.wait_ns(int(buffer.pts), self.clock())
                if hold:
                    self.sleep(hold / 1e9)
            return gst.PadProbeReturn.OK
        return pace

    def diagnostics(self):
        with self.lock:
            return dict(delay_ms=self.delay_ns / 1e6, frames=self.frames, held=self.held,
                        resets=self.resets, held_ms_total=self.held_ns / 1e6,
                        max_hold_ms=self.max_hold_ns / 1e6)
