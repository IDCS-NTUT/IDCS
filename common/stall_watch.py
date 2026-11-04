"""Stack dumps when a service loop stops turning: diagnostics only.

The coordinator requires every owner's status reply within 0.5 s, and a SIM
motion permit lasts 0.3 s; a loop that stalls longer than that stops tracking
(2026-11-04: four perception status deadlines and three lapsed bridge permits
since 11-01, cause unknown). ``StallWatch`` arms ``faulthandler``'s watchdog
on every loop turn. If the loop does not come round again within
``threshold_s``, the watchdog writes every thread's Python stack to stderr
(the journal). It runs on its own C thread and needs no GIL, so it reports
even when another thread holds Python. The next turn logs how long the stall
was and what the loop was doing.

``faulthandler``'s timer is per process: one watch per process.
"""
from __future__ import annotations

import faulthandler
import sys
import time
from typing import Callable


class StallWatch:
    def __init__(self, label: str, *, threshold_s: float = .25, rearm_s: float = .05, max_dumps: int = 20,
                 clock: Callable[[], float] = time.monotonic, log: Callable[[str], None] | None = None,
                 dump_later=faulthandler.dump_traceback_later,
                 cancel=faulthandler.cancel_dump_traceback_later) -> None:
        if not 0 < rearm_s < threshold_s:
            raise ValueError("rearm period must be shorter than the stall threshold")
        self.label, self.threshold_s, self.rearm_s, self.max_dumps = label, threshold_s, rearm_s, max_dumps
        self.clock, self._dump_later, self._cancel = clock, dump_later, cancel
        self.log = log or (lambda text: print(text, file=sys.stderr, flush=True))
        self.phase = "start"  # what the loop is doing; set freely between ticks
        self.stalls = 0
        self._last: float | None = None
        self._armed: float | None = None

    def tick(self, phase: str = "idle") -> float | None:
        """Call once per loop turn; returns the stall (s) just ended, if any."""
        now = self.clock()
        stall = None
        if self._last is not None and now - self._last >= self.threshold_s - self.rearm_s:
            stall = now - self._last
            self.stalls += 1
            dumped = self._armed is not None and now - self._armed >= self.threshold_s
            self.log(f"[{self.label}] loop stalled {stall * 1000:.0f} ms during {self.phase}"
                     + ("; thread stacks above" if dumped else ""))
        self._last, self.phase = now, phase
        if self.stalls >= self.max_dumps:
            if self._armed is not None:
                self._cancel()
                self._armed = None
                self.log(f"[{self.label}] {self.stalls} stalls: no more stack dumps")
            return stall
        if self._armed is None or now - self._armed >= self.rearm_s:
            self._dump_later(self.threshold_s, repeat=False, file=sys.stderr)
            self._armed = now
        return stall

    def suspend(self) -> None:
        """Before work that may rightly take long (a mode transition): no dump, no stall."""
        self.close()
        self._last = None

    def close(self) -> None:
        if self._armed is not None:
            self._cancel()
            self._armed = None
