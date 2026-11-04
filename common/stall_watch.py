"""Stack dumps when a service loop stops turning: diagnostics only.

The coordinator requires every owner's status reply within 0.5 s, and a SIM
motion permit lasts 0.3 s; a loop that stalls longer than that stops tracking
(2026-11-04: four perception status deadlines and three lapsed bridge permits
since 11-01, cause unknown). ``StallWatch`` arms ``faulthandler``'s watchdog
on every loop turn. If the loop does not come round again within
``threshold_s``, the watchdog writes every thread's Python stack to stderr
(the journal). It runs on its own C thread and needs no GIL, so it reports
even when another thread holds Python. The next turn logs how long the stall
was and what the loop was doing, and which threads used CPU during it
(``/proc/self/task``): a stack dump with every Python thread idle (2026-11-04
14:08, 1.25 s) leaves two causes, a native thread holding Python or the whole
process held up in the kernel or a driver. A busy holder burns CPU; a stuck
process does not.

``faulthandler``'s timer is per process: one watch per process.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import threading
import time
from typing import Callable

TICKS_PER_S = os.sysconf("SC_CLK_TCK")


def thread_cpu(task_dir: str = "/proc/self/task") -> dict[int, tuple[str, str, int]]:
    """{thread id: (name, state, CPU clock ticks)} for this process's threads."""
    threads = {}
    try:
        entries = list(os.scandir(task_dir))
    except OSError:
        return threads
    for entry in entries:
        try:
            with open(entry.path + "/stat") as handle:
                text = handle.read()
        except OSError:
            continue  # the thread ended
        name = text[text.index("(") + 1:text.rindex(")")]
        fields = text[text.rindex(")") + 2:].split()
        threads[int(entry.name)] = (name, fields[0], int(fields[11]) + int(fields[12]))
    return threads


def cpu_report(before, after, wall_s: float, top: int = 4) -> str:
    """Which threads ran during ``wall_s``: 'cpu 1240 ms of 1254: name[tid] 1200 ms R, ...'."""
    python = {thread.native_id: thread.name for thread in threading.enumerate()}
    used = []
    for tid, (name, state, ticks) in after.items():
        delta = ticks - (before[tid][2] if tid in before else 0)  # a new thread: all its time
        if delta > 0:
            used.append((delta, tid, python.get(tid, name), state))
    used.sort(reverse=True)
    total = sum(delta for delta, *_ in used) * 1000 / TICKS_PER_S
    busiest = ", ".join(f"{name}[{tid}] {delta * 1000 / TICKS_PER_S:.0f} ms {state}"
                        for delta, tid, name, state in used[:top])
    return f"cpu {total:.0f} ms over {wall_s * 1000:.0f} ms" + (f": {busiest}" if busiest else ": none")


class StallWatch:
    def __init__(self, label: str, *, threshold_s: float = .25, rearm_s: float = .05, max_dumps: int = 20,
                 clock: Callable[[], float] = time.monotonic, log: Callable[[str], None] | None = None,
                 dump_later=faulthandler.dump_traceback_later,
                 cancel=faulthandler.cancel_dump_traceback_later,
                 cpu: Callable[[], dict] | None = thread_cpu, cpu_every_s: float = .2) -> None:
        if not 0 < rearm_s < threshold_s:
            raise ValueError("rearm period must be shorter than the stall threshold")
        self.label, self.threshold_s, self.rearm_s, self.max_dumps = label, threshold_s, rearm_s, max_dumps
        self.clock, self._dump_later, self._cancel = clock, dump_later, cancel
        self.log = log or (lambda text: print(text, file=sys.stderr, flush=True))
        self.cpu, self.cpu_every_s = cpu, cpu_every_s
        self._cpu: tuple[float, dict] | None = None  # (when, sample) taken while the loop turns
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
            cpu = ""
            if self.cpu is not None and self._cpu is not None:
                cpu = "; " + cpu_report(self._cpu[1], self.cpu(), now - self._cpu[0])
            self.log(f"[{self.label}] loop stalled {stall * 1000:.0f} ms during {self.phase}"
                     + ("; thread stacks above" if dumped else "") + cpu)
            self._cpu = None
        self._last, self.phase = now, phase
        if self.cpu is not None and (self._cpu is None or now - self._cpu[0] >= self.cpu_every_s):
            self._cpu = (now, self.cpu())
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
