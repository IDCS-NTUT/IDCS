"""GIL-safe Python stack diagnostics for stalled service loops.

A Python watchdog snapshots frames and formats them through normal interpreter
APIs. It cannot run while native code holds the GIL; diagnostics then arrive
late. Never use faulthandler's GIL-less all-thread timer here: it crashed the
perception process while traversing another thread's interpreter frames.
Per-thread /proc CPU deltas still distinguish busy from sleeping stalls.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import traceback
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


def python_stacks() -> str:
    """Read/format referenced frames only from a normal Python thread with GIL."""
    names = {thread.ident: thread.name for thread in threading.enumerate()}
    frames = sys._current_frames()
    try:
        lines = []
        for ident, frame in frames.items():
            lines.append(f"Thread 0x{ident:x} ({names.get(ident, 'native/Python')}):\n")
            lines.extend(traceback.format_stack(frame))
        return "".join(lines)
    finally:
        frames.clear()  # do not retain application frames/locals between dumps


class StallWatch:
    def __init__(self, label: str, *, threshold_s: float = .25, rearm_s: float = .05, max_dumps: int = 20,
                 clock: Callable[[], float] = time.monotonic, log: Callable[[str], None] | None = None,
                 dump: Callable[[], str] = python_stacks, start_thread: bool = True,
                 cpu: Callable[[], dict] | None = thread_cpu, cpu_every_s: float = .2) -> None:
        if not 0 < rearm_s < threshold_s:
            raise ValueError("rearm period must be shorter than the stall threshold")
        self.label, self.threshold_s, self.rearm_s, self.max_dumps = label, threshold_s, rearm_s, max_dumps
        self.clock, self._dump = clock, dump
        self.log = log or (lambda text: print(text, file=sys.stderr, flush=True))
        self.cpu, self.cpu_every_s = cpu, cpu_every_s
        self._cpu = None
        self._cpu_latest = None
        self._cpu_epoch = 0
        self.phase = "start"
        self.stalls = 0
        self._last = self._armed = None
        self._dumped = False
        self._dumps = 0
        self._closed = False
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._thread = None
        if start_thread:
            self._thread = threading.Thread(target=self._run, name=label + "-stall-watch", daemon=True)
            self._thread.start()

    def _run(self):
        while not self._wake.wait(self.rearm_s):
            self._sample_cpu()
            self._check()

    def _sample_cpu(self):
        """Potentially slow /proc I/O belongs to the diagnostic worker only.

        Opening many per-thread files repeatedly releases/reacquires the GIL.
        Under live metadata work that scan took hundreds of milliseconds on
        the perception RPC owner, delaying status and expiring SIM permits.
        Publish immutable samples; tick() only consumes cached references.
        """
        if self.cpu is None:
            return
        with self._lock:
            now = self.clock()
            if (self._closed or (self._cpu_latest is not None
                    and now - self._cpu_latest[0] < self.cpu_every_s)):
                return
            epoch = self._cpu_epoch
        try:
            sample = self.cpu()
        except Exception as exc:
            self.log(f"[{self.label}] CPU diagnostic unavailable: {exc}")
            return
        with self._lock:
            if self._closed or epoch != self._cpu_epoch:
                return
            self._cpu_latest = (self.clock(), sample)
            if self._cpu is None:
                self._cpu = self._cpu_latest

    def _check(self):
        with self._lock:
            if (self._closed or self._armed is None or self._dumped or self._dumps >= self.max_dumps
                    or self.clock() - self._armed < self.threshold_s):
                return
            self._dumped = True
            self._dumps += 1
            phase = self.phase
        # No application lock is held while walking stacks, formatting or logging.
        try:
            self.log(f"[{self.label}] loop stall stacks during {phase} (GIL-safe Python watchdog):\n" + self._dump())
        except Exception as exc:
            self.log(f"[{self.label}] stack diagnostic unavailable: {exc}")

    def tick(self, phase: str = "idle") -> float | None:
        """Call once per loop turn; returns the stall (s) just ended, if any."""
        now = self.clock()
        with self._lock:
            if self._closed:
                return None
            last, previous_phase, dumped = self._last, self.phase, self._dumped
            self._last, self.phase = now, phase
            if self._armed is None or now - self._armed >= self.rearm_s:
                self._armed, self._dumped = now, False
            cpu_before, cpu_after = self._cpu, self._cpu_latest
            self._cpu = self._cpu_latest
        stall = None
        if last is not None and now - last >= self.threshold_s - self.rearm_s:
            stall = now - last
            self.stalls += 1
            cpu = ""
            if cpu_before is not None and cpu_after is not None and cpu_after[0] > cpu_before[0]:
                cpu = "; sampled " + cpu_report(cpu_before[1], cpu_after[1], cpu_after[0] - cpu_before[0])
            self.log(f"[{self.label}] loop stalled {stall * 1000:.0f} ms during {previous_phase}"
                     + ("; thread stacks above" if dumped else "") + cpu)
            if self.stalls == self.max_dumps:
                self.log(f"[{self.label}] {self.stalls} stalls: no more stack dumps")
        return stall

    def suspend(self) -> None:
        """Before work that may rightly take long: disarm without ending watch."""
        with self._lock:
            self._last = self._armed = None
            self._dumped = False
            self._cpu = self._cpu_latest = None
            self._cpu_epoch += 1

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._armed = None
        self._wake.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(.2)
