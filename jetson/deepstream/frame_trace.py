"""Bounded, opt-in JSONL timing trace for the passive DeepStream runtime."""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any
from common.bounded_diagnostics import RotatingDiagnostic


class FrameTrace:
    """Never-blocking producer with a bounded background JSONL writer."""

    def __init__(self, path: Path, *, max_frames: int = 4096, queue_size: int = 256) -> None:
        if not 1 <= max_frames <= 1_000_000:
            raise ValueError("frame trace max_frames must be in 1..1000000")
        if not 1 <= queue_size <= 16384:
            raise ValueError("frame trace queue_size must be in 1..16384")
        self.path, self.max_frames = Path(path), max_frames
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=queue_size)
        self.frames = self.dropped = 0
        self._stages: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._frame_stages: OrderedDict[int, dict[str, int]] = OrderedDict()
        # A planner result is normally received after the corresponding frame
        # was published.  Retain its join key so a late worker mark can be
        # appended as a compact supplemental record instead of being lost.
        self._finished_frames: OrderedDict[int, int | None] = OrderedDict()
        self._lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(target=self._write, name="frame-trace-jsonl", daemon=True)
        self._thread.start()

    def emit(self, record: dict[str, Any]) -> bool:
        """Queue one compact record; called from streaming probes and never waits."""
        if self._closed or self.frames >= self.max_frames:
            return False
        self.frames += 1
        try:
            self._queue.put_nowait(record)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def event(self, kind: str, timestamp_ns: int, **fields) -> None:
        """Supplemental measurement receipt without the correlation mutex."""
        if self._closed or self.frames >= self.max_frames:
            return
        try:
            self._queue.put_nowait(dict(type=kind, monotonic_ns=timestamp_ns, **fields))
        except queue.Full:
            self.dropped += 1

    def mark(self, stage: str, timestamp_ns: int, pts_ns: int | None) -> None:
        """Keep only a bounded local PTS correlation cache; never wait on IO."""
        if self._closed or pts_ns is None:
            return
        with self._lock:
            row=self._stages.setdefault(int(pts_ns),{})
            row[stage]=int(timestamp_ns)
            self._stages.move_to_end(int(pts_ns))
            while len(self._stages)>512:self._stages.popitem(last=False)

    def mark_selector(self, timestamp_ns: int, pts_ns: int | None, active_pad: str | None) -> None:
        """Record the resident selector handoff and the pad selected for it."""
        if self._closed or pts_ns is None:
            return
        with self._lock:
            row = self._stages.setdefault(int(pts_ns), {})
            row["input_selector_output"] = int(timestamp_ns)
            row["input_selector_active_pad"] = active_pad or "unknown"
            self._stages.move_to_end(int(pts_ns))
            while len(self._stages) > 512:
                self._stages.popitem(last=False)

    def mark_frame(self, stage: str, timestamp_ns: int, frame_id: int) -> None:
        if self._closed:return
        with self._lock:
            finished_pts = self._finished_frames.get(int(frame_id), ...)
            if finished_pts is not ...:
                self._finished_frames.move_to_end(int(frame_id))
                self._emit_late_frame_stage(stage, timestamp_ns, frame_id, finished_pts)
                return
            row=self._frame_stages.setdefault(int(frame_id),{})
            row[stage]=int(timestamp_ns)
            self._frame_stages.move_to_end(int(frame_id))
            while len(self._frame_stages)>512:self._frame_stages.popitem(last=False)

    def emit_stage(self, stage: str, timestamp_ns: int, pts_ns: int | None) -> None:
        """Emit a downstream pad receipt after a snapshot record was finalized."""
        if self._closed or pts_ns is None:return
        try:self._queue.put_nowait({'pts_ns':int(pts_ns),'ts':{stage:int(timestamp_ns)}})
        except queue.Full:self.dropped+=1

    def finish(self, *, pts_ns: int | None, frame_id: int, counts: dict[str, int], timestamp_ns: int) -> bool:
        with self._lock:
            ts={} if pts_ns is None else self._stages.pop(int(pts_ns),{})
            ts.update(self._frame_stages.pop(int(frame_id),{}))
            self._finished_frames[int(frame_id)] = pts_ns
            self._finished_frames.move_to_end(int(frame_id))
            while len(self._finished_frames)>512:self._finished_frames.popitem(last=False)
        ts['snapshot_publish']=int(timestamp_ns)
        return self.emit({'frame_id':int(frame_id),'pts_ns':pts_ns,'ts':ts,**counts})

    def _emit_late_frame_stage(self, stage: str, timestamp_ns: int, frame_id: int,
                               pts_ns: int | None) -> None:
        """Append a worker mark for a snapshot already written; never block."""
        try:
            self._queue.put_nowait({'frame_id':int(frame_id),'pts_ns':pts_ns,
                                    'ts':{stage:int(timestamp_ns)}})
        except queue.Full:
            self.dropped += 1

    def _write(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Retain prior windows after a restart/crash.  The header makes
            # independently started segments explicit to offline consumers.
            sink = RotatingDiagnostic(self.path, max_bytes=16 * 1024**2, files=4)
            if not sink.write((json.dumps({"type":"frame_trace_start", "pid":os.getpid(),
                                         "start_monotonic_ns":time.monotonic_ns()},
                                        separators=(",", ":")) + "\n").encode(), whole_record=True):
                self.dropped += 1
            while True:
                record = self._queue.get()
                if record is None:
                    return
                if not sink.write((json.dumps(record, separators=(",", ":")) + "\n").encode(), whole_record=True):
                    self.dropped += 1
        except OSError:
            # A trace cannot fault or delay perception. Producers retain counters.
            self.dropped += 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            # The writer will drain; a tiny helper avoids blocking the caller.
            threading.Thread(target=lambda: self._queue.put(None), daemon=True).start()
        self._thread.join(2)
