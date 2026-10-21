"""Source frame identity, independent of scene-local animation time."""
import time
from typing import Optional

class SourceFrameIds:
    """Generate transport frame IDs that remain ordered across restarts.

    SimCamera owns its own small, sequential render-frame timeline. The outer
    streamer ID is transport provenance, so it uses the process start time in
    Unix microseconds as an epoch and increments locally. A restarted streamer
    therefore cannot fall behind the still-running Jetson header correlator
    merely because its local frame counter returned to one.
    """

    def __init__(self, *, start_time_ns: Optional[int] = None) -> None:
        epoch_ns = time.time_ns() if start_time_ns is None else int(start_time_ns)
        if epoch_ns < 0:
            raise ValueError("start_time_ns must be non-negative")
        self._epoch = epoch_ns // 1_000
        self.frames_sent = 0

    def next(self) -> int:
        self.frames_sent += 1
        return self._epoch + self.frames_sent
