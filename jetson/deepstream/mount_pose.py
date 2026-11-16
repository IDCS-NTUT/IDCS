"""Mount pose at a perception frame's source time, for the flight-intent model.

The selector process sees tracks in image coordinates only; a target's bearing
also needs where the mount pointed when the frame was captured. This keeps
the motion runtime's pose samples (``net.zmq_gimbal_state``, ~200 Hz, Jetson
monotonic sample times plus the PC-Jetson clock mapping) and interpolates
pan/tilt at a frame's ``source_time_ns``. A SIM frame is stamped with the
instant whose pose it renders (pc.resident_sim), so the two line up. Read-only:
no motion authority.
"""

from __future__ import annotations

import bisect
import json
from collections import deque
from typing import Optional, Tuple

MAX_GAP_NS = 50_000_000  # no pose sample this close on each side -> no bearing


class MountPoseHistory:
    def __init__(self, endpoint: str, *, context=None, horizon_s: float = 3.0):
        import zmq
        from common.zmq_keepalive import keepalive_context
        self._own_context = context is None
        self._context = keepalive_context() if context is None else context
        self._socket = self._context.socket(zmq.SUB)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.RCVHWM, 2048)
        self._socket.setsockopt(zmq.SUBSCRIBE, b"")
        self._socket.connect(endpoint)
        self._zmq = zmq
        self._horizon_ns = int(horizon_s * 1e9)
        self._times: deque = deque()
        self._poses: deque = deque()
        self._offset_ns: Optional[float] = None  # PC minus Jetson (mapping midpoint)

    def poll(self, *, max_messages: int = 256) -> int:
        """Receive a bounded batch, including malformed messages in the bound."""
        if type(max_messages) is not int or max_messages < 1:
            raise ValueError("max_messages must be a positive integer")
        added = 0
        for _ in range(max_messages):
            try:
                raw = self._socket.recv(self._zmq.NOBLOCK)
            except self._zmq.Again:
                break
            added += self.ingest(raw)
        return added

    def ingest(self, raw: bytes) -> int:
        try:
            message = json.loads(raw)
            state = message["state"]
            stamp = min(int(state["pan_sample_monotonic_ns"]), int(state["tilt_sample_monotonic_ns"]))
            pan, tilt = float(state["pan"]), float(state["tilt"])
        except (ValueError, KeyError, TypeError):
            return 0
        mapping = message.get("clock_mapping")
        if isinstance(mapping, dict):
            try:
                self._offset_ns = (int(mapping["offset_min_ns"]) + int(mapping["offset_max_ns"])) / 2.0
            except (KeyError, TypeError, ValueError):
                pass
        if self._times and stamp <= self._times[-1]:
            return 0
        self._times.append(stamp)
        self._poses.append((pan, tilt))
        while self._times and stamp - self._times[0] > self._horizon_ns:
            self._times.popleft()
            self._poses.popleft()
        return 1

    def pose_at(self, source_time_ns: int, clock_domain: str) -> Optional[Tuple[float, float, float]]:
        """(Jetson time s, pan, tilt) of the mount at a frame's source time, or None."""
        if clock_domain == "jetson_monotonic":
            t = float(source_time_ns)
        elif clock_domain == "pc_monotonic" and self._offset_ns is not None:
            t = float(source_time_ns) - self._offset_ns
        else:
            return None
        times = self._times
        if len(times) < 2:
            return None
        i = bisect.bisect_left(times, t)
        if i == 0 or i == len(times):
            return None
        t0, t1 = times[i - 1], times[i]
        if t - t0 > MAX_GAP_NS or t1 - t > MAX_GAP_NS:
            return None
        (p0, q0), (p1, q1) = self._poses[i - 1], self._poses[i]
        f = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        return t / 1e9, p0 + f * (p1 - p0), q0 + f * (q1 - q0)

    def close(self) -> None:
        self._socket.close(0)
        if self._own_context:
            self._context.term()
