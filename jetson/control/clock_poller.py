"""Dedicated source-clock polling, off the fixed-rate control loop."""

from __future__ import annotations

import json
import threading
import time
from collections import Counter

import zmq
from common.zmq_keepalive import keepalive_context

from jetson.control.clock_watchdog import ClockWatchdog, ClockWatchdogConfig
from jetson.control.timing import ClockBounds
from common.cadence import advance_deadline


def exchange_clock(context: zmq.Context, endpoint: str) -> ClockBounds | None:
    client = ClockExchangeClient(context, endpoint)
    try:
        return client.sample()
    finally:
        client.close()


class ClockExchangeClient:
    """Thread-owned persistent REQ; a failed exchange retires its socket.

    No reconnect/handshake on every healthy sample. A timeout never permits a
    late old reply to count as a fresh calibration. All four actual timestamps
    and the existing uncertainty checks remain unchanged.
    """
    def __init__(self, context, endpoint):
        self.context, self.endpoint, self.socket = context, endpoint, None

    def close(self):
        if self.socket is not None:
            self.socket.close(0)
            self.socket = None

    def sample(self):
        try:
            if self.socket is None:
                self.socket = self.context.socket(zmq.REQ)
                for option, value in ((zmq.LINGER, 0), (zmq.RCVTIMEO, 50), (zmq.SNDTIMEO, 50)):
                    self.socket.setsockopt(option, value)
                self.socket.connect(self.endpoint)
            sent_ns = time.monotonic_ns()
            self.socket.send_json({"version": 1, "jetson_send_ns": sent_ns})
            reply = json.loads(self.socket.recv())
            received_ns = time.monotonic_ns()
            if not isinstance(reply, dict) or reply.get("version") != 1 or reply.get("jetson_send_ns") != sent_ns:
                raise ValueError('clock reply does not match request')
            return ClockBounds.from_exchange(
                jetson_send_ns=sent_ns, pc_receive_ns=int(reply["pc_receive_ns"]),
                pc_send_ns=int(reply["pc_send_ns"]), jetson_receive_ns=received_ns,
                max_drift_ppm=None)
        except (ValueError, TypeError, KeyError, zmq.ZMQError):
            self.close()
            return None


class ClockPoller:
    def __init__(
        self, endpoint: str, policy: ClockWatchdogConfig, *, interval_s: float = 0.05,
    ) -> None:
        if not 0.02 <= interval_s <= 0.1:
            raise ValueError("clock poll interval must be in [20, 100] ms")
        self.endpoint = endpoint
        self.interval_s = interval_s
        self.watchdog = ClockWatchdog(policy)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._stats: Counter[str] = Counter()

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def bounds(self, *, now_ns: int) -> tuple[ClockBounds | None, str]:
        with self._lock:
            return self.watchdog.bounds(jetson_now_ns=now_ns)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats)

    def _run(self) -> None:
        context = keepalive_context()
        client = ClockExchangeClient(context, self.endpoint)
        try:
            period_ns = int(self.interval_s * 1e9)
            deadline = time.monotonic_ns()
            while not self._stop.is_set():
                sample = client.sample()
                self._observe_sample(sample)
                finished = time.monotonic_ns()
                deadline = advance_deadline(deadline, finished, period_ns)
                self._stop.wait(max(0., (deadline-time.monotonic_ns())/1e9))
        finally:
            client.close()
            context.destroy(linger=0)

    def _observe_sample(self, sample: ClockBounds | None) -> None:
        with self._lock:
            if sample is None:
                self._stats["exchange_failed"] += 1
                return
            width_ns = sample.offset_max_ns - sample.offset_min_ns
            self._stats["max_exchange_width_ns"] = max(
                self._stats["max_exchange_width_ns"], width_ns,
            )
            limit = self.watchdog.config.max_interval_width_ns
            if limit is not None and width_ns > limit:
                # An unusable exchange cannot refresh or contradict qualified
                # bounds. Treat it like a failed exchange: retain their actual
                # timestamp, expiry, drift budget and history. Repeated bad
                # samples still expire; clean contradictions still latch.
                self._stats["clock_exchange_uncertainty_exceeded"] += 1
                return
            outcome = self.watchdog.observe(sample)
            self._stats[outcome] += 1
