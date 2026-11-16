"""Control-free transport for correlated PerceptionSnapshot V2 metadata."""

from __future__ import annotations

import threading
from collections import Counter
from typing import Any

import zmq
from common.zmq_keepalive import keepalive_context

from common.perception import PerceptionSnapshotV2, perception_snapshot_to_json
from jetson.deepstream.header_correlation import FrameHeader, HeaderCorrelator
from common.rtp_identity import RtpFrameKey
from common.frame_identity import FrameIdentityJoiner, SourceFrameHeader
from common.runtime_state import RuntimeToken


class SnapshotTransport:
    """Correlate optional PC headers and publish only immutable V2 snapshots."""

    def __init__(
        self,
        *,
        header_bind: str | None,
        snapshot_bind: str,
        capacity: int = 8,
        verified_rtp_headers: bool = False,
        runtime_bind: str | None = None,
        runtime_export: str | None = None,
    ) -> None:
        if not snapshot_bind:
            raise ValueError("snapshot_bind is required")
        if runtime_bind is not None:
            from common.runtime_ipc import loopback_endpoint
            loopback_endpoint(runtime_bind)
        if runtime_export is not None:
            from common.runtime_ipc import tcp_endpoint
            if runtime_bind is None:raise ValueError('runtime export requires private publication too')
            tcp_endpoint(runtime_export,bind=True)
        self._ctx = keepalive_context()
        self._pull = None
        self._header_bind=header_bind
        self._header_thread=None
        self._header_stop=threading.Event()
        self.header_error=None
        if header_bind is not None and runtime_bind is None:
            self._pull = self._ctx.socket(zmq.PULL)
            self._pull.setsockopt(zmq.RCVHWM, capacity)
            self._pull.setsockopt(zmq.LINGER, 0)
            self._pull.bind(header_bind)
        self._snapshot_pub = self._ctx.socket(zmq.PUB)
        self._snapshot_pub.setsockopt(zmq.SNDHWM, 1)
        self._snapshot_pub.setsockopt(zmq.CONFLATE, 1)
        self._snapshot_pub.setsockopt(zmq.LINGER, 0)
        self._snapshot_pub.bind(snapshot_bind)
        self._runtime_pub=None
        if runtime_bind is not None:
            from common.runtime_ipc import loopback_endpoint
            self._runtime_pub=self._ctx.socket(zmq.PUB)
            self._runtime_pub.setsockopt(zmq.SNDHWM,1)
            self._runtime_pub.setsockopt(zmq.CONFLATE,1)
            self._runtime_pub.setsockopt(zmq.LINGER,0)
            self._runtime_pub.bind(loopback_endpoint(runtime_bind))
            if runtime_export is not None:
                from common.runtime_ipc import tcp_endpoint
                self._runtime_pub.bind(tcp_endpoint(runtime_export,bind=True))
        self.correlator = HeaderCorrelator(capacity=capacity)
        self.verified_rtp_headers = verified_rtp_headers
        self.identity_joiner = FrameIdentityJoiner(capacity=max(capacity, 256)) if verified_rtp_headers else None
        self._identity_lock = threading.Lock()
        self.identity_headers_accepted = 0
        self.identity_markers_seen = 0
        self.identity_matches = 0
        self.identity_failure_reasons: Counter[str] = Counter()
        self.invalid_headers = 0
        self.published = 0
        self.withheld_no_header = 0
        if header_bind is not None and runtime_bind is not None:
            self._start_header_reader(capacity)

    def _start_header_reader(self,capacity):
        ready=threading.Event()
        def run():
            sock=self._ctx.socket(zmq.PULL)
            sock.setsockopt(zmq.RCVHWM,capacity);sock.setsockopt(zmq.LINGER,0)
            sock.setsockopt(zmq.MAXMSGSIZE,65536)
            try:
                sock.bind(self._header_bind);ready.set()
                while not self._header_stop.is_set():
                    if not sock.poll(20):continue
                    try:self.accept_header(sock.recv_json())
                    except ValueError:self.invalid_headers+=1
            except Exception as exc:self.header_error=str(exc);ready.set()
            finally:sock.close(0)
        self._header_thread=threading.Thread(target=run,name='resident-frame-headers',daemon=True)
        self._header_thread.start()
        if not ready.wait(1) or self.header_error:
            self.close()
            raise RuntimeError(self.header_error or 'resident header reader startup timeout')

    def accept_header(self,payload):
        if not isinstance(payload,dict):
            self.invalid_headers+=1;return
        if self.identity_joiner is not None:
            try:
                tag=payload.get('runtime_token')
                header=SourceFrameHeader(key=RtpFrameKey(int(payload['rtp_ssrc']),int(payload['rtp_timestamp'])),
                    frame_id=int(payload['frame_id']),source_time_ns=int(payload['source_time_ns']),
                    source_clock_domain=str(payload['source_clock_domain']),
                    runtime_token=None if tag is None else RuntimeToken.model_validate(tag))
                with self._identity_lock:
                    self.identity_joiner.push_header(header);self.identity_headers_accepted+=1
            except (KeyError,TypeError,ValueError):self.invalid_headers+=1
        elif not self.correlator.push_mapping(payload):self.invalid_headers+=1

    def drain_headers(self) -> None:
        if self._pull is None:
            return
        while True:
            try:
                payload: Any = self._pull.recv_json(flags=zmq.NOBLOCK)
            except zmq.Again:
                return
            self.accept_header(payload)

    def push_rtp_marker(self, *, decoded_pts_ns: int, key: RtpFrameKey) -> None:
        if self.identity_joiner is not None:
            with self._identity_lock:
                self.identity_joiner.push_marker(decoded_pts_ns=decoded_pts_ns, key=key)
                self.identity_markers_seen += 1

    def next_header(self, *, decoded_pts_ns: int | None = None) -> FrameHeader | None:
        if self.identity_joiner is not None:
            with self._identity_lock:
                result = (
                    self.identity_joiner.match(decoded_pts_ns=decoded_pts_ns)
                    if decoded_pts_ns is not None else None
                )
                if result is not None:
                    if result.verified:
                        self.identity_matches += 1
                    else:
                        self.identity_failure_reasons[result.reason] += 1
            source = result.header if result is not None and result.verified else None
            header = None if source is None else FrameHeader(
                frame_id=source.frame_id,
                src_ts_ms=source.source_time_ns // 1_000_000,
                source_time_ns=source.source_time_ns,
                source_identity_verified=True,
                runtime_token=source.runtime_token,
                source_clock_domain=source.source_clock_domain,
            )
        else:
            header = self.correlator.match_next().header
        if header is None:
            self.withheld_no_header += 1
        return header

    @property
    def requires_headers(self) -> bool:
        return self._header_bind is not None

    def publish(self, snapshot: PerceptionSnapshotV2) -> bool:
        try:
            self._snapshot_pub.send_string(
                perception_snapshot_to_json(snapshot), flags=zmq.NOBLOCK
            )
        except zmq.Again:
            return False
        self.published += 1
        return True

    def report(self) -> dict[str, int | bool]:
        return {
            "header_correlation": self.requires_headers,
            "published": self.published,
            "withheld_no_header": self.withheld_no_header,
            "invalid_headers": self.invalid_headers,
            "dropped_overflow": self.correlator.dropped_overflow,
            "dropped_nonmonotonic": self.correlator.dropped_nonmonotonic,
            "verified_rtp_headers": self.verified_rtp_headers,
            "identity_ambiguous_headers": 0 if self.identity_joiner is None else self.identity_joiner.ambiguous_headers,
            "identity_ambiguous_markers": 0 if self.identity_joiner is None else self.identity_joiner.ambiguous_markers,
            "identity_headers_accepted": self.identity_headers_accepted,
            "identity_markers_seen": self.identity_markers_seen,
            "identity_matches": self.identity_matches,
            "identity_failure_reasons": dict(self.identity_failure_reasons),
        }

    def publish_runtime(self,envelope):
        if self._runtime_pub is None:raise RuntimeError('runtime publication not configured')
        try:self._runtime_pub.send_string(envelope.model_dump_json(),flags=zmq.NOBLOCK)
        except zmq.Again:return False
        return True

    def close(self) -> None:
        self._header_stop.set()
        if self._header_thread is not None:
            self._header_thread.join(1)
            if self._header_thread.is_alive():raise RuntimeError('frame header reader did not retire')
        if self._pull is not None:
            self._pull.close()
        self._snapshot_pub.close()
        if self._runtime_pub is not None:self._runtime_pub.close(0)
        self._ctx.destroy(linger=0)
