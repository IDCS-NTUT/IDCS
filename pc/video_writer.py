"""Shared persistent H.264/RTP writer; no controller or hardware imports."""
from __future__ import annotations

import queue
import time
from typing import Optional,Tuple
import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst
from common.rtp_identity import parse_rtp_identity
from common.source_frame_ids import SourceFrameIds

PIPELINE_TEMPLATE = (
    "appsrc name=src is-live=true block=false do-timestamp=true format=time "  # <-- non-blocking, self timestamps
    "caps=video/x-raw,format=BGR,width={w},height={h},framerate={fps}/1 ! "
    "videoconvert ! "
    "{pre_encode_caps} ! "
    "{encoder_chain} ! "
    "h264parse ! "
    "queue leaky=downstream max-size-buffers=120 max-size-bytes=0 max-size-time=0 ! "  # <-- drop if downstream slow
    "rtph264pay name=rtp_pay pt=96 config-interval=1 aggregate-mode=none ! "
    "udpsink {udp_bind}host={host} port={port} sync=false async=false"
)


ENCODER_CANDIDATES = (
    {
        "name": "nvh264enc",
        "pre_encode_caps": "video/x-raw,format=NV12,colorimetry=bt709,interlace-mode=progressive,chromasite=mpeg2",
        "encoder_chain": "nvh264enc preset=low-latency-hq zerolatency=true rc-mode=cbr bframes=0 gop-size=30 bitrate={br}",
    },
    {
        "name": "vah264enc",
        "pre_encode_caps": "video/x-raw,format=NV12,colorimetry=bt709,interlace-mode=progressive,chromasite=mpeg2",
        "encoder_chain": "vah264enc rate-control=cbr bitrate={br} keyframe-period=30",
    },
    {
        "name": "x264enc",
        "pre_encode_caps": "video/x-raw,format=I420,colorimetry=bt709,interlace-mode=progressive,chromasite=mpeg2",
        "encoder_chain": "x264enc tune=zerolatency speed-preset=ultrafast key-int-max=30 bitrate={br} byte-stream=true",
    },
)


def build_uplink_pipeline(
    *,
    w: int,
    h: int,
    fps: int,
    br: int,
    host: str,
    port: int,
    bind_ip: Optional[str] = None,
    pre_encode_caps: str,
    encoder_chain: str,
) -> str:
    pre_encode_caps_resolved = pre_encode_caps.format(br=br)
    encoder_chain_resolved = encoder_chain.format(br=br)
    udp_bind = f"bind-address={bind_ip} " if bind_ip else ""
    return PIPELINE_TEMPLATE.format(
        w=w,
        h=h,
        fps=fps,
        br=br,
        host=host,
        port=port,
        udp_bind=udp_bind,
        pre_encode_caps=pre_encode_caps_resolved,
        encoder_chain=encoder_chain_resolved,
    )


def create_video_writer_with_auto_encoder(
    *,
    w: int,
    h: int,
    fps: int,
    br: int,
    host: str,
    port: int,
    bind_ip: Optional[str] = None,
    verified_rtp_headers: bool = False,
    continuous_clock: bool = False,
) -> Tuple["GstVideoWriter", str]:
    last_error: Optional[Exception] = None
    for candidate in ENCODER_CANDIDATES:
        enc_name = str(candidate["name"])
        if Gst.ElementFactory.find(enc_name) is None:
            continue
        pipeline = build_uplink_pipeline(
            w=w,
            h=h,
            fps=fps,
            br=br,
            host=host,
            port=port,
            bind_ip=bind_ip,
            pre_encode_caps=str(candidate["pre_encode_caps"]),
            encoder_chain=str(candidate["encoder_chain"]),
        )
        try:
            writer = GstVideoWriter(pipeline, fps=fps, verified_rtp_headers=verified_rtp_headers,
                continuous_clock=continuous_clock)
        except Exception as exc:
            last_error = exc
            print(f"[streamer] Encoder {enc_name} unavailable at runtime ({exc}); trying next.")
            continue
        print(f"[streamer] Using H.264 encoder: {enc_name}")
        return writer, enc_name

    known = ", ".join(str(c["name"]) for c in ENCODER_CANDIDATES)
    if last_error is not None:
        raise SystemExit(
            f"No usable H.264 encoder found ({known}). Last error: {last_error}"
        ) from last_error
    raise SystemExit(
        f"No H.264 encoder plugin found. Install one of: {known}"
    )


class GstVideoWriter:
    def __init__(self, pipeline: str, *, fps: int, verified_rtp_headers: bool = False,
                 continuous_clock: bool = False) -> None:
        self._pipeline = Gst.parse_launch(pipeline)
        self._appsrc = self._pipeline.get_by_name("src")
        if self._appsrc is None:
            raise RuntimeError("GStreamer pipeline missing appsrc named 'src'")
        self._appsrc.set_property("format", Gst.Format.TIME)
        self._frame_count = 0
        self._continuous_clock = continuous_clock
        self._last_pts = -1
        self._frame_duration_ns = int(1e9 / fps) if fps > 0 else None
        self._verified_rtp_headers = verified_rtp_headers
        self._identity_headers: queue.SimpleQueue[dict[str, int | str]] = queue.SimpleQueue()
        self._rtp_packets = 0
        self._rtp_markers = 0
        self._rtp_missing_meta = 0
        self._identity_queued = 0
        self._first_input_ns = self._first_packet_ns = self._first_marker_ns = None
        self._frame_id_caps = Gst.Caps.from_string("timestamp/x-idcs-frame-counter")
        self._source_time_caps = Gst.Caps.from_string("timestamp/x-system-monotonic")
        if verified_rtp_headers:
            payloader = self._pipeline.get_by_name("rtp_pay")
            if payloader is None:
                raise RuntimeError("verified RTP headers require named payloader")
            if (payloader.get_factory().get_name() != 'rtph264pay'
                    or int(payloader.get_property('aggregate-mode')) != 0):
                raise RuntimeError('verified RTP writer requires non-aggregating H264 payloader')
            payloader.get_static_pad("src").add_probe(
                Gst.PadProbeType.BUFFER | Gst.PadProbeType.BUFFER_LIST, self._rtp_probe
            )
        self._pipeline.set_state(Gst.State.PLAYING)
        self._opened = True

    def _rtp_probe(self, _pad, info):
        if info.type & Gst.PadProbeType.BUFFER_LIST:
            buffer_list = info.get_buffer_list()
            count = buffer_list.length()
            if count:
                # rtph264pay's non-aggregating list is one fragmented NAL.
                # Only its final fragment can carry the AU marker. Walking and
                # mapping every fragment here held the send task behind Python
                # while newer pictures accumulated, stretching the first IDR.
                # This contract is checked against native payloader output in
                # tests; never use this optimization on an arbitrary RTP list.
                self._inspect_rtp_buffer(buffer_list.get(count-1), packet_count=count)
        elif info.type & Gst.PadProbeType.BUFFER:
            buffer = info.get_buffer()
            if buffer is not None:
                self._inspect_rtp_buffer(buffer)
        return Gst.PadProbeReturn.OK

    def _inspect_rtp_buffer(self, buffer, *, packet_count=1) -> None:
        if self._first_packet_ns is None:self._first_packet_ns=time.monotonic_ns()
        self._rtp_packets += packet_count
        try:
            # Copy only the fixed header. Mapping the whole multi-memory packet
            # merges/copies payload memory that identity inspection never uses.
            packet = parse_rtp_identity(buffer.extract_dup(0,12))
        except ValueError:
            return
        if not packet.marker:
            return
        self._rtp_markers += 1
        if self._first_marker_ns is None:self._first_marker_ns=time.monotonic_ns()
        frame_meta = buffer.get_reference_timestamp_meta(self._frame_id_caps)
        time_meta = buffer.get_reference_timestamp_meta(self._source_time_caps)
        if frame_meta is None or time_meta is None:
            self._rtp_missing_meta += 1
            return
        source_time_ns = int(time_meta.timestamp)
        self._identity_headers.put({
            "origin": "pc",
            "frame_id": int(frame_meta.timestamp),
            "src_ts_ms": source_time_ns // 1_000_000,
            "source_time_ns": source_time_ns,
            "source_clock_domain": "pc_monotonic",
            "rtp_ssrc": packet.key.ssrc,
            "rtp_timestamp": packet.key.timestamp,
        })
        self._identity_queued += 1

    def identity_report(self) -> dict[str, int | None]:
        return {
            "rtp_packets": self._rtp_packets,
            "rtp_markers": self._rtp_markers,
            "rtp_missing_meta": self._rtp_missing_meta,
            "identity_queued": self._identity_queued,
            "first_input_local_ns": self._first_input_ns,
            "first_packet_local_ns": self._first_packet_ns,
            "first_marker_local_ns": self._first_marker_ns,
        }

    def wait_identity_header(self, timeout_s: float) -> dict[str, int | str] | None:
        try:
            return self._identity_headers.get(timeout=timeout_s)
        except queue.Empty:
            return None

    def isOpened(self) -> bool:
        return self._opened

    def write(self, frame, *, frame_id: int | None = None, source_time_ns: int | None = None) -> bool:
        if not self._opened:
            return False
        if self._first_input_ns is None:self._first_input_ns=time.monotonic_ns()
        data = frame.tobytes()
        buf = Gst.Buffer.new_allocate(None, len(data), None)
        buf.fill(0, data)
        if self._frame_duration_ns is not None:
            buf.duration = self._frame_duration_ns
            if self._continuous_clock:
                clock = self._pipeline.get_clock()
                if clock is None:
                    raise RuntimeError('resident encoder has no running clock')
                # A dormant scene/source must not resume with frame-count PTS
                # hundreds of milliseconds behind the still-resident pipeline.
                buf.pts = max(self._last_pts+1,clock.get_time()-self._pipeline.get_base_time())
            else:
                buf.pts = self._frame_count * self._frame_duration_ns
            self._last_pts = buf.pts
            buf.dts = buf.pts
        if self._verified_rtp_headers:
            if frame_id is None or source_time_ns is None:
                raise ValueError("verified RTP headers require frame ID and source time")
            if buf.add_reference_timestamp_meta(
                self._frame_id_caps, frame_id, Gst.CLOCK_TIME_NONE
            ) is None or buf.add_reference_timestamp_meta(
                self._source_time_caps, source_time_ns, Gst.CLOCK_TIME_NONE
            ) is None:
                raise RuntimeError("cannot attach source-frame metadata to video buffer")
        self._frame_count += 1
        ret = self._appsrc.emit("push-buffer", buf)
        if ret != Gst.FlowReturn.OK:
            self._opened = False
            return False
        return True

    def end_of_stream(self) -> None:
        if self._appsrc is not None:
            self._appsrc.emit("end-of-stream")

    def release(self) -> None:
        if self._pipeline is not None:
            self._pipeline.set_state(Gst.State.NULL)
        self._opened = False
