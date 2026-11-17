"""Shared persistent H.264/RTP writer; no controller or hardware imports."""
from __future__ import annotations

import json
from pathlib import Path
import queue
import re
import threading
import time
from typing import Optional,Tuple
import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst
from common.rtp_identity import parse_rtp_identity
from common.source_frame_ids import SourceFrameIds
from common.encoded_queue import encoded_queue

PIPELINE_TEMPLATE = (
    "appsrc name=src is-live=true block=false do-timestamp=true format=time max-buffers=1 max-bytes=0 max-time=0 leaky-type=downstream "  # <-- non-blocking, self timestamps
    "caps=video/x-raw,format=BGR,width={w},height={h},framerate={fps}/1 ! "
    "videoconvert ! "
    "{pre_encode_caps} ! "
    "{encoder_chain} ! "
    "h264parse name=uplink_parser config-interval=-1 ! video/x-h264,stream-format=byte-stream,alignment=au ! {capture_tee}"
    "{encoded_send}"
    "rtph264pay name=rtp_pay pt=96 config-interval=1 aggregate-mode=none ! uplink_session.send_rtp_sink_0 "
    "rtpbin name=uplink_session rtp-profile=avpf "
    "uplink_session.send_rtp_src_0 ! "
    "udpsink name=video_udp {udp_bind}host={host} port={port} sync=false async=false"
    " udpsrc name=uplink_feedback port=5001 caps=application/x-rtcp ! uplink_session.recv_rtcp_sink_0 "
    "uplink_session.send_rtcp_src_0 ! udpsink host={host} port=5005 sync=false async=false "
    "{capture_branch}"
)
# Optional encoder-output AU evidence copy (tools.roi_live_trial --capture):
# a leaky branch into an appsink drained by a writer thread, so the send path
# never waits for Python or the disk.
CAPTURE_TEE = "tee name=au_tee ! "
CAPTURE_BRANCH = (
    " au_tee. ! queue leaky=downstream max-size-buffers=240 max-size-bytes=0 max-size-time=0 ! "
    "h264parse config-interval=-1 ! video/x-h264,stream-format=byte-stream,alignment=au ! "
    "appsink name=au_copy emit-signals=false sync=false async=false drop=true max-buffers=240"
)
CAPTURE_MAX_BYTES = 256 * 1024 * 1024


ENCODER_CANDIDATES = (
    {
        "name": "nvh264enc",
        "pre_encode_caps": "video/x-raw,format=NV12,colorimetry=bt709,interlace-mode=progressive,chromasite=mpeg2",
        "encoder_chain": "nvh264enc name=uplink_encoder preset=low-latency-hq zerolatency=true rc-mode=cbr bframes=0 gop-size=30 bitrate={br}",
    },
    {
        "name": "vah264enc",
        "pre_encode_caps": "video/x-raw,format=NV12,colorimetry=bt709,interlace-mode=progressive,chromasite=mpeg2",
        "encoder_chain": "vah264enc name=uplink_encoder rate-control=cbr bitrate={br} b-frames=0 key-int-max=30",
    },
    {
        "name": "x264enc",
        "pre_encode_caps": "video/x-raw,format=I420,colorimetry=bt709,interlace-mode=progressive,chromasite=mpeg2",
        "encoder_chain": "x264enc name=uplink_encoder tune=zerolatency speed-preset=ultrafast key-int-max=30 bitrate={br} byte-stream=true",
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
    capture: bool = False,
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
        encoded_send=encoded_queue("uplink_send"),
        capture_tee=CAPTURE_TEE if capture else "",
        capture_branch=CAPTURE_BRANCH if capture else "",
        pre_encode_caps=pre_encode_caps_resolved,
        encoder_chain=encoder_chain_resolved,
    )


def va_encoder_factory(context_path=None) -> str:
    """Select a VA device only from the content-sealed host context."""
    path = Path(context_path) if context_path is not None else Path(__file__).resolve().parents[1] / "deploy/host-context.json"
    context = json.loads(path.read_text()) if path.exists() else {}
    factory = context.get("va_encoder_factory", "vah264enc")
    if not isinstance(factory, str) or re.fullmatch(r"va(?:renderD[0-9]+)?h264enc", factory) is None:
        raise ValueError("invalid sealed VA encoder factory")
    return factory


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
    capture: bool = False,
) -> Tuple["GstVideoWriter", str]:
    last_error: Optional[Exception] = None
    for candidate in ENCODER_CANDIDATES:
        enc_name = str(candidate["name"])
        encoder_chain = str(candidate["encoder_chain"])
        if enc_name == "vah264enc":
            enc_name = va_encoder_factory()
            encoder_chain = encoder_chain.replace("vah264enc", enc_name, 1)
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
            encoder_chain=encoder_chain,
            capture=capture,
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
        self._identity_headers: queue.Queue = queue.Queue(maxsize=8)
        self._identity_dropped = 0
        self._rtp_packets = 0
        self._rtp_markers = 0
        self._rtp_missing_meta = 0
        self._identity_queued = 0
        self._first_input_ns = self._first_packet_ns = self._first_marker_ns = None
        self._frame_id_caps = Gst.Caps.from_string("timestamp/x-idcs-frame-counter")
        self._source_time_caps = Gst.Caps.from_string("timestamp/x-system-monotonic")
        self._standby_frames = 0
        self._standby_error = None
        self._resume_keyframe = False
        parser = self._pipeline.get_by_name("uplink_parser")
        if verified_rtp_headers and parser is not None:
            # Frame zero is private warmup, never a source frame. Drop it
            # before capture, resync queue, payloader, RTCP and UDP. Filtering
            # encoded metadata also fences a late warm completion at SIM start.
            parser.get_static_pad("src").add_probe(
                Gst.PadProbeType.BUFFER, self._standby_probe)
            self._appsrc.get_static_pad("src").add_probe(
                Gst.PadProbeType.BUFFER, self._resume_probe)

        if verified_rtp_headers:
            payloader = self._pipeline.get_by_name("rtp_pay")
            if payloader is None:
                raise RuntimeError("verified RTP headers require named payloader")
            if (payloader.get_factory().get_name() != 'rtph264pay'
                    or int(payloader.get_property('aggregate-mode')) != 0):
                raise RuntimeError('verified RTP writer requires non-aggregating H264 payloader')
            # Observe final native session bytes; SSRC collision handling belongs
            # to rtpbin, so the pre-session payloader is not the wire oracle.
            udp=self._pipeline.get_by_name('video_udp')
            packet_pad=payloader.get_static_pad('src') if udp is None else udp.get_static_pad('sink')
            packet_pad.add_probe(
                Gst.PadProbeType.BUFFER | Gst.PadProbeType.BUFFER_LIST, self._rtp_probe
            )
        self._capture_sink = self._pipeline.get_by_name("au_copy")
        self._capture_lock = threading.Lock()
        self._capture = None  # dict(path, video, index, bytes, frames, started) while on
        self._capture_stop = threading.Event()
        self._capture_thread = None
        self._pipeline.set_state(Gst.State.PLAYING)
        self._opened = True
        if self._capture_sink is not None:
            self._capture_thread = threading.Thread(target=self._drain_capture, name="au-capture", daemon=True)
            self._capture_thread.start()

    def _standby_probe(self, _pad, info):
        buffer = info.get_buffer()
        meta = buffer.get_reference_timestamp_meta(self._frame_id_caps)
        if meta is None:
            self._standby_error = "encoded frame lost identity before standby fence"
            return Gst.PadProbeReturn.DROP
        if int(meta.timestamp) == 0:
            self._standby_frames += 1
            return Gst.PadProbeReturn.DROP
        return Gst.PadProbeReturn.OK

    def _resume_probe(self, pad, info):
        buffer = info.get_buffer()
        meta = buffer.get_reference_timestamp_meta(self._frame_id_caps)
        if meta is not None:
            if int(meta.timestamp) == 0:
                self._resume_keyframe = True
            elif self._resume_keyframe:
                # Serialized with the raw frame, so an outstanding warm frame
                # cannot consume the first live picture's IDR request.
                structure, _ = Gst.Structure.from_string(
                    "GstForceKeyUnit, timestamp=(guint64)%d, "
                    "stream-time=(guint64)%d, running-time=(guint64)%d, "
                    "all-headers=(boolean)true, count=(uint)0"
                    % (buffer.pts, Gst.CLOCK_TIME_NONE, buffer.pts))
                event = Gst.Event.new_custom(Gst.EventType.CUSTOM_DOWNSTREAM, structure)
                if not pad.push_event(event):
                    self._standby_error = "encoder rejected standby resume keyframe"
                self._resume_keyframe = False
        return Gst.PadProbeReturn.OK

    def write_standby(self, image):
        if not self._verified_rtp_headers or self._pipeline.get_by_name("uplink_parser") is None:
            raise RuntimeError("standby encoding requires the verified output fence")
        return self.write(image, frame_id=0, source_time_ns=time.monotonic_ns())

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
        header = {
            "origin": "pc",
            "frame_id": int(frame_meta.timestamp),
            "src_ts_ms": source_time_ns // 1_000_000,
            "source_time_ns": source_time_ns,
            "source_clock_domain": "pc_monotonic",
            "rtp_ssrc": packet.key.ssrc,
            "rtp_timestamp": packet.key.timestamp,
        }
        try:self._identity_headers.put_nowait(header)
        except queue.Full:
            try:self._identity_headers.get_nowait()
            except queue.Empty:pass
            self._identity_dropped += 1
            self._identity_headers.put_nowait(header)
        self._identity_queued += 1

    def identity_report(self) -> dict[str, object]:
        udp = self._pipeline.get_by_name('video_udp')
        return {
            "standby_frames": self._standby_frames,
            "standby_error": self._standby_error,
            "rtp_packets": self._rtp_packets,
            "rtp_markers": self._rtp_markers,
            "rtp_missing_meta": self._rtp_missing_meta,
            "identity_queued": self._identity_queued,
            "identity_dropped": self._identity_dropped,
            "encoded_queue": self._encoded_queue_status(),
            "first_input_local_ns": self._first_input_ns,
            "first_packet_local_ns": self._first_packet_ns,
            "first_marker_local_ns": self._first_marker_ns,
            "udp_bytes_served": None if udp is None else int(udp.get_property('bytes-served')),
        }

    def _encoded_queue_status(self):
        element=self._pipeline.get_by_name("uplink_send")
        if element is None:return None
        with element.mailbox.condition:
            return dict(element.mailbox.counts,waiting_for_idr=element.mailbox.waiting)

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

    def start_capture(self, directory: Path) -> dict:
        """Write encoder-output AUs, from the next keyframe, to ``directory``.

        Queue resync may retire an AU after this evidence tee; the wire oracle
        remains the final RTP marker probe.
        """
        if self._capture_sink is None:
            raise RuntimeError("writer was built without the capture branch")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        with self._capture_lock:
            if self._capture is not None:
                raise RuntimeError("capture already running")
            self._capture = dict(path=str(directory), video=open(directory / "clip.h264", "wb"),
                                 index=open(directory / "index.jsonl", "w"), bytes=0, frames=0,
                                 started=False, truncated=False)
        return dict(path=str(directory))

    def stop_capture(self) -> dict | None:
        with self._capture_lock:
            capture, self._capture = self._capture, None
        if capture is None:
            return None
        capture["video"].close()
        capture["index"].close()
        return {k: capture[k] for k in ("path", "bytes", "frames", "truncated")}

    def _drain_capture(self) -> None:
        while not self._capture_stop.is_set():
            sample = self._capture_sink.emit("try-pull-sample", 100 * Gst.MSECOND)
            if sample is None:
                continue
            buffer = sample.get_buffer()
            with self._capture_lock:
                capture = self._capture
                if capture is None or capture["truncated"]:
                    continue
                keyframe = not buffer.has_flags(Gst.BufferFlags.DELTA_UNIT)
                if not capture["started"] and not keyframe:
                    continue  # a decoder needs the clip to begin at a keyframe
                frame_meta = buffer.get_reference_timestamp_meta(self._frame_id_caps)
                time_meta = buffer.get_reference_timestamp_meta(self._source_time_caps)
                data = buffer.extract_dup(0, buffer.get_size())
                if capture["bytes"] + len(data) > CAPTURE_MAX_BYTES:
                    capture["truncated"] = True
                    continue
                capture["started"] = True
                capture["video"].write(data)
                capture["index"].write(json.dumps(dict(
                    frame_id=None if frame_meta is None else int(frame_meta.timestamp),
                    source_time_ns=None if time_meta is None else int(time_meta.timestamp),
                    size=len(data), keyframe=keyframe)) + "\n")
                capture["bytes"] += len(data)
                capture["frames"] += 1

    def end_of_stream(self) -> None:
        if self._appsrc is not None:
            self._appsrc.emit("end-of-stream")

    def release(self) -> None:
        self._capture_stop.set()
        if self._capture_thread is not None:
            self._capture_thread.join(1)
        self.stop_capture()
        if self._pipeline is not None:
            self._pipeline.set_state(Gst.State.NULL)
        self._opened = False
