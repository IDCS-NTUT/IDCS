"""Build and run the shared metadata-aware DeepStream pipeline on the Jetson.

Examples:
    python -m jetson.deepstream.verify_pipeline /path/to/input.mp4 --paced
    python -m jetson.deepstream.verify_pipeline /path/to/input.mp4 --paced --nvsort
    python -m jetson.deepstream.verify_pipeline --live-argus --duration-s 15
    python -m jetson.deepstream.verify_pipeline --live-argus --duration-s 15 \\
        --gpu-osd --return-h264

The generic YOLO26 COCO engine is only valid for DeepStream parser and
throughput verification. This module is shared by the passive production
launcher and the verification CLI. It has no controller or gimbal dependency
and never emits a control command.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import os
import threading
import time
import uuid
from collections import Counter
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from common.perception import NormalizedBoxV2, PerceptionTrackV2, RoiStateV2, TrackAssessmentV2
from common.rtp_identity import parse_rtp_identity
from common.shutdown import install_signal_handlers
from common import ui_style as ui_theme
from common.ui_style import HudLayout
from jetson.deepstream.argus_sensor_meta import ArgusSensorMetaReader, SensorFrameIndex
from jetson.deepstream.async_target_selection import AsyncDeepStreamTargetSelector
from jetson.deepstream.coasting_filter import CoastingPublicationFilter
from jetson.deepstream.metadata_adapter import (
    FrameTiming, MissedFrameCounter, ObjectObservationV2, object_meta_to_observation_v2,
    unique_track_observations,
    TrackIdStitcher, perception_snapshot_from_metadata, pts_ns_to_ms,
)
from jetson.deepstream.snapshot_transport import SnapshotTransport
from common.uplink_rtp import uplink_receiver_head


REPO_ROOT = Path(__file__).resolve().parents[2]
NVINFER_CONFIG = REPO_ROOT / "configs/deepstream/nvinfer_yolo26n_960.txt"
DS_ROOT = Path("/opt/nvidia/deepstream/deepstream")
# nvtracker profiles. NvSORT associates detections by motion and overlap only;
# NvDCF adds a per-target visual correlation filter that keeps tracking when
# the detector misses (the repo copy is tuned for this system).
TRACKER_CONFIGS = {
    "nvsort": DS_ROOT / "samples/configs/deepstream-app/config_tracker_NvSORT.yml",
    "nvdcf": REPO_ROOT / "configs/deepstream/tracker_nvdcf.yml",
}
# Tracker processing resolution. NvDCF's visual features need pixels on small
# targets; NvSORT only uses boxes.
TRACKER_RESOLUTION = {"nvsort": (640, 384), "nvdcf": (960, 544)}


@dataclass(frozen=True)
class ShadowTrackPolicy:
    """Which of NvDCF's held-back (shadow) estimates we publish, and for how long.

    ``max_age_frames`` bounds consecutive frames without a detector match (our
    counter); NvDCF's own ``age`` field is the target's total age.
    """

    min_confidence: float
    max_age_frames: int


UNTRACKED_OBJECT_ID = (1 << 64) - 1
_INVALID_PTS_NS = (1 << 63) - 1


def _valid_pts_ns(value: int) -> int | None:
    """Return a usable PTS or ``None`` for GStreamer CLOCK_TIME_NONE."""

    value = int(value)
    return value if 0 <= value < _INVALID_PTS_NS else None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    position = (len(sorted_values) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction


@dataclass
class StageClock:
    """Correlate ordered single-stream replay stages using same-host clocks.

    ``nvstreammux`` may rewrite buffer PTS, so PTS cannot safely connect a
    decoder buffer to the metadata buffer. Decode -> input remains FIFO for
    this single source/batch size one. After mux, input -> metadata uses PTS
    so a missing metadata callback cannot shift every later timing sample.
    This is timing correlation only, never verified source/return identity.
    """

    decoded_at_s: deque[float] = field(default_factory=lambda: deque(maxlen=128))
    infer_input_at_s: deque[tuple[int | None, float | None, float]] = field(
        default_factory=lambda: deque(maxlen=128))
    input_lock: Any = field(default_factory=threading.Lock, repr=False)
    decoded_buffers: int = 0
    infer_input_buffers: int = 0
    metadata_buffers: int = 0
    matched_infer_inputs: int = 0
    discarded_infer_inputs: int = 0

    def record_decode(self, now_s: float) -> None:
        self.decoded_buffers += 1
        self.decoded_at_s.append(now_s)

    def record_infer_input(self, now_s: float, *, pts_ns: int | None = None) -> None:
        with self.input_lock:
            self.infer_input_buffers += 1
            decoded_at_s = self.decoded_at_s.popleft() if self.decoded_at_s else None
            if len(self.infer_input_at_s) == self.infer_input_at_s.maxlen:
                self.discarded_infer_inputs += 1
            self.infer_input_at_s.append((pts_ns, decoded_at_s, now_s))

    def consume(self, infer_output_at_s: float, *, pts_ns: int | None = None
                ) -> tuple[float | None, float | None, float]:
        """Return decode→infer-input, infer, and infer-input timestamps in ms."""

        self.metadata_buffers += 1
        with self.input_lock:
            if not self.infer_input_at_s:
                return None, None, infer_output_at_s * 1000.0
            if pts_ns is not None:
                match = next((i for i, entry in enumerate(self.infer_input_at_s)
                              if entry[0] == pts_ns), None)
                if match is None and self.infer_input_at_s[0][0] is not None:
                    return None, None, infer_output_at_s * 1000.0
                for _ in range(match or 0):
                    self.infer_input_at_s.popleft()
                    self.discarded_infer_inputs += 1
            _, decoded_at_s, infer_input_at_s = self.infer_input_at_s.popleft()
        decode_to_infer_input_ms = (
            None if decoded_at_s is None or infer_input_at_s is None else (infer_input_at_s - decoded_at_s) * 1000.0
        )
        infer_ms = None if infer_input_at_s is None else (infer_output_at_s - infer_input_at_s) * 1000.0
        if infer_input_at_s is not None:
            self.matched_infer_inputs += 1
        rx_ts_ms = (infer_input_at_s or infer_output_at_s) * 1000.0
        return decode_to_infer_input_ms, infer_ms, rx_ts_ms

    def report(self) -> dict[str, int]:
        return {
            "decoded_buffers": self.decoded_buffers,
            "infer_input_buffers": self.infer_input_buffers,
            "metadata_buffers": self.metadata_buffers,
            "matched_infer_inputs": self.matched_infer_inputs,
            "unmatched_infer_inputs": max(self.metadata_buffers - self.matched_infer_inputs, 0),
            "unmatched_decoded_buffers": len(self.decoded_at_s),
            "discarded_infer_inputs": self.discarded_infer_inputs,
            "correlation": "post_mux_pts_with_fifo_fallback",
        }


@dataclass
class VerificationStats:
    tracker_session: str = field(default_factory=lambda: uuid.uuid4().hex)
    tracking_enabled: bool = True
    started_at_s: float = field(default_factory=time.monotonic)
    frames: int = 0
    frames_with_objects: int = 0
    objects: int = 0
    class_counts: Counter[int] = field(default_factory=Counter)
    tracker_ids: set[int] = field(default_factory=set)
    # Objects the tracker carried without a detector match (NvDCF visual tracking).
    tracker_only_objects: int = 0
    missed_frames: MissedFrameCounter = field(default_factory=MissedFrameCounter)
    publication_filter: CoastingPublicationFilter = field(default_factory=CoastingPublicationFilter)
    # When set, NvDCF's shadow estimates that pass it are published (tracker-only).
    shadow_policy: "ShadowTrackPolicy | None" = None
    shadow_tracks_published: int = 0
    # Local camera: sensor frame number and start-of-frame time per buffer PTS.
    sensor_frames: SensorFrameIndex | None = None
    stitcher: "TrackIdStitcher | None" = None
    sensor_stamped_snapshots: int = 0
    # Detector output per frame number, captured before the tracker.
    raw_detections: dict[int, list[ObjectObservationV2]] = field(default_factory=dict)
    # Detector-output time per frame number: splits the inference stage into
    # YOLO (input -> detector output) and tracker (detector -> tracker output).
    detector_output_at_s: dict[int, float] = field(default_factory=dict)
    detector_ms_total: float = 0.0
    tracker_ms_total: float = 0.0
    split_frames: int = 0
    first_pts_ns: int | None = None
    last_pts_ns: int | None = None
    first_frame_at_s: float | None = None
    last_frame_at_s: float | None = None
    decode_to_infer_input_ms: list[float] = field(default_factory=list)
    infer_stage_ms: list[float] = field(default_factory=list)
    encoded_buffers: int = 0
    return_frames: int = 0
    ready_file: Path | None = None
    _ready_written: bool = False
    health_file: Path | None = None
    _last_health_write_s: float = 0.0
    live_settings: Any = None
    roi: Any = None
    roi_pipeline: Any = None
    roi_idle_state: Any = None
    latest_source_frame: Any = None
    resident_ingest: Any = None
    video_trace: Any = None  # Optional resident-only, bounded read-only pad receipts.
    frame_trace: Any = None  # Explicit opt-in JSONL timing capture.

    def current_pipeline_fps(self) -> float:
        return self.frames / max(time.monotonic() - self.started_at_s, 1e-9)

    def record_frame(
        self,
        frame_meta: Any,
        *,
        decode_to_infer_input_ms: float | None,
        infer_stage_ms: float | None,
    ) -> None:
        now_s = time.monotonic()
        self.frames += 1
        self.first_frame_at_s = now_s if self.first_frame_at_s is None else self.first_frame_at_s
        if (self.frames == 1 or now_s - self._last_health_write_s >= 1.0) and self.ready_file is not None:
            try:
                self.ready_file.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.ready_file.with_suffix(self.ready_file.suffix + ".tmp")
                temporary.write_text(json.dumps({"frames": self.frames, "ready_at_monotonic_s": self.first_frame_at_s,
                    **({} if self.live_settings is None else self.live_settings.status())}) + "\n", encoding="utf-8")
                temporary.replace(self.ready_file)
                self._ready_written = True
            except OSError as exc:
                print(f"[deepstream.verify] unable to write readiness file: {exc}", flush=True)
        if self.health_file is not None and (self.frames == 1 or now_s - self._last_health_write_s >= 1.0):
            try:
                self.health_file.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.health_file.with_suffix(self.health_file.suffix + ".tmp")
                elapsed_s = max(now_s - self.started_at_s, 1e-9)
                temporary.write_text(json.dumps({
                    "frames": self.frames,
                    "last_frame_monotonic_s": now_s,
                    "pipeline_fps": round(self.current_pipeline_fps(), 3),
                    "return_frames": self.return_frames,
                    "return_fps": round(self.return_frames / elapsed_s, 3),
                    "stage_timing_ms_latest": {
                        "decode_to_infer_input": decode_to_infer_input_ms,
                        "infer_and_metadata": infer_stage_ms,
                    },
                    **({} if self.roi is None else self.roi.status()),
                    **({} if self.live_settings is None else self.live_settings.status()),
                }) + "\n", encoding="utf-8")
                temporary.replace(self.health_file)
                self._last_health_write_s = now_s
            except OSError as exc:
                print(f"[deepstream.verify] unable to write health file: {exc}", flush=True)
        self.last_frame_at_s = now_s
        pts = _valid_pts_ns(frame_meta.buf_pts)
        if pts is not None:
            self.first_pts_ns = pts if self.first_pts_ns is None else self.first_pts_ns
            self.last_pts_ns = pts
        if decode_to_infer_input_ms is not None:
            self.decode_to_infer_input_ms.append(decode_to_infer_input_ms)
        if infer_stage_ms is not None:
            self.infer_stage_ms.append(infer_stage_ms)
        if self.frames == 1 or self.frames % 300 == 0:
            elapsed_s = max(time.monotonic() - self.started_at_s, 1e-9)
            print(
                f"[deepstream.verify] frames={self.frames} "
                f"wall_fps={self.frames / elapsed_s:.2f} "
                f"return_fps={self.return_frames / elapsed_s:.2f} "
                f"count_scope={'admitted_runtime_metadata' if self.resident_ingest is not None else 'metadata_frames'} "
                "rate_scope=process_lifetime_including_idle",
                flush=True,
            )

    def report(
        self,
        *,
        tracker_enabled: bool,
        stage_clock: StageClock,
        gpu_osd_enabled: bool,
        h264_return_enabled: bool,
    ) -> dict[str, Any]:
        elapsed_s = max(time.monotonic() - self.started_at_s, 1e-9)
        steady_wall_elapsed_s = None
        if self.first_frame_at_s is not None and self.last_frame_at_s is not None:
            steady_wall_elapsed_s = max(self.last_frame_at_s - self.first_frame_at_s, 0.0)
        source_elapsed_s = None
        if self.first_pts_ns is not None and self.last_pts_ns is not None:
            source_elapsed_s = max((self.last_pts_ns - self.first_pts_ns) / 1e9, 0.0)
        return {
            "frames": self.frames,
            "wall_elapsed_s": round(elapsed_s, 3),
            "pipeline_fps": round(self.frames / elapsed_s, 3),
            "steady_wall_elapsed_s": (
                None if steady_wall_elapsed_s is None else round(steady_wall_elapsed_s, 3)
            ),
            "steady_pipeline_fps": (
                None
                if not steady_wall_elapsed_s
                else round((self.frames - 1) / steady_wall_elapsed_s, 3)
            ),
            "source_elapsed_s": None if source_elapsed_s is None else round(source_elapsed_s, 3),
            "source_fps": (
                None
                if not source_elapsed_s
                else round((self.frames - 1) / source_elapsed_s, 3)
            ),
            "frames_with_objects": self.frames_with_objects,
            "objects": self.objects,
            "class_counts": dict(sorted(self.class_counts.items())),
            "tracker_enabled": tracker_enabled,
            "gpu_osd_enabled": gpu_osd_enabled,
            "h264_return_enabled": h264_return_enabled,
            # This is intentionally counted after h264parse, where frame metadata
            # is no longer available.  It proves that the GPU OSD/encoder tail
            # actually produced encoded access units rather than merely accepting
            # upstream DeepStream metadata.
            "encoded_h264_buffers": self.encoded_buffers,
            "return_frames": self.return_frames,
            "return_fps": round(self.return_frames / elapsed_s, 3),
            "unique_tracker_ids": len(self.tracker_ids),
            "tracker_only_objects": self.tracker_only_objects,
            "mean_detector_stage_ms": (round(self.detector_ms_total / self.split_frames, 3)
                                       if self.split_frames else None),
            "mean_tracker_stage_ms": (round(self.tracker_ms_total / self.split_frames, 3)
                                      if self.split_frames else None),
            "shadow_tracks_published": self.shadow_tracks_published,
            "id_stitching": (None if self.stitcher is None else {
                "stitched": self.stitcher.stitched,
                "duplicates_dropped": self.stitcher.duplicates_dropped,
            }),
            "argus_sensor_frames": (None if self.sensor_frames is None else {
                "recorded": self.sensor_frames.recorded,
                "missing": self.sensor_frames.missing,
                "stamped_snapshots": self.sensor_stamped_snapshots,
            }),
            "stage_timing_ms": {
                "decode_to_infer_input_samples": len(self.decode_to_infer_input_ms),
                "decode_to_infer_input_p50": _rounded_percentile(self.decode_to_infer_input_ms, 0.50),
                "decode_to_infer_input_p95": _rounded_percentile(self.decode_to_infer_input_ms, 0.95),
                "infer_and_metadata_samples": len(self.infer_stage_ms),
                "infer_and_metadata_p50": _rounded_percentile(self.infer_stage_ms, 0.50),
                "infer_and_metadata_p95": _rounded_percentile(self.infer_stage_ms, 0.95),
                "pts_match": stage_clock.report(),
            },
        }


def _rounded_percentile(values: list[float], percentile: float) -> float | None:
    result = _percentile(values, percentile)
    return None if result is None else round(result, 3)


def _require_bindings() -> tuple[Any, Any, Any]:
    try:
        import gi
        import pyds

        gi.require_version("Gst", "1.0")
        from gi.repository import GLib, Gst
    except Exception as exc:  # pragma: no cover - Jetson-only import boundary
        raise RuntimeError(
            "DeepStream Python bindings are unavailable; activate the Jetson project venv"
        ) from exc
    return Gst, GLib, pyds


def _attach_sim_playout(pipeline, gst, delay_ms):
    """Keep the optional historical pacer out of the zero-delay live profile."""
    if not delay_ms:
        return None
    from jetson.deepstream.sim_playout import SimPlayoutPacer
    pacer = SimPlayoutPacer(delay_ns=delay_ms * 1_000_000)
    pipeline.get_by_name('sim_queue').get_static_pad('src').add_probe(
        gst.PadProbeType.BUFFER, pacer.probe(gst))
    return pacer


def _return_rate_description(fps: int, *, file_replay: bool, resident: bool = False) -> str:
    if file_replay or resident:
        # Resident: buffers carry mux-arrival running time, so media-time
        # videorate saw post-switch catch-up bursts as dense media time and
        # dropped frames on both sides (study20: return input 80 ms -> encoded
        # 110-123 ms). The arrival gate (resync after a gap) selects for
        # even display delivery; newest-frame mode has no SIM playout wait.
        # A drop-only videorate cannot negotiate 60/1 from 60000/1001.
        # The existing arrival-time gate still bounds the return rate. Set
        # nominal encoder caps without duplicating pictures or rewriting PTS.
        return ('identity name=return_rate ! '
                f'capssetter name=return_caps caps="video/x-raw(memory:NVMM),framerate={fps}/1" replace=false ! ')
    return f'videorate name=return_rate drop-only=true max-rate={fps} ! '


def _pipeline_description(
    *,
    input_file: Path | None,
    live_argus: bool,
    rtp_input_port: int | None,
    argus_sensor_id: int,
    argus_sensor_mode: int,
    argus_width: int,
    argus_height: int,
    argus_fps: int,
    nvinfer_config: Path,
    paced: bool,
    tracker: str,
    gpu_osd: bool,
    return_h264: bool,
    return_udp_host: str | None,
    return_udp_port: int | None,
    return_h264_file: Path | None,
    return_width: int = 1280,
    return_mirror_hosts: Sequence[str] = (),
    tracker_config: Path | None = None,
    return_height: int = 720,
    return_fps: int = 60,
    return_bitrate_kbps: int = 8000,
    argus_flip_method: int = 0,
    argus_wb_mode: int = 1,
    return_iframe_interval: int = 1,
    return_vbv_bits: int = 0,
    return_feedback_port: int = 5003,
    return_sender_report_port: int = 5004,
    seamless_roi: bool = False,
    resident_sources: bool = False,
    resident_no_camera: bool = False,
    resident_sim_repeat_headers: bool = False,
    resident_sim_decoded_queue_buffers: int = 4,
    resident_newest_frame: bool = False,
    resident_return_register: bool = False,
    native_split_trace: bool = False,
    uplink_feedback_host: str | None = None,
) -> str:
    if input_file is not None and "'" in str(input_file):
        raise ValueError("input path cannot contain a single quote")
    if live_argus:
        source = (
            f"nvarguscamerasrc name=camera sensor_id={argus_sensor_id} sensor-mode={argus_sensor_mode} "
            f"wbmode={argus_wb_mode} ! "
            f"video/x-raw(memory:NVMM),width={argus_width},height={argus_height},"
            f"framerate={argus_fps}/1,format=NV12 ! "
            # Mounting orientation, corrected before inference so detections,
            # OSD and return video are upright (0 none, 2 rotate 180, 4
            # horizontal, 6 vertical). PTS is preserved, so the sensor-stamp
            # join on the camera pad is unaffected.
            + (f"nvvideoconvert name=camera_flip flip-method={argus_flip_method} ! "
               "video/x-raw(memory:NVMM),format=NV12 ! " if argus_flip_method else "")
            + "queue name=source_queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream ! mux.sink_0 "
        )
        mux = (
            f"nvstreammux name=mux batch-size=1 width={argus_width} height={argus_height} "
            "live-source=true batched-push-timeout=16666 ! "
        )
    elif rtp_input_port is not None:
        source = (
            uplink_receiver_head(rtp_input_port,feedback_host=uplink_feedback_host) + "h264parse ! "
            # disable-dpb: PC encoders send no B-frames; see resident_ingest.py (laptop VA stream).
            "nvv4l2decoder name=decoder enable-max-performance=1 disable-dpb=1 ! "
            "queue name=source_queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream ! mux.sink_0 "
        )
        mux = "nvstreammux name=mux batch-size=1 width=1280 height=720 live-source=true batched-push-timeout=16666 ! "
    else:
        assert input_file is not None
        pace = "identity sync=true !" if paced else ""
        source = (
            f"filesrc location={input_file} ! qtdemux name=demux "
            # Never drop compressed access units: losing an H.264 reference frame can
            # prevent the hardware decoder from producing any output for the replay.
            "demux.video_0 ! queue max-size-buffers=2 ! h264parse ! "
            f"nvv4l2decoder name=decoder enable-max-performance=1 ! {pace}"
            "queue name=source_queue max-size-buffers=2 ! mux.sink_0 "
        )
        mux = "nvstreammux name=mux batch-size=1 width=1280 height=720 live-source=false batched-push-timeout=16666 ! "
    if resident_sources:
        if rtp_input_port is None or input_file is not None or (not resident_no_camera and not live_argus):
            raise ValueError('resident sources require RTP and, unless disabled, camera')
        from jetson.deepstream.resident_ingest import resident_source_description
        source=resident_source_description(source if live_argus else None,width=argus_width,height=argus_height,
                                           port=rtp_input_port,camera_enabled=not resident_no_camera,
                                           sim_repeat_headers=resident_sim_repeat_headers,
                                           sim_decoded_queue_buffers=resident_sim_decoded_queue_buffers,
                                           newest_frame=resident_newest_frame,uplink_feedback_host=uplink_feedback_host)
        if resident_newest_frame:
            # Pools hold surfaces still owned by downstream native work; they
            # are not FIFO storage. Leave room to replace the one waiting batch.
            mux=mux.replace('batched-push-timeout=16666','buffer-pool-size=8 batched-push-timeout=16666')
    tracker_element = ""
    if tracker != "none":
        tracker_element = (
            ('! identity name=tracker_input silent=true ' if native_split_trace else '') +
            ("! queue name=latest_tracker max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream "
             if live_argus or rtp_input_port is not None else "") +
            f"! nvtracker name=tracker "
            f"ll-lib-file={DS_ROOT}/lib/libnvds_nvmultiobjecttracker.so "
            f"ll-config-file={tracker_config or TRACKER_CONFIGS[tracker]} "
            f"tracker-width={TRACKER_RESOLUTION[tracker][0]} tracker-height={TRACKER_RESOLUTION[tracker][1]} "
            + ('tracking-id-reset-mode=1 ' if resident_sources else '')
        )
    # GPU-mode nvdsosd renders correctly on RGBA NVMM surfaces.  Feeding the
    # tracker's NV12 surface directly can leave partial glyph/rectangle writes
    # behind as the overlay moves, which appears as UI smearing after encode.
    osd = (
        "! nvvideoconvert name=osd_rgba_convert ! "
        "video/x-raw(memory:NVMM),format=RGBA ! "
        "nvdsosd name=osd process-mode=1 "
        if gpu_osd
        else ""
    )
    if return_h264:
        encoded_sink = "fakesink name=sink sync=false"
        if return_h264_file is not None:
            encoded_sink = f"filesink name=encoded_file location={return_h264_file.resolve()} sync=false"
        if return_udp_host is not None or resident_return_register:
            assert return_udp_port is not None
            from common.return_rtp import sender_tail
            hosts=tuple(return_mirror_hosts) if resident_return_register else (return_udp_host,*return_mirror_hosts)
            encoded_sink = sender_tail(hosts,return_udp_port,allow_empty=resident_return_register,
                pay_name='rtp_pay',feedback_port=return_feedback_port,
                sender_report_port=return_sender_report_port)
        rate = _return_rate_description(return_fps,file_replay=not live_argus and rtp_input_port is None,
            resident=resident_sources)
        tail = (
            f"{osd}! "
            + ("queue name=return_raw max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream ! "
               if live_argus or rtp_input_port is not None else "")
            + "nvvideoconvert ! "
            f"video/x-raw(memory:NVMM),format=NV12,width={return_width},height={return_height} ! "
            f"{rate}"
            f"video/x-raw(memory:NVMM),format=NV12,width={return_width},height={return_height},"
            f"framerate={return_fps}/1 ! queue leaky=downstream max-size-buffers=1 ! "
            f"nvv4l2h264enc name=encoder maxperf-enable=1 control-rate=1 bitrate={return_bitrate_kbps * 1000} "
            f"iframeinterval={return_iframe_interval} idrinterval={return_iframe_interval} "
            + (f"vbv-size={return_vbv_bits} " if return_vbv_bits else "")
            + "num-B-Frames=0 num-Ref-Frames=1 "
            "insert-sps-pps=true insert-aud=true insert-vui=true copy-timestamp=true preset-level=1 ! "
            f"h264parse name=h264parse config-interval=-1 ! {encoded_sink}"
        )
    else:
        tail = f"{osd}! fakesink name=sink sync=false"
    roi_handoff=("! queue name=roi_owner max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream "
                 if seamless_roi else "")
    if input_file is not None:
        # Offline replay preserves every admitted frame, including ROI output.
        roi_handoff=("! queue name=roi_owner max-size-buffers=2 max-size-bytes=0 max-size-time=0 "
                     if seamless_roi else "")
    return (
        source
        + mux
        + ('queue name=latest_infer max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream ! '
           if (live_argus or rtp_input_port is not None) else '')
        + f"nvinfer name=primary config-file-path={nvinfer_config.resolve()} {tracker_element}"
        # Publication cannot make NvDCF wait. Surviving frames remain ordered;
        # retired-source GPU work is fenced separately at native entry.
        + ("! queue name=control_owner max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream "
           if (live_argus or rtp_input_port is not None) else "")
        + roi_handoff
        + tail
    )


def _load_nvinfer_labels(nvinfer_config: Path) -> dict[int, str]:
    """Read the optional ``labelfile-path`` from a DeepStream nvinfer profile."""
    try:
        profile_lines = nvinfer_config.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    label_path = None
    for line in profile_lines:
        key, separator, value = line.partition("=")
        if separator and key.strip().lower() == "labelfile-path":
            label_path = Path(value.strip())
            if not label_path.is_absolute():
                label_path = nvinfer_config.parent / label_path
            break
    if label_path is None:
        return {}
    try:
        return {index: label.strip() for index, label in enumerate(label_path.read_text(encoding="utf-8").splitlines()) if label.strip()}
    except OSError:
        return {}


def _iterate_meta(pyds: Any, list_meta: Any, cast: Any):
    while list_meta is not None:
        try:
            value = cast(list_meta.data)
        except StopIteration:
            return
        yield value
        try:
            list_meta = list_meta.next
        except StopIteration:
            return


def _stage_probe(pad: Any, info: Any, user_data: tuple[Any, StageClock, str]):
    gst, stage_clock, stage, *traces = user_data
    buffer = info.get_buffer()
    if buffer is None:
        return gst.PadProbeReturn.OK
    now_s = time.monotonic()
    if traces and traces[0] is not None:
        traces[0].mark(stage,time.monotonic_ns(),int(buffer.pts))
    if stage == "decode":
        stage_clock.record_decode(now_s)
    elif stage == "infer_input":
        stage_clock.record_infer_input(now_s, pts_ns=_valid_pts_ns(buffer.pts))
    else:  # Defensive: probes are internal and their stage must stay explicit.
        raise RuntimeError(f"unsupported stage probe: {stage}")
    return gst.PadProbeReturn.OK


def _argus_sensor_probe(pad: Any, info: Any,
                        user_data: tuple[Any, ArgusSensorMetaReader, SensorFrameIndex]):
    gst, reader, index, *diagnostics = user_data
    buffer = info.get_buffer()
    if buffer is not None:
        trace = diagnostics[0] if diagnostics else None
        if trace is not None:
            from jetson.deepstream.split_trace import production_callback_scope
            with production_callback_scope(trace, 'camera_metadata', _valid_pts_ns(buffer.pts)):
                index.record(_valid_pts_ns(buffer.pts), reader.read(buffer))
        else:
            index.record(_valid_pts_ns(buffer.pts), reader.read(buffer))
    return gst.PadProbeReturn.OK


def _rtp_identity_probe(pad: Any, info: Any, user_data: tuple[Any, SnapshotTransport]):
    gst, transport = user_data
    from common.gst_buffer_probe import probe_buffers
    for buffer in probe_buffers(info,buffer_flag=gst.PadProbeType.BUFFER,
                                buffer_list_flag=gst.PadProbeType.BUFFER_LIST):
        try:packet = parse_rtp_identity(buffer.extract_dup(0,12))
        except ValueError:continue
        pts_ns = _valid_pts_ns(buffer.pts)
        if packet.marker and pts_ns is not None:
            transport.push_rtp_marker(decoded_pts_ns=pts_ns, key=packet.key)
    return gst.PadProbeReturn.OK



# NVDS_TRACKER_SHADOW_LIST_META (nvdsmeta.h); pyds exposes the data classes
# but not this enum member.
_SHADOW_LIST_META_TYPE = 19


def _shadow_observations(pyds: Any, batch_meta: Any, frame_meta: Any,
                         policy: ShadowTrackPolicy) -> list[ObjectObservationV2]:
    """NvDCF's own estimate, this frame, for each target it tracks in shadow mode."""
    width, height = int(frame_meta.source_frame_width), int(frame_meta.source_frame_height)
    frame_num = int(frame_meta.frame_num)
    found: list[ObjectObservationV2] = []
    for user_meta in _iterate_meta(pyds, batch_meta.batch_user_meta_list, pyds.NvDsUserMeta.cast):
        if int(user_meta.base_meta.meta_type) != _SHADOW_LIST_META_TYPE:
            continue
        batch = pyds.NvDsTargetMiscDataBatch.cast(user_meta.user_meta_data)
        for stream in pyds.NvDsTargetMiscDataBatch.list(batch):
            for target in pyds.NvDsTargetMiscDataStream.list(stream):
                for entry in pyds.NvDsTargetMiscDataObject.list(target):
                    if int(entry.frameNum) != frame_num:
                        continue
                    if float(entry.confidence) < policy.min_confidence:
                        continue
                    box = entry.tBbox
                    left = min(max(float(box.left), 0.0), width)
                    top = min(max(float(box.top), 0.0), height)
                    right = min(max(float(box.left) + float(box.width), 0.0), width)
                    bottom = min(max(float(box.top) + float(box.height), 0.0), height)
                    if right <= left or bottom <= top:
                        continue
                    found.append(ObjectObservationV2(
                        box=NormalizedBoxV2(x=left / width, y=top / height,
                                            w=(right - left) / width, h=(bottom - top) / height),
                        class_id=str(int(target.classId)), confidence=min(max(float(entry.confidence), 0.0), 1.0),
                        track_id=int(target.uniqueId), detector_matched=False,
                    ))
    return unique_track_observations(found)


def _detector_probe(pad: Any, info: Any, user_data: tuple[Any, "VerificationStats"]):
    stats = user_data[1]
    trace = getattr(stats, 'lock_trace', None) if getattr(stats, 'split_trace', False) is True else None
    if trace is None:
        return _detector_probe_impl(pad, info, user_data)
    from jetson.deepstream.split_trace import production_callback_scope
    buffer = info.get_buffer()
    with production_callback_scope(trace, 'detector_metadata',
            None if buffer is None else _valid_pts_ns(buffer.pts)):
        return _detector_probe_impl(pad, info, user_data)


def _detector_probe_impl(pad: Any, info: Any, user_data: tuple[Any, "VerificationStats"]):
    """Record the detector's objects per frame before the tracker rewrites them."""
    _gst, stats = user_data
    pyds = sys.modules["pyds"]
    buffer = info.get_buffer()
    if buffer is None:
        return _gst.PadProbeReturn.OK
    if stats.frame_trace is not None:
        stats.frame_trace.mark('nvinfer_src',time.monotonic_ns(),_valid_pts_ns(buffer.pts))
    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(buffer))
    if batch_meta is None:
        return _gst.PadProbeReturn.OK
    for frame_meta in _iterate_meta(pyds, batch_meta.frame_meta_list, pyds.NvDsFrameMeta.cast):
        width, height = int(frame_meta.source_frame_width), int(frame_meta.source_frame_height)
        if width <= 0 or height <= 0:
            continue
        observations = []
        for object_meta in _iterate_meta(pyds, frame_meta.obj_meta_list, pyds.NvDsObjectMeta.cast):
            observation = object_meta_to_observation_v2(object_meta, img_w=width, img_h=height)
            if observation is not None:
                observations.append(observation)
        if getattr(stats,'roi',None) is not None:
            # Primary output normally consists only of untracked detections.
            # A tracked ID here exposes recycled metadata before NvDCF runs.
            stats.roi.counts['detector_pretracked_objects'] += sum(
                observation.track_id is not None for observation in observations)
        stats.raw_detections[int(frame_meta.frame_num)] = observations
        if not (getattr(stats.video_trace, "native", False) is True):
            stats.detector_output_at_s[int(frame_meta.frame_num)] = time.monotonic()
        while len(stats.raw_detections) > 64:  # bounded if the tracker side stalls
            del stats.raw_detections[next(iter(stats.raw_detections))]
        while len(stats.detector_output_at_s) > 64:
            del stats.detector_output_at_s[next(iter(stats.detector_output_at_s))]
    return _gst.PadProbeReturn.OK


def _metadata_probe(
    pad: Any,
    info: Any,
    user_data: tuple[
        Any,
        VerificationStats,
        StageClock,
        SnapshotTransport | None,
        bool,
        AsyncDeepStreamTargetSelector | None,
        Mapping[int, str],
    ],
    *, control_before_display=False,
):
    stats=user_data[1]
    owner=getattr(stats,'resident_ingest',None)
    if owner is None:return _metadata_probe_impl(pad,info,user_data,control_before_display=control_before_display)
    # Old tracker callbacks must remain able to retire during a native reset.
    # Never wait on the metadata mutex while source application is pending.
    if owner.session.applying or owner.session.fault:return user_data[0].PadProbeReturn.OK
    if getattr(stats, 'split_trace', False):
        buffer = info.get_buffer()
        pts_ns = None if buffer is None else _valid_pts_ns(buffer.pts)
        from jetson.deepstream.split_trace import metadata_scope
        with metadata_scope(owner, 'metadata_probe', pts_ns=pts_ns):
            if owner.session.applying or owner.session.fault:return user_data[0].PadProbeReturn.OK
            return _metadata_probe_impl(pad,info,user_data,control_before_display=control_before_display)
    with owner.metadata_lock:
        if owner.session.applying or owner.session.fault:return user_data[0].PadProbeReturn.OK
        return _metadata_probe_impl(pad,info,user_data,control_before_display=control_before_display)


def _metadata_probe_impl(pad,info,user_data,*,control_before_display=False):
    _gst, stats, stage_clock, snapshot_transport, gpu_osd_enabled, target_selector, class_labels = user_data
    pyds = sys.modules["pyds"]
    buffer = info.get_buffer()
    if buffer is None:
        return _gst.PadProbeReturn.OK
    trace=getattr(stats,'frame_trace',None)
    if trace is not None:trace.mark('nvtracker_src',time.monotonic_ns(),_valid_pts_ns(buffer.pts))
    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(buffer))
    if batch_meta is None:
        return _gst.PadProbeReturn.OK
    for frame_meta in _iterate_meta(pyds, batch_meta.frame_meta_list, pyds.NvDsFrameMeta.cast):
        if trace is not None:trace.mark('metadata_entry',time.monotonic_ns(),_valid_pts_ns(buffer.pts))
        if stats.live_settings is not None:
            stats.live_settings.tick(engaged=False)
        infer_output_at_s = time.monotonic()
        pts_ns = _valid_pts_ns(frame_meta.buf_pts)
        resident=getattr(stats,'resident_ingest',None)
        stamp=None if resident is None else resident.stamp(pts_ns)
        if resident is not None and stamp is None:continue
        if (getattr(stage_clock, "native", False) is True):
            decode_to_infer_input_ms, infer_stage_ms, rx_ts_ms = stage_clock.consume_buffer(
                buffer, pts_ns=_valid_pts_ns(buffer.pts))
            if rx_ts_ms is None:
                rx_ts_ms = infer_output_at_s * 1000.0
        else:
            decode_to_infer_input_ms, infer_stage_ms, rx_ts_ms = stage_clock.consume(
                infer_output_at_s, pts_ns=_valid_pts_ns(buffer.pts))
        detector_at_s = stats.detector_output_at_s.pop(int(frame_meta.frame_num), None)
        tracker_stage_ms = None
        if (getattr(stage_clock, "native", False) is True):
            primary_ms, tracker_stage_ms = stage_clock.last_components
            if primary_ms is not None and tracker_stage_ms is not None:
                stats.detector_ms_total += primary_ms
                stats.tracker_ms_total += tracker_stage_ms
                stats.split_frames += 1
        elif detector_at_s is not None and infer_stage_ms is not None:
            tracker_stage_ms = max(0.0, (infer_output_at_s - detector_at_s) * 1000.0)
            stats.tracker_ms_total += tracker_stage_ms
            stats.detector_ms_total += max(0.0, infer_stage_ms - tracker_stage_ms)
            stats.split_frames += 1
        stats.record_frame(
            frame_meta,
            decode_to_infer_input_ms=decode_to_infer_input_ms,
            infer_stage_ms=infer_stage_ms,
        )
        object_metas = list(_iterate_meta(pyds, frame_meta.obj_meta_list, pyds.NvDsObjectMeta.cast))
        for object_meta in object_metas:
            stats.objects += 1
            stats.tracker_only_objects += float(object_meta.confidence) < 0.0
            stats.class_counts[int(object_meta.class_id)] += 1
            object_id = int(object_meta.object_id)
            if object_id != UNTRACKED_OBJECT_ID:
                stats.tracker_ids.add(object_id)
        if object_metas:
            stats.frames_with_objects += 1
        if snapshot_transport is not None:
            snapshot_transport.drain_headers()
        if snapshot_transport is not None or target_selector is not None:
            image_width = int(frame_meta.source_frame_width)
            image_height = int(frame_meta.source_frame_height)
            if image_width <= 0 or image_height <= 0:
                raise RuntimeError("DeepStream frame metadata has invalid source dimensions")
            requires_headers=(snapshot_transport is not None and snapshot_transport.requires_headers
                and (stamp is None or stamp.source=='sim'))
            header = (
                (stamp.header if stamp is not None else snapshot_transport.next_header(decoded_pts_ns=pts_ns))
                if requires_headers else None
            )
            if requires_headers and header is None:
                if (stats.roi_pipeline is not None and stats.roi_pipeline.active
                        and not hasattr(stats.roi_pipeline,'process_frame')):
                    stats.roi.process(None, buffer)
                if gpu_osd_enabled:
                    _decorate_osd_metadata(pyds, batch_meta, frame_meta, object_metas, class_labels=class_labels, pipeline_fps=stats.current_pipeline_fps(), accepted_tracks=())
                continue
            sensor = (stats.sensor_frames.pop(pts_ns)
                      if not requires_headers and stats.sensor_frames is not None else None)
            if sensor is not None:
                # Local camera: the sensor's own frame number and start-of-frame
                # time, read from this buffer, on this host's monotonic clock.
                stats.sensor_stamped_snapshots += 1
                timing = FrameTiming(
                    frame_id=sensor.frame_number,
                    src_ts_ms=sensor.start_ns // 1_000_000,
                    rx_ts_ms=round(rx_ts_ms),
                    infer_ts_ms=round(infer_output_at_s * 1000.0),
                    img_w=image_width,
                    img_h=image_height,
                    source_clock_domain="jetson_monotonic",
                    observation_clock_domain="jetson_monotonic",
                    src_ts_ns=sensor.start_ns,
                    source_identity_verified=True,
                )
            else:
                timing = FrameTiming(
                    frame_id=(header.frame_id if header is not None else int(frame_meta.frame_num) + 1),
                    src_ts_ms=(header.src_ts_ms if header is not None else pts_ns_to_ms(0 if pts_ns is None else pts_ns)),
                    rx_ts_ms=round(rx_ts_ms),
                    infer_ts_ms=round(infer_output_at_s * 1000.0),
                    img_w=image_width,
                    img_h=image_height,
                    source_clock_domain=(
                        "pc_monotonic" if header is not None else "gstreamer_pts_relative"
                    ),
                    observation_clock_domain="jetson_monotonic",
                    src_ts_ns=(header.source_time_ns if header is not None else None),
                    source_identity_verified=(header.source_identity_verified if header is not None else None),
                )
            roi_skipped = (not control_before_display and stats.roi_pipeline is not None and stats.roi_pipeline.active
                           and stats.roi_pipeline.metadata_skipped)
            shadow = [
                o for o in (_shadow_observations(pyds, batch_meta, frame_meta, stats.shadow_policy)
                            if stats.shadow_policy is not None and not roi_skipped else [])
                if stats.missed_frames.missed(o.track_id) < stats.shadow_policy.max_age_frames
            ]
            stats.shadow_tracks_published += len(shadow)
            snapshot = perception_snapshot_from_metadata(
                timing, [] if roi_skipped else object_metas,
                MissedFrameCounter() if roi_skipped else stats.missed_frames,
                raw_detections=stats.raw_detections.pop(int(frame_meta.frame_num), None),
                shadow_tracks=shadow,
                # The same gate for NvDCF's own tracker-only objects.
                coast_min_confidence=(stats.shadow_policy.min_confidence
                                      if stats.shadow_policy is not None else 0.0),
                coast_max_frames=(stats.shadow_policy.max_age_frames
                                  if stats.shadow_policy is not None else None),
                stitcher=None if roi_skipped else stats.stitcher,
                publication_filter=None if roi_skipped else stats.publication_filter,
            )
            snapshot = snapshot.model_copy(update={"frame": snapshot.frame.model_copy(
                update={"tracker_session": stats.tracker_session}), "roi_state": stats.roi_idle_state})
            if resident is not None and not resident.admit(stamp,snapshot.frame):continue
            # Ordinary metadata owns source freshness in both graph variants.
            # The ROI control timer samples this without an idle frame callback.
            stats.latest_source_frame = (snapshot.frame, infer_output_at_s)
            roi_result = None
            if not control_before_display and stats.roi_pipeline is not None and stats.roi_pipeline.active:
                stats.roi_pipeline.record_frame(frame_meta, snapshot.frame)
                if hasattr(stats.roi_pipeline, 'process_frame'):
                    roi_result = stats.roi_pipeline.process_frame(snapshot.frame, buffer, pts_ns)
                else:
                    roi_result = stats.roi.process(snapshot.frame, buffer, decoded_pts_ns=pts_ns)
                if roi_skipped:
                    snapshot = stats.roi.snapshot(snapshot.frame, roi_result)
            if target_selector is not None and not roi_skipped:
                if trace is not None:trace.mark('selection_entry',time.monotonic_ns(),_valid_pts_ns(buffer.pts))
                snapshot = target_selector.submit_and_apply_snapshot(snapshot)
                if trace is not None:trace.mark('selection_exit',time.monotonic_ns(),_valid_pts_ns(buffer.pts))
            if stats.roi_pipeline is not None and stats.roi_pipeline.active:
                snapshot = snapshot.model_copy(update={"roi_state": RoiStateV2(
                    capable=stats.roi.capable, owns_selection=(roi_skipped and
                        (stats.roi.processing_mode == 'roi' or stats.roi.owns_selection)
                        and stats.roi.abort_reason is None),
                    request_id=None if stats.roi.active is None else stats.roi.active.request_id)})
            target_track_id = (
                snapshot.selection.track_id if snapshot.selection is not None else None
            )
            target_assessment = next(
                (
                    assessment
                    for assessment in snapshot.assessments
                    if assessment.track_id == target_track_id
                ),
                None,
            )
            if control_before_display:
                pass  # Display metadata is decorated on this buffer at osd.sink.
            elif gpu_osd_enabled and roi_skipped:
                from jetson.visual_lock.live_trial import decorate
                decorate(pyds, batch_meta, frame_meta, roi_result, snapshot.frame.frame_id,
                         stats.current_pipeline_fps(), source=stats.roi.source,
                         managed_mode=stats.roi.source + "_visual_lock", labels=False)
            elif gpu_osd_enabled:
                _decorate_osd_metadata(
                    pyds,
                    batch_meta,
                    frame_meta,
                    object_metas,
                    target_track_id=target_track_id,
                    class_labels=class_labels,
                    target_assessment=target_assessment,
                    assessments=snapshot.assessments,
                    frame_id=snapshot.frame.frame_id,
                    infer_stage_ms=infer_stage_ms,
                    tracker_stage_ms=tracker_stage_ms,
                    pipeline_fps=stats.current_pipeline_fps(),
                    shadow_boxes=shadow,
                    stable_id=stats.stitcher.stable_id if stats.stitcher is not None else None,
                    accepted_tracks=snapshot.tracks if stats.tracking_enabled else None,
                )
            if snapshot_transport is not None:
                if roi_skipped and hasattr(stats.roi_pipeline, 'publication'):
                    completed = stats.roi_pipeline.publication()
                    if completed is not None:
                        snapshot = completed
                    elif stats.roi.owns_selection:
                        # No fabricated current-frame result or rejuvenated
                        # stale geometry while asynchronous native work runs.
                        continue
                if stats.live_settings is not None:
                    snapshot = snapshot.model_copy(update={
                        "config_digest": stats.live_settings.bundle.digest,
                        "selection_config_digest": (None if target_selector is None else
                            target_selector.report().get("selection_config_digest"))})
                if resident is not None:
                    envelope=resident.complete(snapshot)
                    if envelope is None:continue
                    snapshot_transport.publish_runtime(envelope)
                    snapshot=envelope.snapshot
                snapshot_transport.publish(snapshot)
                if control_before_display:
                    stats.roi_pipeline.cache_yolo_display((int(buffer.pts),int(frame_meta.frame_num)),snapshot,
                        infer_stage_ms=infer_stage_ms,tracker_stage_ms=tracker_stage_ms,
                        shadow=shadow,stable_ids={} if stats.stitcher is None else {
                            int(obj.object_id):stats.stitcher.stable_id(int(obj.object_id))
                            for obj in object_metas})
                lock_trace=getattr(stats,'lock_trace',None)
                if lock_trace is not None:
                    lock_trace.event('control_publish',time.monotonic_ns(),pts_ns=int(buffer.pts),
                        frame_id=snapshot.frame.frame_id,tracker_session=snapshot.frame.tracker_session,
                        source_time_ns=snapshot.frame.source_time_ns,
                        source_clock_domain=snapshot.frame.source_clock_domain,
                        observed_time_ns=snapshot.frame.observed_time_ns,
                        before_display=control_before_display)
                if trace is not None:
                    trace.mark('metadata_exit',time.monotonic_ns(),_valid_pts_ns(buffer.pts))
                    trace.finish(pts_ns=_valid_pts_ns(buffer.pts),frame_id=snapshot.frame.frame_id,
                        counts={'detections':len(snapshot.detections),'tracks':len(snapshot.tracks),
                                'coasting_tracks':sum(t.missed_frames>0 for t in snapshot.tracks),
                                'published_tracks':len(snapshot.tracks)},timestamp_ns=time.monotonic_ns())
        elif gpu_osd_enabled:
            _decorate_osd_metadata(pyds, batch_meta, frame_meta, object_metas, class_labels=class_labels, pipeline_fps=stats.current_pipeline_fps())
    return _gst.PadProbeReturn.OK


def _set_rgba(color: Any, red: float, green: float, blue: float, alpha: float = 1.0) -> None:
    """Set a PyDS color parameter without allocating CPU video surfaces."""

    color.set(float(red), float(green), float(blue), float(alpha))


def _decorate_osd_metadata(
    pyds: Any,
    batch_meta: Any,
    frame_meta: Any,
    object_metas: list[Any],
    *,
    target_track_id: int | None = None,
    class_labels: Mapping[int, str] | None = None,
    target_assessment: TrackAssessmentV2 | None = None,
    assessments: Sequence[TrackAssessmentV2] = (),
    frame_id: int | None = None,
    infer_stage_ms: float | None = None,
    tracker_stage_ms: float | None = None,
    pipeline_fps: float | None = None,
    shadow_boxes: Sequence[ObjectObservationV2] = (),
    stable_id: Callable[[int], int] | None = None,
    accepted_tracks: Sequence[PerceptionTrackV2] | None = None,
) -> None:
    """Attach only GPU-renderable OSD metadata to an NVMM DeepStream frame.

    This deliberately renders neutral detector/tracker state, rather than the
    legacy controller, laser, or predicted-aim overlays.  Those values do not
    exist in this isolated, control-disabled verifier.  ``nvdsosd`` consumes
    the attached metadata on the GPU; no OpenCV frame copy or BGR appsrc is
    introduced here.

    Published (stitched) IDs match selection internally, never in operator
    labels. The selected target keeps its TGT label across re-identification.
    """

    layout = HudLayout(int(frame_meta.source_frame_width),int(frame_meta.source_frame_height))
    occupied = []

    def published_id(tracker_id: int) -> int:
        if stable_id is None or tracker_id == UNTRACKED_OBJECT_ID:
            return tracker_id
        return stable_id(tracker_id)

    for object_meta in object_metas:
        rect = object_meta.rect_params
        if accepted_tracks is not None:
            # Raw NvDCF objects may have been coast-gated or deduplicated.
            # Never let native OSD resurrect them beside accepted V2 geometry.
            rect.border_width = 0
            rect.has_bg_color = 0
            object_meta.text_params.display_text = ''
            object_meta.text_params.set_bg_clr = 0
            continue
        rect.border_width = ui_theme.pixel_size(3,layout.height)
        tracker_id = published_id(int(object_meta.object_id))
        selected = target_track_id is not None and tracker_id == int(target_track_id)
        # Negative detector confidence: carried by the tracker alone this frame.
        tracker_only = float(object_meta.confidence) < 0.0
        _set_rgba(rect.border_color,*ui_theme.unit_rgb(ui_theme.track_rgb(selected=selected,coasting=tracker_only)))
        text = object_meta.text_params
        class_id = int(object_meta.class_id)
        label = (class_labels or {}).get(class_id, f"class={class_id}")
        _style_osd_label(text,layout,rect,_compact_track_label(label,
            None if tracker_id == UNTRACKED_OBJECT_ID else tracker_id,
            float(object_meta.confidence),coasting=tracker_only,selected=selected,
            assessment=target_assessment),occupied)

    if accepted_tracks is not None:
        _draw_accepted_tracks(pyds, batch_meta, frame_meta, accepted_tracks,
            target_track_id=target_track_id, class_labels=class_labels,
            target_assessment=target_assessment,assessments=assessments)
        shadow_boxes = ()  # Already represented (or rejected) by V2.
    if not shadow_boxes:
        return  # Engineering inference/fps remain in health/report, not video.
    display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
    if display_meta is None:
        return
    # NvDCF shadow estimates we publish are not objects in the frame's object
    # list; draw them (amber, dashed-looking thin border) so they are visible.
    # They carry the same label as tracked objects; no inference status banner.
    width, height = int(frame_meta.source_frame_width), int(frame_meta.source_frame_height)
    shadow_boxes = list(shadow_boxes)[:8]
    display_meta.num_rects = len(shadow_boxes)
    display_meta.num_labels = len(shadow_boxes)
    for index, observation in enumerate(shadow_boxes):
        box = observation.box
        track_id = published_id(observation.track_id) if observation.track_id is not None else None
        selected = target_track_id is not None and track_id == int(target_track_id)
        rect = display_meta.rect_params[index]
        rect.left, rect.top = box.x * width, box.y * height
        rect.width, rect.height = box.w * width, box.h * height
        rect.border_width = ui_theme.pixel_size(3 if selected else 2,height)
        _set_rgba(rect.border_color,*ui_theme.unit_rgb(ui_theme.track_rgb(selected=selected,coasting=True)))
        rect.has_bg_color = 0
        try:
            class_label = (class_labels or {}).get(int(observation.class_id), observation.class_id)
        except ValueError:
            class_label = observation.class_id
        text = display_meta.text_params[index]
        label = _compact_track_label(class_label,track_id,observation.confidence,
            coasting=True,selected=selected,assessment=target_assessment)
        _style_osd_label(text,layout,rect,label,occupied)
    pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)


def _draw_accepted_tracks(pyds, batch_meta, frame_meta, tracks, *, target_track_id,
                          class_labels, target_assessment, assessments=()):
    """One GPU box/label per accepted V2 track, with exact published geometry."""
    width, height = int(frame_meta.source_frame_width), int(frame_meta.source_frame_height)
    layout = HudLayout(width,height)
    occupied = []
    # NvDsDisplayMeta has16 rectangle/label slots. Allocate bounded chunks,
    # rather than silently dropping every target beyond an arbitrary first8.
    for offset in range(0, len(tracks), 16):
        display = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
        if display is None:
            return
        chunk = tracks[offset:offset+16]
        display.num_rects = display.num_labels = len(chunk)
        for index, track in enumerate(chunk):
            selected = target_track_id is not None and track.track_id == target_track_id
            coast = track.missed_frames > 0
            colour = ui_theme.unit_rgb(ui_theme.track_rgb(selected=selected,coasting=coast))
            rect = display.rect_params[index]
            rect.left, rect.top = track.box.x*width, track.box.y*height
            rect.width, rect.height = track.box.w*width, track.box.h*height
            rect.border_width, rect.has_bg_color = ui_theme.pixel_size(3,height), 0
            _set_rgba(rect.border_color, *colour)
            try:
                label = (class_labels or {}).get(int(track.class_id), track.class_id)
            except ValueError:
                label = track.class_id
            text = display.text_params[index]
            _style_osd_label(text,layout,rect,_compact_track_label(label,track.track_id,
                track.confidence,coasting=coast,selected=selected,
                assessment=target_assessment),occupied)
        pyds.nvds_add_display_meta_to_frame(frame_meta, display)
    if len(tracks) > 1:
        ranked = {a.track_id:a for a in assessments}
        if target_assessment is not None:
            ranked.setdefault(target_assessment.track_id,target_assessment)
        _draw_rank_badges(pyds,batch_meta,frame_meta,tracks,ranked)


def _draw_rank_badges(pyds,batch_meta,frame_meta,tracks,assessments):
    """Solid lower-right corner badges; separate bounded NvDsDisplayMeta slots."""
    width,height = int(frame_meta.source_frame_width),int(frame_meta.source_frame_height)
    badges = []
    for track in tracks:
        assessment = assessments.get(track.track_id)
        if assessment is None or assessment.engagement_rank is None:
            continue
        number = str(assessment.engagement_rank)
        box = track.box
        # Keep the badge inside accepted geometry and the frame; tiny boxes
        # cannot carry a readable number and must not grow an opaque panel.
        size = min(ui_theme.pixel_size(20,height),box.h*height,box.w*width/(.7*len(number)+.5))
        if size < 10:
            continue
        badge_w = size*(.7*len(number)+.5)
        x = max(0,min(width-badge_w,(box.x+box.w)*width-badge_w))
        y = max(0,min(height-size,(box.y+box.h)*height-size))
        # GPU OSD's small-font raster is at least about 9 pixels tall and has
        # a 6-pixel top inset. A tiny badge at the very top cannot contain it.
        font = max(6,int(size*.60))
        glyph_h = max(9,font)
        if y+size < 6+glyph_h:
            continue
        colour = {'benign':ui_theme.GREEN,'suspicious':ui_theme.AMBER,
                  'threatening':ui_theme.RED}.get(assessment.threat_level,ui_theme.DIM)
        badges.append((x,y,badge_w,size,number,colour))
    for offset in range(0,len(badges),16):
        display = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
        if display is None:
            return
        chunk = badges[offset:offset+16]
        display.num_rects = display.num_labels = len(chunk)
        for i,(x,y,w,h,number,colour) in enumerate(chunk):
            rect,text = display.rect_params[i],display.text_params[i]
            rect.left,rect.top,rect.width,rect.height = x,y,w,h
            # Native GPU OSD skips the fill when border_width is zero, although
            # it still draws the separate number. Qualified by the real-pixel
            # fixture, not the mock metadata renderer. Same-colour border makes
            # this one solid corner area rather than a second visible outline.
            rect.border_width,rect.has_bg_color = 1,1
            _set_rgba(rect.border_color,*ui_theme.unit_rgb(colour))
            _set_rgba(rect.bg_color,*ui_theme.unit_rgb(colour))
            text.display_text = number
            # Native GPU glyphs carry fixed pixel padding, not a proportional
            # inset. Account for it even at 360-high return sizes; simple
            # scaled positive offsets made the digit spill below/right of fill.
            font = max(6,int(h*.60))
            glyph_h = max(9,font)
            glyph_w = .60*glyph_h*len(number)
            text.x_offset = max(0,round(x+(w-glyph_w)/2-7))
            text.y_offset = max(0,round(y+(h-glyph_h)/2-6))
            text.font_params.font_name = ui_theme.FONT_FAMILY
            text.font_params.font_size = font
            _set_rgba(text.font_params.font_color,*ui_theme.unit_rgb(ui_theme.PANEL))
            text.set_bg_clr = 0
        pyds.nvds_add_display_meta_to_frame(frame_meta,display)


def _style_osd_label(text, layout, rect, label, occupied):
    label, placement = layout.target_label((rect.left,rect.top,rect.width,rect.height),label,occupied=occupied)
    occupied.append(placement)
    text.display_text = label
    text.x_offset,text.y_offset = round(placement.x),round(placement.y)
    text.font_params.font_name = ui_theme.FONT_FAMILY
    text.font_params.font_size = ui_theme.pixel_size(ui_theme.TARGET_TEXT_PX,layout.height)
    _set_rgba(text.font_params.font_color,*ui_theme.unit_rgb(ui_theme.WHITE))
    text.set_bg_clr = 1
    _set_rgba(text.text_bg_clr,*ui_theme.PANEL_RGBA)


def _compact_track_label(class_label, track_id, confidence, *, coasting, selected,
                         assessment=None):
    """Operator facts only; tracker IDs remain internal selection keys."""
    identity = str(class_label)
    prefix = 'TGT ' if selected else ''
    suffix = _target_osd_suffix(assessment) if selected else ''
    score = 'COAST' if coasting else f'{confidence:.2f}'
    return f'{prefix}{identity}{suffix} {score}'


def _target_osd_suffix(assessment: TrackAssessmentV2 | None) -> str:
    """Controller-independent target facts suitable for a compact GPU label."""
    if assessment is None:
        return ""
    details: list[str] = []
    if assessment.distance_m is not None:
        details.append(f"{assessment.distance_m:.0f} m")  # Display rounding only; estimate unchanged.
    return " " + " ".join(details) if details else ""


def _encoded_output_probe(pad: Any, info: Any, user_data: tuple[Any, VerificationStats]):
    gst, stats = user_data
    buffer=info.get_buffer()
    if buffer is not None:
        stats.encoded_buffers += 1
        if stats.video_trace is not None and not (getattr(stats.video_trace, "native", False) is True):
            stats.video_trace.mark('encoded_output',time.monotonic_ns(),int(buffer.pts))
        if stats.frame_trace is not None:stats.frame_trace.emit_stage('encoder_output',time.monotonic_ns(),_valid_pts_ns(buffer.pts))
    return gst.PadProbeReturn.OK


class ReturnRateGate:
    """Pass at most ``fps`` frames per second by arrival time.

    videorate's max-rate decides by buffer timestamps; with the HIL streamer's
    render-delayed timestamps it let every frame through (59 fps returned
    against a 30 fps setting, 2026-09-28). This gate uses the monotonic clock,
    keeping the long-run rate at ``fps`` with a quarter-period tolerance.
    """

    def __init__(self, fps: float, tolerance: float = 0.25) -> None:
        if fps <= 0:
            raise ValueError("return fps must be positive")
        if not 0 < tolerance < 1:
            raise ValueError("return gate tolerance must be a fraction of the period")
        self._period_s = 1.0 / float(fps)
        self._tolerance = float(tolerance)
        self._next_s: float | None = None

    def admit(self, now_s: float) -> bool:
        if self._next_s is not None and now_s < self._next_s - self._tolerance * self._period_s:
            return False
        # Schedule from the ideal slot; resync after a stall instead of bursting.
        base = now_s if self._next_s is None or now_s - self._next_s > self._period_s else self._next_s
        self._next_s = base + self._period_s
        return True


def _return_gate_probe(pad: Any, info: Any, user_data: tuple[Any, ReturnRateGate]):
    gst, gate, *traces = user_data
    buffer=info.get_buffer()
    if buffer is not None and traces and traces[0] is not None and not (getattr(traces[0], "native", False) is True):
        traces[0].mark('return_input',time.monotonic_ns(),int(buffer.pts))
    if buffer is None or gate is None or gate.admit(time.monotonic()):
        return gst.PadProbeReturn.OK
    return gst.PadProbeReturn.DROP


# Objects of finished runs, kept alive on purpose (see the end of run()).
_RETAINED: list[dict] = []


def _return_rate_probe(
    pad: Any,
    info: Any,
    user_data: tuple[Any, VerificationStats],
):
    gst, stats = user_data
    buffer=info.get_buffer()
    if buffer is not None:
        stats.return_frames += 1
        trace=getattr(stats,'video_trace',None)
        if trace is not None and not (getattr(trace, "native", False) is True):trace.mark('return_output',time.monotonic_ns(),int(buffer.pts))
        if stats.frame_trace is not None:stats.frame_trace.emit_stage('osd_return_output',time.monotonic_ns(),_valid_pts_ns(buffer.pts))
    return gst.PadProbeReturn.OK


def _attach_return_rate_probes(gst, pipeline, stats, *, fps, resident=False):
    """Arrival-time return selection (resident inputs use a wider tolerance)."""
    rate = pipeline.get_by_name('return_rate')
    if rate is None:
        raise RuntimeError('return video rate element is unavailable')
    sink = rate.get_static_pad('sink')
    if sink is None:
        raise RuntimeError('unable to attach the return-rate gate')
    sink.add_probe(gst.PadProbeType.BUFFER, _return_gate_probe,
                   (gst, ReturnRateGate(fps, 0.4) if resident else ReturnRateGate(fps),
                    getattr(stats,'video_trace',None)))
    src = rate.get_static_pad('src')
    if src is None:
        raise RuntimeError('unable to attach return-rate enforcement probe')
    src.add_probe(gst.PadProbeType.BUFFER, _return_rate_probe, (gst, stats))


def apply_roi_feature_clahe(clip: float, environ=None) -> None:
    """ROI corner detection contrast (deepstream.roi_feature_clahe_clip; bench 2026-11-26: CLAHE 2 started 8/35 grid
    seeds vs 3/35 on a textured scene, none lost, ~0.1 px drift, +1.8 ms per seed). The native tracker reads
    IDCS_VPI_FEATURE_CLAHE when each lock's backend is created in this process; the config value wins over a unit
    environment value so one key decides."""
    environ = os.environ if environ is None else environ
    environ["IDCS_VPI_FEATURE_CLAHE"] = f"{clip:g}"
    # stderr: stdout of a validating run is a JSON channel (the cutover reads it line by line; candidate57 activate
    # failed on this line on stdout, 2026-11-26).
    print(f"[deepstream.roi] feature CLAHE clip {clip:g}" + (" (off)" if clip == 0 else ""), file=sys.stderr, flush=True)


def run(argv: Sequence[str] | None = None, *, initial_bundle=None, validate_only=False) -> int | dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", help="H.264 MP4 replay source")
    parser.add_argument("--live-argus", action="store_true", help="use the local CSI/Argus camera instead of replay")
    parser.add_argument("--rtp-input-port", type=int, help="receive PC-compatible RTP/H.264 payload 96 on this UDP port")
    parser.add_argument("--duration-s", type=float, help="bounded live-camera duration in seconds")
    parser.add_argument("--argus-sensor-id", type=int, default=0)
    parser.add_argument("--argus-sensor-mode", type=int, default=4)
    parser.add_argument("--argus-width", type=int, default=1280)
    parser.add_argument("--argus-height", type=int, default=720)
    parser.add_argument("--argus-fps", type=int, default=60)
    parser.add_argument("--return-iframe-interval", type=int, default=1,
                        help="return video keyframe interval in frames (1 = every frame intra)")
    parser.add_argument("--return-vbv-bits", type=int, default=0,
                        help="return encoder VBV buffer in bits, caps one frame's burst (0 = encoder default)")
    parser.add_argument("--argus-capture-offset-ms", type=float, default=-23.5,
                        help="added to the Argus start-of-frame stamp: image content is older (measured 2026-11-23)")
    parser.add_argument("--argus-wb-mode", type=int, default=1, choices=range(0, 10),
                        help="nvarguscamerasrc white balance: 1 auto, 3 fluorescent, 5 daylight, ...")
    parser.add_argument("--argus-flip-method", type=int, default=0, choices=(0, 2, 4, 6),
                        help="correct the camera's mounting: 2 = upside down (rotate 180)")
    parser.add_argument(
        "--nvinfer-config",
        type=Path,
        default=NVINFER_CONFIG,
        help="DeepStream nvinfer config; defaults to the generic YOLO26n smoke profile",
    )
    parser.add_argument("--tracker", choices=sorted(TRACKER_CONFIGS) + ["none"], default="none",
                        help="nvtracker profile: nvsort (motion only) or nvdcf (visual correlation filter)")
    parser.add_argument("--nvsort", action="store_true", help="deprecated alias for --tracker nvsort")
    parser.add_argument("--shadow-min-confidence", type=float,
                        help="publish NvDCF shadow estimates at or above this tracker confidence")
    parser.add_argument("--shadow-max-age", type=int, default=30,
                        help="frames a shadow estimate may be published after the last detection")
    parser.add_argument("--id-stitch-max-gap", type=int,
                        help="keep one track id per target across tracker re-identification "
                             "(frames a lost track may be continued)")
    parser.add_argument("--tracker-config", type=Path,
                        help="low-level tracker config overriding the profile's (tuning experiments)")
    parser.add_argument("--paced", action="store_true", help="pace replay using source PTS")
    parser.add_argument(
        "--gpu-osd",
        action="store_true",
        help="attach detector/tracker display metadata and render it with GPU-mode nvdsosd",
    )
    parser.add_argument(
        "--return-h264",
        action="store_true",
        help="hardware-encode the post-OSD NVMM frame; defaults to a local fakesink",
    )
    parser.add_argument(
        "--return-udp-host",
        help="optional RTP/H.264 destination host; requires --return-h264 and --return-udp-port",
    )
    parser.add_argument(
        "--return-mirror-host",
        action="append",
        default=[],
        help="additional RTP/H.264 destination on the same port (repeatable); requires --return-udp-host",
    )
    parser.add_argument(
        "--return-udp-port",
        type=int,
        help="optional RTP/H.264 destination UDP port; requires --return-h264 and --return-udp-host",
    )
    parser.add_argument("--return-width", type=int, default=1280)
    parser.add_argument("--return-height", type=int, default=720)
    parser.add_argument("--return-fps", type=int, default=60)
    parser.add_argument('--return-feedback-port',type=int,default=5003)
    parser.add_argument('--return-sender-report-port',type=int,default=5004)
    parser.add_argument("--return-bitrate-kbps", type=int, default=8000)
    parser.add_argument("--return-h264-file", type=Path, help="write the post-OSD Annex-B H.264 stream for local visual inspection")
    parser.add_argument("--report", type=Path, help="write JSON report")
    parser.add_argument("--ready-file", type=Path, help="create after the first DeepStream metadata frame")
    parser.add_argument("--health-file", type=Path, help="refresh at most once per second while frames arrive")
    parser.add_argument("--seamless-roi", action="store_true")
    parser.add_argument("--roi-feature-clahe", type=float, default=None, metavar="CLIP",
                        help="CLAHE clip limit before ROI Harris corners (0 = off); sets IDCS_VPI_FEATURE_CLAHE")
    parser.add_argument("--roi-min-points", type=int, default=8, metavar="N",
                        help="corner support needed to seed and hold an ROI lock (deepstream.roi_min_points)")
    parser.add_argument("--roi-seed-box-scale", type=float, default=1.0, metavar="S",
                        help="grow the operator's ROI box about its centre before seeding (deepstream.roi_seed_box_scale)")
    parser.add_argument('--resident-sources',action='store_true',
        help='opt-in shared camera/RTP ingest; no service or physical lifecycle')
    parser.add_argument('--resident-no-camera',action='store_true',
        help='measurement-only resident SIM/RTP graph without the Argus branch')
    parser.add_argument('--resident-sim-repeat-headers', action='store_true',
        help='repeat cached SPS/PPS on SIM IDRs before native decoding')
    parser.add_argument('--uplink-feedback-host',default=None,help='PC RTP sender RTCP destination (port5001; SR port5005)')
    parser.add_argument('--resident-sim-decoded-queue-buffers',type=int,choices=range(1,5),default=4,
        help='legacy compatibility input; live decoded boundary is always depth1')
    parser.add_argument('--resident-sim-playout-delay-ms',type=int,choices=range(0,31),default=30,
        help='restart-only pre-inference SIM pacing experiment; default preserves30ms')
    parser.add_argument('--resident-yolo-latest', action='store_true',
        help='keep only the latest queued YOLO output; ROI remains ordered')
    parser.add_argument('--resident-newest-frame',action='store_true',
        help='one latest decoded batch before inference; synchronous control publication')
    parser.add_argument('--resident-return-register',action='store_true',
        help='PC return recipient registered on private RPC; static mirrors are preserved')
    parser.add_argument('--resident-owner-bind')
    parser.add_argument('--resident-mode-connect',help='private coordinator console-mode relay')
    parser.add_argument('--runtime-snapshot-bind')
    parser.add_argument('--runtime-snapshot-export',help='optional read-only resident perception PUB on LAN')
    parser.add_argument('--frame-trace-split', action='store_true', help='measurement: native stats, metadata mutex, decode startup')
    parser.add_argument('--frame-trace-path',type=Path,help='opt-in JSONL trace path')
    parser.add_argument('--frame-trace-max-frames',type=int,default=4096)
    parser.add_argument("--roi-build", type=Path, default=REPO_ROOT / "build/visual-lock")
    parser.add_argument("--roi-evidence-root", type=Path, default=Path("/var/lib/idcs/visual-lock/seamless"))
    parser.add_argument("--roi-bind", default="tcp://0.0.0.0:5596")
    parser.add_argument("--return-identity-bind", default="tcp://0.0.0.0:5595")
    parser.add_argument("--header-bind", help="optional ZMQ PULL bind endpoint for PC headers")
    parser.add_argument(
        "--verified-rtp-headers", action="store_true",
        help="require exact RTP SSRC/timestamp plus decoded PTS correlation",
    )
    parser.add_argument("--snapshot-result-bind", help="ZMQ PUB bind endpoint for PerceptionSnapshot V2 metadata")
    parser.add_argument(
        "--target-selection",
        action="store_true",
        help="run the trained, control-free swarm target selector on V2 metadata",
    )
    parser.add_argument(
        "--idcs-config",
        action="append",
        type=Path,
        default=[],
        help="IDCS YAML config for --target-selection; repeat in merge order",
    )
    parser.add_argument(
        "--operator-selection",
        default=None,
        help="SUB endpoint for the operator agent's lock and target classes (with --target-selection)",
    )
    args = parser.parse_args(argv)
    if not 0<=args.argus_sensor_id<=255:parser.error('--argus-sensor-id must be in 0..255')
    if not 4 <= args.roi_min_points <= 16:parser.error('--roi-min-points must be within 4..16')
    if not 1.0 <= args.roi_seed_box_scale <= 2.5:parser.error('--roi-seed-box-scale must be within 1..2.5')
    if args.roi_feature_clahe is not None:
        if not 0.0<=args.roi_feature_clahe<=40.0:parser.error('--roi-feature-clahe must be within 0..40')
        apply_roi_feature_clahe(args.roi_feature_clahe)
    if args.resident_return_register and (not args.resident_sources or not args.return_h264
            or args.return_udp_port is None):parser.error('return registration requires resident RTP return')
    if args.nvsort:
        if args.tracker not in ("none", "nvsort"):
            parser.error("--nvsort conflicts with --tracker")
        args.tracker = "nvsort"
    if not args.resident_sources and (args.resident_sim_decoded_queue_buffers!=4 or args.resident_sim_playout_delay_ms!=30):
        parser.error('SIM queue/playout overrides require --resident-sources')
    if args.resident_yolo_latest and not args.resident_sources:
        parser.error('--resident-yolo-latest requires --resident-sources')
    if args.resident_newest_frame and (not args.resident_sources or
            (args.resident_sim_decoded_queue_buffers,args.resident_sim_playout_delay_ms)!=(1,0)):
        parser.error('--resident-newest-frame requires resident decoded slot1/playout0')
    if args.resident_sources:
        if (args.rtp_input_port is None or args.input is not None or (not args.resident_no_camera and not args.live_argus)
                or not args.verified_rtp_headers or not args.resident_owner_bind
                or not args.runtime_snapshot_bind or not args.seamless_roi or args.tracker!='nvdcf'):
            parser.error('resident sources require RTP, verified headers, seamless ROI, NvDCF and private owner/runtime endpoints; camera is required unless --resident-no-camera')
        from common.runtime_ipc import loopback_endpoint
        loopback_endpoint(args.resident_owner_bind);loopback_endpoint(args.runtime_snapshot_bind)
        if args.resident_mode_connect:loopback_endpoint(args.resident_mode_connect)
        if args.runtime_snapshot_export:
            from common.runtime_ipc import tcp_endpoint
            tcp_endpoint(args.runtime_snapshot_export,bind=True)
    elif args.resident_owner_bind or args.runtime_snapshot_bind or args.resident_mode_connect or args.runtime_snapshot_export:
        parser.error('resident endpoints require --resident-sources')
    elif sum(value is not None for value in (args.input, args.rtp_input_port)) + int(args.live_argus) != 1:
        parser.error("select exactly one input: file, --live-argus, or --rtp-input-port")
    if args.input is not None and not args.input.is_file():
        parser.error(f"input does not exist: {args.input}")
    if args.duration_s is not None and (not args.live_argus or args.duration_s <= 0):
        if args.rtp_input_port is None or args.duration_s <= 0:
            parser.error("--duration-s must be positive and is only valid with a live input")
    if args.rtp_input_port is not None and not 1 <= args.rtp_input_port <= 65535:
        parser.error("--rtp-input-port must be between 1 and 65535")
    if args.return_h264 and not args.gpu_osd:
        parser.error("--return-h264 requires --gpu-osd so the encoded path exercises GPU OSD")
    if not args.resident_return_register and (args.return_udp_host is None) != (args.return_udp_port is None):
        parser.error("--return-udp-host and --return-udp-port must be supplied together")
    if args.return_udp_host is not None and not args.return_h264:
        parser.error("--return-udp-host/--return-udp-port require --return-h264")
    if args.return_udp_host is not None and not re.fullmatch(r"[A-Za-z0-9._:-]+", args.return_udp_host):
        parser.error("--return-udp-host must be a hostname, IPv4 address, or IPv6 address without brackets")
    if args.return_mirror_host and args.return_udp_host is None and not args.resident_return_register:
        parser.error("--return-mirror-host requires --return-udp-host")
    for mirror in args.return_mirror_host:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", mirror):
            parser.error("--return-mirror-host must be a hostname or IPv4 address")
    if args.return_udp_port is not None and not 1 <= args.return_udp_port <= 65535:
        parser.error("--return-udp-port must be between 1 and 65535")
    if args.return_h264_file is not None and not args.return_h264:
        parser.error("--return-h264-file requires --return-h264")
    if args.return_h264_file is not None and (args.return_udp_host is not None or args.resident_return_register):
        parser.error("--return-h264-file cannot be combined with RTP return output")
    if min(
        args.return_width,
        args.return_height,
        args.return_fps,
        args.return_bitrate_kbps,
    ) <= 0:
        parser.error("return width, height, fps, and bitrate must be positive")
    has_metadata_output = args.snapshot_result_bind is not None
    if args.header_bind is not None and not has_metadata_output:
        parser.error("--header-bind requires --snapshot-result-bind")
    if args.verified_rtp_headers and (
        args.rtp_input_port is None or args.header_bind is None or not has_metadata_output
    ):
        parser.error("--verified-rtp-headers requires RTP input, header bind, and snapshot output")
    if has_metadata_output and args.header_bind is None and not args.live_argus:
        parser.error("headerless metadata publication is supported only with --live-argus")
    if args.target_selection and not has_metadata_output:
        parser.error("--target-selection requires --snapshot-result-bind")
    if args.target_selection and not args.idcs_config:
        parser.error("--target-selection requires at least one --idcs-config")
    for config_path in args.idcs_config:
        if not config_path.is_file():
            parser.error(f"IDCS config does not exist: {config_path}")
    if not args.nvinfer_config.is_file():
        parser.error(f"nvinfer config does not exist: {args.nvinfer_config}")
    has_rtp_return=(args.return_udp_port is not None
        and (args.return_udp_host is not None or args.resident_return_register))
    if args.seamless_roi and (not has_rtp_return or not has_metadata_output
                             or (not args.live_argus and not args.verified_rtp_headers)):
        parser.error("--seamless-roi requires live exact identity, snapshot and RTP return output")
    if args.frame_trace_split and args.frame_trace_path is None:
        parser.error('--frame-trace-split requires --frame-trace-path')
    if validate_only:
        # Same argument contract as native startup, before fonts, GI/CUDA,
        # sockets, signal handlers, readiness files or any pipeline creation.
        return dict(validated=True,resident=args.resident_sources,seamless_roi=args.seamless_roi,
            registered_return=args.resident_return_register,rtp_return=has_rtp_return,native_opened=False)

    if args.frame_trace_split:
        from jetson.deepstream.split_trace import configure_native_trace
        configure_native_trace(args.frame_trace_path)
    if args.gpu_osd:
        from common.ui_fonts import configure_fonts
        configure_fonts()
    if args.resident_sources:
        # The installed NVIDIA codec plugin enables per-frame logging when ANY
        # of these variables is present, including the SDK's SILENT switch.
        # Component metadata does not require those codec/frame diagnostics.
        for flag in ("NVDS_ENABLE_LATENCY_MEASUREMENT",
                     "NVDS_LATENCY_MEASUREMENT_SILENT", "NVDS_ENABLE_LATENCY_PRINT"):
            os.environ.pop(flag, None)
        os.environ["NVDS_ENABLE_COMPONENT_LATENCY_MEASUREMENT"] = "1"
    Gst, GLib, pyds = _require_bindings()
    Gst.init(None)
    if args.resident_sources:
        from jetson.deepstream.native_timing import initialize_sdk_measurement
        initialize_sdk_measurement()
    if args.ready_file is not None:
        try:
            args.ready_file.unlink(missing_ok=True)
        except OSError as exc:
            raise RuntimeError(f"unable to clear readiness file {args.ready_file}: {exc}") from exc
    if args.health_file is not None:
        try:
            args.health_file.unlink(missing_ok=True)
        except OSError as exc:
            raise RuntimeError(f"unable to clear health file {args.health_file}: {exc}") from exc
    stats = VerificationStats(ready_file=args.ready_file, health_file=args.health_file,
                              tracking_enabled=args.tracker != 'none')
    stats.lock_trace = None
    if args.frame_trace_split:
        from jetson.deepstream.split_trace import LockTrace
        stats.lock_trace = LockTrace(args.frame_trace_path)
    elif args.frame_trace_path is not None:
        from jetson.deepstream.frame_trace import FrameTrace
        stats.frame_trace=FrameTrace(args.frame_trace_path,max_frames=args.frame_trace_max_frames)
    stats.split_trace = args.frame_trace_split
    if args.frame_trace_split:
        from jetson.deepstream.split_trace import calibrate
        calibrate(Gst, stats.lock_trace)
    if args.shadow_min_confidence is not None:
        if args.tracker != "nvdcf":
            raise SystemExit("--shadow-min-confidence requires --tracker nvdcf")
        stats.shadow_policy = ShadowTrackPolicy(args.shadow_min_confidence, args.shadow_max_age)
    if args.id_stitch_max_gap is not None:
        stats.stitcher = TrackIdStitcher(max_gap_frames=args.id_stitch_max_gap)
    if args.resident_sources:
        from jetson.deepstream.native_timing import NativeStageTiming
        stage_clock = NativeStageTiming()
        stats.video_trace = stage_clock
    else:
        stage_clock = StageClock()
    snapshot_transport: SnapshotTransport | None = None
    target_selector: AsyncDeepStreamTargetSelector | None = None
    try:
        pipeline = Gst.parse_launch(
            _pipeline_description(
                input_file=None if (args.live_argus or args.rtp_input_port is not None) else args.input.resolve(),
                live_argus=args.live_argus,
                rtp_input_port=args.rtp_input_port,
                argus_sensor_id=args.argus_sensor_id,
                argus_sensor_mode=args.argus_sensor_mode,
                argus_width=args.argus_width,
                argus_height=args.argus_height,
                argus_fps=args.argus_fps,
                argus_flip_method=args.argus_flip_method,
                argus_wb_mode=args.argus_wb_mode,
                return_iframe_interval=args.return_iframe_interval,
                return_vbv_bits=args.return_vbv_bits,
                nvinfer_config=args.nvinfer_config,
                paced=args.paced,
                tracker=args.tracker,
                tracker_config=args.tracker_config,
                gpu_osd=args.gpu_osd,
                return_h264=args.return_h264,
                return_udp_host=args.return_udp_host,
                resident_return_register=args.resident_return_register,
                return_mirror_hosts=tuple(args.return_mirror_host),
                return_udp_port=args.return_udp_port,
                return_h264_file=args.return_h264_file,
                return_width=args.return_width,
                return_height=args.return_height,
                return_fps=args.return_fps,
                return_bitrate_kbps=args.return_bitrate_kbps,
                return_feedback_port=args.return_feedback_port,
                return_sender_report_port=args.return_sender_report_port,
                seamless_roi=args.seamless_roi,
                resident_sources=args.resident_sources,
                resident_no_camera=args.resident_no_camera,
                resident_sim_repeat_headers=args.resident_sim_repeat_headers,
                resident_sim_decoded_queue_buffers=args.resident_sim_decoded_queue_buffers,
                uplink_feedback_host=args.uplink_feedback_host,
                resident_newest_frame=args.resident_newest_frame,
                native_split_trace=args.frame_trace_split,
            )
        )
    except Exception as exc:
        raise RuntimeError("unable to create DeepStream verification pipeline") from exc

    from common.raw_freshness import RawFreshness
    raw_return = pipeline.get_by_name('return_raw')
    return_freshness = (RawFreshness(Gst, raw_return.get_static_pad('sink'),
        pipeline.get_by_name('encoder').get_static_pad('sink'),
        period_ns=(Gst.SECOND + args.return_fps - 1)//args.return_fps)
        if args.return_h264 and raw_return is not None else None)
    from common.return_rtp import NvidiaKeyframeBridge
    return_recovery=NvidiaKeyframeBridge(pipeline.get_by_name('encoder')) if args.return_h264 else None
    metadata_source = (pipeline.get_by_name("control_owner") or
                       pipeline.get_by_name("tracker" if args.tracker != "none" else "primary"))
    if metadata_source is None:
        raise RuntimeError("metadata source element is unavailable")
    src_pad = metadata_source.get_static_pad("src")
    if src_pad is None:
        raise RuntimeError("metadata source pad is unavailable")
    if args.snapshot_result_bind:
        snapshot_transport = SnapshotTransport(
            header_bind=args.header_bind,
            snapshot_bind=args.snapshot_result_bind,
            verified_rtp_headers=args.verified_rtp_headers,
            runtime_bind=args.runtime_snapshot_bind,
            runtime_export=args.runtime_snapshot_export,
        )
    if args.verified_rtp_headers:
        depay = pipeline.get_by_name("rtp_depay")
        if depay is None or snapshot_transport is None:
            raise RuntimeError("verified RTP identity requires queued depayloader and snapshot transport")
        # Identical ordered RTP bytes/PTS after the native packet task boundary.
        # Python/GIL waits must not stall the jitterbuffer's timed drain.
        depay.get_static_pad("sink").add_probe(
            Gst.PadProbeType.BUFFER | Gst.PadProbeType.BUFFER_LIST,
            _rtp_identity_probe,
            (Gst, snapshot_transport),
        )
    if args.target_selection:
        target_selector = AsyncDeepStreamTargetSelector(args.idcs_config,
            operator_endpoint=args.operator_selection, initial_bundle=initial_bundle,
            enable_roi_pause=args.seamless_roi,frame_trace=stats.frame_trace)
        print("[deepstream.verify] latest-only target selection service enabled; control remains disabled", flush=True)
    if args.idcs_config:
        from common.live_config import LiveSettings, service_unit, digest
        from jetson.deepstream.live_settings import prepare_pipeline_settings, apply_pipeline_settings
        stats.live_settings = LiveSettings(args.idcs_config,
            unit=service_unit("jetson.deepstream.runtime", args.idcs_config),
            prepare=lambda values: prepare_pipeline_settings(target_selector, values,
                shadow_factory=ShadowTrackPolicy, stitch_factory=TrackIdStitcher),
            apply=lambda prepared: apply_pipeline_settings(stats, target_selector, prepared),
            hot_prefixes=("deepstream.shadow_tracks", "deepstream.id_stitching", "swarm_eval",
                          "threat_eval.zones", "camera.known_size_ranging.class_sizes_m", "laser"),
            initial_bundle=initial_bundle)
        stats.live_settings.subscribe()
        if target_selector is not None:
            stats.live_settings.extra_status = lambda: {
                "selection_config_digest": target_selector.report().get("selection_config_digest"),
                "pending_selection_config_digest": (None if
                    target_selector.report().get("selection_config_digest") == stats.live_settings.bundle.digest
                    else stats.live_settings.bundle.digest),
                "selection_config_error": target_selector.report().get("error"),
            }
    class_labels = _load_nvinfer_labels(args.nvinfer_config)
    if args.tracker != "none":
        primary_element = pipeline.get_by_name("primary")
        if primary_element is None or primary_element.get_static_pad("src") is None:
            raise RuntimeError("detector output pad is unavailable")
        primary_element.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, _detector_probe, (Gst, stats))
    metadata_data = (Gst, stats, stage_clock, snapshot_transport, args.gpu_osd, target_selector, class_labels)
    if args.resident_sources:
        from jetson.deepstream.source_switch import NativeSourceSwitch,NativeResetSender
        from jetson.deepstream.resident_ingest import ResidentIngestOwner
        # Register admission completion before the ROI route, which may chain
        # the buffer down the bypass and return DROP to subsequent mux probes.
        # In camera-off measurement mode the private, non-selectable idle pad
        # holds Standby liveness.  Only SIM is exposed to the owner.
        native_sources=('idle','sim') if args.resident_no_camera else ('camera','sim')
        available_sources=('sim',) if args.resident_no_camera else ('camera','sim')
        native=NativeSourceSwitch(pipeline,Gst,pyds,sources=native_sources,reset_sender=NativeResetSender(),
            batch_pad=pipeline.get_by_name('mux').get_static_pad('src'),fixed_sources=native_sources,
            header_source=snapshot_transport.next_header)
        for name in ('primary','tracker'):
            element=pipeline.get_by_name(name)
            if element is not None:native.observe_gpu_entry(element.get_static_pad('sink'))
        native.entry_fenced=True
        for element,stage in (('sim_parse','sim_parsed'),('decoder','sim_decoded')):
            native.observe_input_stage(stage,pipeline.get_by_name(element).get_static_pad('src'))
        stats.sim_playout = _attach_sim_playout(pipeline, Gst, args.resident_sim_playout_delay_ms)
        return_routes=None
        if args.resident_return_register:
            from common.runtime_return import ReturnRouteOwner
            from common.return_rtp import NativeReturnRoutes
            routes=NativeReturnRoutes(pipeline,static_hosts=tuple(args.return_mirror_host),
                rtp_port=args.return_udp_port,report_port=args.return_sender_report_port)
            return_routes=ReturnRouteOwner(routes.apply)
        from common.resident_hil import enabled
        stats.resident_ingest=ResidentIngestOwner(native,stats,selector=target_selector,return_routes=return_routes,
                                                   available_sources=available_sources,
                                                   real_capable=initial_bundle is not None and enabled(initial_bundle.data))
        from jetson.deepstream.source_branches import NativeSourceBranches
        stats.resident_ingest.branches=NativeSourceBranches(pipeline,Gst,on_fault=native.input_failed,sources=native_sources)
    if (getattr(stage_clock, "native", False) is True):
        stage_clock.attach(pipeline.get_by_name("mux").get_static_pad("src"), "roi_input")
    if args.seamless_roi:
        metadata_id = src_pad.add_probe(Gst.PadProbeType.BUFFER, _metadata_probe, metadata_data)
        def roi_fail(reason):
            print(f"[deepstream.runtime] {reason}; ROI workflow ended, YOLO remains available", flush=True)
        try:
            from jetson.deepstream.roi_runtime import RoiRuntime
            from jetson.deepstream.resident_roi import ResidentRoiPipeline
            source = "camera" if args.live_argus else "sim"
            stats.roi = RoiRuntime(source, stats.tracker_session, build=args.roi_build,
                                   evidence_root=args.roi_evidence_root / source,
                                   min_points=args.roi_min_points, seed_box_scale=args.roi_seed_box_scale)
            if not stats.roi.capable:
                roi_fail(stats.roi.error)
            stats.roi_pipeline = ResidentRoiPipeline(stats.roi, pipeline, Gst, GLib, pyds,
                identity_bind=args.return_identity_bind, seed_bind=args.roi_bind, fail=roi_fail,
                stage_clock=stage_clock, selector=target_selector, metadata_id=metadata_id,
                metadata_pad=src_pad, metadata_data=metadata_data,
                yolo_latest=args.resident_yolo_latest,control_before_display=args.resident_sources,
                newest_frame=args.resident_newest_frame)
        except Exception as exc:
            reason = f"ROI attach fault: {exc}"
            if stats.roi is not None:
                stats.roi.fault(reason)
            roi_fail(reason)
            stats.roi_idle_state = RoiStateV2(capable=False, owns_selection=False)
    else:
        src_pad.add_probe(Gst.PadProbeType.BUFFER, _metadata_probe, metadata_data)
    if args.resident_sources:
        if stats.roi_pipeline is None:raise RuntimeError('resident ROI attachment required')
        stats.roi_pipeline.configure_coordinator(args.resident_mode_connect)
        # Production return-rate gating intentionally drops frames; its encoder
        # cannot be an all-input completion ledger. The serialized tracker
        # reset and admission tokens fence async work independently of return fps.
        stats.resident_ingest.start(args.resident_owner_bind)
    if args.return_h264 and (getattr(stage_clock, "native", False) is True):
        stage_clock.attach(pipeline.get_by_name("return_rate").get_static_pad("sink"), "return_input")
        stage_clock.attach(pipeline.get_by_name("return_rate").get_static_pad("src"), "return_output")
        stage_clock.attach(pipeline.get_by_name("h264parse").get_static_pad("src"), "encoded_output")
    if args.return_h264:
        _attach_return_rate_probes(Gst, pipeline, stats, fps=args.return_fps,resident=args.resident_sources)
        h264parse = pipeline.get_by_name("h264parse")
        if h264parse is None:
            raise RuntimeError("H.264 return parser is unavailable")
        h264parse_src_pad = h264parse.get_static_pad("src")
        if h264parse_src_pad is None:
            raise RuntimeError("unable to attach encoded-output timing probe")
        h264parse_src_pad.add_probe(
            Gst.PadProbeType.BUFFER,
            _encoded_output_probe,
            (Gst, stats),
        )
    source_element = pipeline.get_by_name("camera" if args.live_argus else "decoder")
    if source_element is None:
        raise RuntimeError("camera/decoder source element is unavailable")
    source_src_pad = source_element.get_static_pad("src")
    primary = pipeline.get_by_name("primary")
    if primary is None:
        raise RuntimeError("primary nvinfer element is unavailable")
    primary_sink_pad = primary.get_static_pad("sink")
    if source_src_pad is None or primary_sink_pad is None:
        raise RuntimeError("unable to attach DeepStream stage timing probes")
    decode_pad=(pipeline.get_by_name('source_selector').get_static_pad('src')
                if args.resident_sources else source_src_pad)
    if not (getattr(stage_clock, "native", False) is True):
        decode_pad.add_probe(Gst.PadProbeType.BUFFER, _stage_probe, (Gst, stage_clock, "decode",stats.video_trace))
    if stats.frame_trace is not None:
        def trace_decoder(_pad,info):
            buffer=info.get_buffer()
            if buffer is not None:
                now_ns = time.monotonic_ns()
                pts_ns = _valid_pts_ns(buffer.pts)
                if args.resident_sources:
                    selector = pipeline.get_by_name('source_selector')
                    active = None if selector is None else selector.get_property('active-pad')
                    stats.frame_trace.mark_selector(
                        now_ns, pts_ns, None if active is None else active.get_name())
                else:
                    stats.frame_trace.mark('decoder_output',now_ns,pts_ns)
            return Gst.PadProbeReturn.OK
        decode_pad.add_probe(Gst.PadProbeType.BUFFER,trace_decoder)
    if args.live_argus:
        stats.sensor_frames = SensorFrameIndex()
        source_src_pad.add_probe(Gst.PadProbeType.BUFFER, _argus_sensor_probe,
                                 (Gst, ArgusSensorMetaReader(round(args.argus_capture_offset_ms * 1e6)),
                                  stats.sensor_frames, stats.lock_trace))
    if (getattr(stage_clock, "native", False) is True):
        for stage, pad in [("decode", decode_pad), ("infer_input", primary_sink_pad)]:
            stage_clock.attach(pad, stage)
    else:
        primary_sink_pad.add_probe(Gst.PadProbeType.BUFFER, _stage_probe, (Gst, stage_clock, "infer_input",stats.video_trace))
    if stats.frame_trace is not None:
        mux = pipeline.get_by_name('mux')
        mux_src_pad = None if mux is None else mux.get_static_pad('src')
        if mux_src_pad is None:
            raise RuntimeError("nvstreammux output pad is unavailable for frame trace")
        def trace_mux_output(_pad,info):
            buffer=info.get_buffer()
            if buffer is not None:
                stats.frame_trace.mark('nvstreammux_output',time.monotonic_ns(),_valid_pts_ns(buffer.pts))
            return Gst.PadProbeReturn.OK
        mux_src_pad.add_probe(Gst.PadProbeType.BUFFER,trace_mux_output)
        def trace_infer(_pad,info):
            buffer=info.get_buffer()
            if buffer is not None:stats.frame_trace.mark('nvinfer_sink',time.monotonic_ns(),_valid_pts_ns(buffer.pts))
            return Gst.PadProbeReturn.OK
        primary_sink_pad.add_probe(Gst.PadProbeType.BUFFER,trace_infer)

    loop = GLib.MainLoop()
    outcome = {"error": None}
    stop_event = install_signal_handlers()

    def on_bus_message(_bus: Any, message: Any, _unused: Any) -> bool:
        if (stats.resident_ingest is not None
                and stats.resident_ingest.branches.handle_message(message)):
            return True
        if message.type == Gst.MessageType.ERROR:
            error, debug = message.parse_error()
            outcome["error"] = f"{error}: {debug}"
            loop.quit()
        elif message.type == Gst.MessageType.EOS:
            loop.quit()
        return True

    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", on_bus_message, None)
    if args.frame_trace_split:
        from jetson.deepstream.split_trace import calibrate, guard_native_trace
        def trace_tick():
            if not guard_native_trace(Gst):
                return False
            calibrate(Gst, stats.lock_trace)
            return True
        GLib.timeout_add(1000, trace_tick)
    if args.duration_s is not None:
        GLib.timeout_add(int(args.duration_s * 1000), lambda: (loop.quit(), False)[1])
    # systemd and Ctrl+C must take the same orderly path as EOS: release
    # DeepStream resources, emit the final report, and remove health files.
    GLib.timeout_add(100, lambda: (loop.quit(), False)[1] if stop_event.is_set() else True)
    if args.resident_sources:
        # The resident graph and its model/config wrappers live until process
        # teardown. Exclude that startup heap from later cyclic-GC scans: a
        # measured gen-2 scan held Python streaming callbacks for 149.5 ms.
        # Automatic GC remains enabled for transient frame/control objects.
        import gc
        gc.collect(2)
        gc.freeze()
    pipeline.set_state(Gst.State.PLAYING)
    try:
        if stats.resident_ingest is not None:stats.resident_ingest.branches.start()
        loop.run()
    finally:
        try:
            # Each owner closes independently: a slow ingest RPC stop must not
            # leave the ROI pipeline open.
            for owner in (stats.resident_ingest,stats.roi_pipeline):
                if owner is None:continue
                try:owner.close()
                except Exception as exc:
                    outcome['error']=outcome.get('error') or f'resident/ROI teardown fault: {exc}'
                    if stats.roi is not None:stats.roi.fault(f'resident/ROI teardown fault: {exc}')
        finally:
            from jetson.deepstream.teardown import stop_pipeline
            branches = None if stats.resident_ingest is None else stats.resident_ingest.branches
            stop_pipeline(pipeline, Gst, branches)
        bus.remove_signal_watch()
        if snapshot_transport is not None:
            snapshot_transport.close()
        if target_selector is not None:
            target_selector.close()
        if stats.live_settings is not None:
            stats.live_settings.close()
        if stats.frame_trace is not None:
            stats.frame_trace.close()
        if args.frame_trace_split:
            stats.lock_trace.close()
            from jetson.deepstream.split_trace import close_native_trace
            close_native_trace()
        if args.ready_file is not None:
            try:
                args.ready_file.unlink(missing_ok=True)
            except OSError:
                pass
        if args.health_file is not None:
            try:
                args.health_file.unlink(missing_ok=True)
            except OSError:
                pass
        # Legacy verification callers retain their historical objects. The ROI
        # runtime always releases its resources and undergoes normal teardown.
        if not args.seamless_roi:
            _RETAINED.append(dict(locals()))

    if outcome["error"]:
        raise RuntimeError(f"DeepStream pipeline failed: {outcome['error']}")
    report = stats.report(
        tracker_enabled=args.tracker != "none",
        stage_clock=stage_clock,
        gpu_osd_enabled=args.gpu_osd,
        h264_return_enabled=args.return_h264,
    )
    report["source_mode"] = (
        f"argus_sensor_{args.argus_sensor_id}_mode_{args.argus_sensor_mode}_"
        f"{args.argus_width}x{args.argus_height}_{args.argus_fps}fps"
        if args.live_argus
        else f"rtp_h264_payload_96_udp_{args.rtp_input_port}"
        if args.rtp_input_port is not None
        else "file_replay"
    )
    report["return_output"] = (
        None
        if not args.return_h264
        else {
            "mode": ("registered_rtp_udp" if args.resident_return_register else
                "rtp_udp" if args.return_udp_host is not None else "encoded_fakesink"),
            "rtp_payload_type": 97 if args.return_udp_host is not None or args.resident_return_register else None,
            "host": args.return_udp_host,
            "mirror_hosts": list(args.return_mirror_host),
            "port": args.return_udp_port,
            "control_disabled": True,
        }
    )
    report["snapshot_transport"] = None if snapshot_transport is None else snapshot_transport.report()
    report['frame_trace']=(None if stats.frame_trace is None else dict(path=str(args.frame_trace_path),
        frames=stats.frame_trace.frames,dropped=stats.frame_trace.dropped,max_frames=args.frame_trace_max_frames))
    report['registered_return']=(None if stats.resident_ingest is None or stats.resident_ingest.return_routes is None
        else stats.resident_ingest.return_routes.status())
    report['return_recovery'] = None if return_recovery is None else return_recovery.stats()
    report["target_selection"] = None if target_selector is None else target_selector.report()
    report['resident_input_branches']=(None if stats.resident_ingest is None else stats.resident_ingest.branches.status())
    if stats.roi is not None:
        report["roi"] = dict(stats.roi.status(), roi_timing_samples=list(stats.roi.timings),
            timing_samples=list(stats.roi.pipeline_timings),
            return_identity=None if stats.roi_pipeline is None else dict(mapped=stats.roi_pipeline.mapper.mapped,
                                 withheld=stats.roi_pipeline.mapper.withheld,
                                 ambiguous=stats.roi_pipeline.mapper.ambiguous))
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    from jetson.deepstream import resident_ingest as _resident_ingest
    if _resident_ingest.restart_reason:
        # Orderly self-restart (SIM input wedged): non-zero exit -> systemd Restart=on-failure.
        raise RuntimeError("perception self-restart: " + _resident_ingest.restart_reason)
    # A pipeline that ends on its own without a frame is broken (camera or
    # stream never delivered); one stopped on request before any video
    # arrived (e.g. no PC stream yet) is a clean stop.
    if stats.frames == 0 and not stop_event.is_set():
        raise RuntimeError("pipeline completed without DeepStream frame metadata")
    if args.return_h264 and stats.encoded_buffers == 0:
        raise RuntimeError("H.264 return path completed without an encoded access unit")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
