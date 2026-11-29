"""Config-driven, control-free DeepStream video runtime."""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

from common.live_config import runtime_bundle
from common.config import (
    ConfigError,
    resolve_active_return_video_profile,
    resolve_config_paths,
)


@dataclass(frozen=True)
class RuntimeSettings:
    input_mode: str
    rtp_input_port: int | None
    nvinfer_config: Path
    header_bind: str
    snapshot_bind: str
    return_host: str | None
    return_port: int
    return_width: int
    return_height: int
    return_fps: int
    return_bitrate_kbps: int
    target_selection: bool
    argus_sensor_id: int = 0
    argus_sensor_mode: int = 4
    argus_width: int = 1280
    argus_height: int = 720
    argus_fps: int = 60
    tracker: str = "nvsort"
    tracker_config: Path | None = None
    shadow_min_confidence: float | None = None
    shadow_max_age: int = 30
    verified_rtp_headers: bool = False
    id_stitch_max_gap: int | None = None
    argus_flip_method: int = 0
    argus_wb_mode: int = 1
    return_iframe_interval: int = 1
    return_mirror_hosts: tuple[str, ...] = ()
    # The operator agent's lock / target-class PUB (net.zmq_operator_selection).
    operator_selection: str | None = None
    return_feedback_port: int = 5003
    return_sender_report_port: int = 5004
    seamless_roi: bool = False
    roi_bind: str = "tcp://0.0.0.0:5596"
    return_identity_bind: str = "tcp://0.0.0.0:5595"
    resident_owner_bind: str | None = None
    runtime_snapshot_bind: str | None = None
    resident_mode_connect: str | None = None
    runtime_snapshot_export: str | None = None
    resident_return_register: bool = False
    resident_camera_branch_enabled: bool = True
    return_vbv_bits: int = 0
    frame_trace_enabled: bool = False
    frame_trace_path: str = "/var/lib/idcs/frame-trace.jsonl"
    frame_trace_max_frames: int = 4096
    frame_trace_split: bool = False
    resident_sim_repeat_headers: bool = False
    resident_yolo_latest: bool = False
    resident_sim_decoded_queue_buffers: int = 4
    resident_sim_playout_delay_ms: int = 30
    resident_python_switch_interval_ms: float = 5.0
    resident_newest_frame: bool = False
    uplink_feedback_host: str | None = None
    # Image content precedes its Argus stamp (2026-11-23 measurement); see argus_sensor_meta.
    argus_capture_offset_ms: float = -23.5
    # CLAHE clip limit before ROI Harris corner detection (native IDCS_VPI_FEATURE_CLAHE); 0 = off.
    roi_feature_clahe_clip: float = 0.0
    roi_min_points: int = 8          # deepstream.roi_min_points (corner support to seed/hold a lock)
    roi_seed_box_scale: float = 1.0  # deepstream.roi_seed_box_scale (operator box grown about its centre)


TRACKERS = ("nvsort", "nvdcf")

_NVINFER_PATH_KEYS = frozenset({
    "custom-lib-path",
    "int8-calib-file",
    "labelfile-path",
    "model-engine-file",
    "model-file",
    "onnx-file",
    "proto-file",
})


def materialize_nvinfer_config(
    source: Path, *, base_dir: Path, output_dir: Path
) -> Path:
    """Create a transient nvinfer profile with checkout-relative paths resolved.

    TensorRT plans remain target-specific, but their configured paths must not
    bind the runtime to whichever checkout originally built them.  Keeping the
    source profiles relative also lets an isolated V2 worktree use its own
    labels and parser while sharing a separately managed engine artifact.
    """

    source = source.expanduser().resolve()
    base_dir = base_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / source.name
    rendered: list[str] = []
    for line in source.read_text(encoding="utf-8").splitlines(keepends=True):
        content = line.rstrip("\r\n")
        ending = line[len(content):]
        if "=" not in content or content.lstrip().startswith(("#", ";")):
            rendered.append(line)
            continue
        key, value = content.split("=", 1)
        if key.strip() not in _NVINFER_PATH_KEYS or not value.strip():
            rendered.append(line)
            continue
        path = Path(value.strip()).expanduser()
        if not path.is_absolute():
            path = (base_dir / path).resolve()
        rendered.append(f"{key}={path}{ending}")
    output.write_text("".join(rendered), encoding="utf-8")
    return output


def _port(endpoint: str, name: str) -> int:
    parsed = urlsplit(endpoint)
    if parsed.scheme != "tcp" or not parsed.hostname:
        raise ValueError(f"{name} must be a tcp://host:port endpoint")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"{name} has an invalid port") from exc
    if port is None or not 1 <= port <= 65535:
        raise ValueError(f"{name} must include a valid port")
    return port


def resolve_runtime_base_dir(primary_config: Path, *, cwd: Path) -> Path:
    """Resolve repository-relative runtime assets from the active config tree.

    Deployed overlays keep their primary file under ``<root>/configs``. Using
    the process working directory in that case can silently select a stale
    nvinfer profile from another checkout.
    """

    primary_config = primary_config.expanduser().resolve()
    if primary_config.parent.name == "configs":
        return primary_config.parent.parent
    return cwd.resolve()


def load_settings(config: Mapping[str, Any], *, base_dir: Path) -> RuntimeSettings:
    net, ds = config.get("net"), config.get("deepstream")
    if not isinstance(net, Mapping) or not isinstance(ds, Mapping):
        raise ValueError("configuration requires net and deepstream mappings")
    mode = str(ds.get("input_mode", "rtp")).lower()
    if mode not in {"rtp", "argus", "resident"}:
        raise ValueError("deepstream.input_mode must be 'rtp', 'argus' or 'resident'")
    tracker = str(ds.get("tracker", "nvsort")).lower()
    if tracker not in TRACKERS:
        raise ValueError(f"deepstream.tracker must be one of {TRACKERS}")
    shadow = ds.get("shadow_tracks") or {}
    shadow_min_confidence = None
    if shadow.get("enabled"):
        if tracker != "nvdcf":
            raise ValueError("deepstream.shadow_tracks requires deepstream.tracker: nvdcf")
        shadow_min_confidence = float(shadow.get("min_confidence", 0.2))
    tracker_config = None
    if ds.get("tracker_config"):
        tracker_config = Path(str(ds["tracker_config"]))
        if not tracker_config.is_absolute():
            tracker_config = base_dir / tracker_config
        if not tracker_config.is_file():
            raise ValueError(f"deepstream.tracker_config does not exist: {tracker_config}")
    path = Path(str(ds.get("nvinfer_config", "")))
    if not path.is_absolute():
        path = base_dir / path
    if not path.is_file():
        raise ValueError(f"DeepStream nvinfer config does not exist: {path}")
    dynamic_return=mode=='resident' and (ds.get('resident') or {}).get('return_register',False)
    if type(dynamic_return) is not bool:raise ValueError('resident return_register must be boolean')
    host = None if dynamic_return else str(net.get("return_ip") or "").strip()
    if not host and not dynamic_return:
        raise ValueError("net.return_ip is required")
    try:
        rtp_port, return_port = int(net["rtp_port"]), int(net["rtp_return_port"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("net RTP ports must be configured integers") from exc
    if not 1 <= rtp_port <= 65535 or not 1 <= return_port <= 65535:
        raise ValueError("net RTP ports must be valid")
    from common.return_rtp import validate_ports
    feedback_port=int(net.get('return_rtcp_feedback_port',5003))
    sender_report_port=int(net.get('return_rtcp_sender_report_port',5004))
    validate_ports(return_port,feedback_port,sender_report_port)
    if rtp_port==feedback_port:
        raise ValueError('return RTCP feedback must not share the input RTP port')
    return_video: Mapping[str, Any] = {
        "width": 1280,
        "height": 720,
        "fps": 60,
        "bitrate_kbps": 8000,
    }
    if isinstance(config.get("video"), Mapping):
        try:
            return_video, _ = resolve_active_return_video_profile(config)
        except ConfigError as exc:
            raise ValueError(str(exc)) from exc

    def positive_return(name: str) -> int:
        try:
            value = int(return_video[name])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"return video {name} must be a configured integer") from exc
        if value <= 0:
            raise ValueError(f"return video {name} must be positive")
        return value

    def positive(name: str, default: int) -> int:
        value = int(ds.get(name, default))
        if value <= 0:
            raise ValueError(f"deepstream.{name} must be positive")
        return value
    sensor_id = int(ds.get("argus_sensor_id", 0))
    if not 0<=sensor_id<=255:
        raise ValueError("deepstream.argus_sensor_id must be in 0..255")
    resident = ds.get('resident') or {}
    endpoints = (None,None,None)
    runtime_export=None
    if mode == 'resident':
        from common.runtime_ipc import loopback_endpoint
        if tracker!='nvdcf' or not ds.get('seamless_roi') or not ds.get('verified_rtp_headers'):
            raise ValueError('resident ingest requires NvDCF, seamless ROI and verified RTP headers')
        endpoints = tuple(loopback_endpoint(str(resident.get(key,''))) for key in
            ('owner_bind','snapshot_bind','mode_connect'))
        if resident.get('snapshot_export'):
            from common.runtime_ipc import tcp_endpoint
            runtime_export=tcp_endpoint(str(resident['snapshot_export']),bind=True)
        if len({_port(value,'resident endpoint') for value in endpoints}) != 3:
            raise ValueError('resident private endpoints must have distinct ports')
        if (positive('argus_width',1280),positive('argus_height',720))!=(1280,720):
            raise ValueError('resident ingest requires 1280x720 capture')
        camera_branch_enabled=resident.get('camera_branch_enabled',True)
        if type(camera_branch_enabled) is not bool:
            raise ValueError('deepstream.resident.camera_branch_enabled must be boolean')
        sim_repeat_headers=resident.get('sim_repeat_headers',False)
        if type(sim_repeat_headers) is not bool:
            raise ValueError('deepstream.resident.sim_repeat_headers must be boolean')
        decoded_queue_buffers=resident.get('sim_decoded_queue_buffers',4)
        if type(decoded_queue_buffers) not in (int,float) or not 1<=decoded_queue_buffers<=4 or int(decoded_queue_buffers)!=decoded_queue_buffers:
            raise ValueError('deepstream.resident.sim_decoded_queue_buffers must be an integer in1..4')
        decoded_queue_buffers=int(decoded_queue_buffers)
        playout_delay_ms=resident.get('sim_playout_delay_ms',30)
        if type(playout_delay_ms) not in (int,float) or not 0<=playout_delay_ms<=30 or int(playout_delay_ms)!=playout_delay_ms:
            raise ValueError('deepstream.resident.sim_playout_delay_ms must be an integer in0..30')
        playout_delay_ms=int(playout_delay_ms)
        from jetson.deepstream.python_scheduling import switch_interval_ms
        python_switch_ms=switch_interval_ms(resident.get('python_switch_interval_ms',5.0))
        yolo_latest=resident.get('yolo_latest',False)
        if type(yolo_latest) is not bool:
            raise ValueError('deepstream.resident.yolo_latest must be boolean')
        newest_frame=resident.get('newest_frame',False)
        if type(newest_frame) is not bool:
            raise ValueError('deepstream.resident.newest_frame must be boolean')
        if newest_frame and (decoded_queue_buffers,playout_delay_ms)!=(1,0):
            raise ValueError('newest_frame requires one decoded slot and no playout hold')
    elif resident:
        raise ValueError('deepstream.resident requires resident input mode')
    frame_trace = _frame_trace(ds)
    settings = RuntimeSettings(
        mode,
        rtp_port if mode in ("rtp","resident") else None,
        path,
        f"tcp://0.0.0.0:{_port(str(net.get('header_push', '')), 'net.header_push')}",
        f"tcp://0.0.0.0:{_port(str(net.get('zmq_perception_v2', '')), 'net.zmq_perception_v2')}",
        host,
        return_port,
        positive_return("width"),
        positive_return("height"),
        positive_return("fps"),
        positive_return("bitrate_kbps"),
        bool(ds.get("target_selection", False)),
        sensor_id,
        positive("argus_sensor_mode", 4),
        positive("argus_width", 1280),
        positive("argus_height", 720),
        positive("argus_fps", 60),
        tracker,
        tracker_config,
        shadow_min_confidence,
        int(shadow.get("max_age_frames", 30)),
        bool(ds.get("verified_rtp_headers", False)) and mode in ("rtp","resident"),
        _id_stitch_max_gap(ds),
        _argus_flip_method(ds),
        _argus_wb_mode(ds),
        _return_iframe_interval(ds),
        _return_mirror_hosts(net, host),
        str(net["zmq_operator_selection"]) if net.get("zmq_operator_selection") else None,
        feedback_port,
        sender_report_port,
        bool(ds.get("seamless_roi", False)),
        f"tcp://0.0.0.0:{_port(str(net.get('zmq_visual_roi_seed', 'tcp://127.0.0.1:5596')), 'net.zmq_visual_roi_seed')}",
        f"tcp://0.0.0.0:{_port(str(net.get('zmq_return_frame_identity', 'tcp://127.0.0.1:5595')), 'net.zmq_return_frame_identity')}",
        *endpoints,
        runtime_export,
        dynamic_return,
        camera_branch_enabled if mode == 'resident' else True,
        _return_vbv_bits(ds),
        *frame_trace,
        _frame_trace_split(ds),
        sim_repeat_headers if mode == 'resident' else False,
        yolo_latest if mode == 'resident' else False,
        decoded_queue_buffers if mode == 'resident' else 4,
        playout_delay_ms if mode == 'resident' else 30,
        python_switch_ms if mode == 'resident' else 5.0,
        newest_frame if mode == 'resident' else False,
        str(net.get('pc_bind_ip') or urlsplit(str(net.get('zmq_source_clock_sync','tcp://'+__import__('common.pc_host',fromlist=['pc_address']).pc_address()+':5575'))).hostname),
    )
    return replace(settings, argus_capture_offset_ms=_argus_capture_offset(ds),
                   roi_feature_clahe_clip=_roi_feature_clahe_clip(ds),
                   roi_min_points=_roi_min_points(ds), roi_seed_box_scale=_roi_seed_box_scale(ds))


def _return_mirror_hosts(net: Mapping[str, Any], primary: str) -> tuple[str, ...]:
    raw = net.get("return_mirror_ips") or []
    if isinstance(raw, str) or not isinstance(raw, Sequence):
        raise ValueError("net.return_mirror_ips must be a list of hosts")
    hosts = tuple(str(item).strip() for item in raw)
    for item in hosts:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", item):
            raise ValueError(f"net.return_mirror_ips entry is not a host: {item!r}")
    if primary in hosts or len(set(hosts)) != len(hosts):
        raise ValueError("net.return_mirror_ips must not repeat net.return_ip or itself")
    return hosts


def _return_iframe_interval(ds: Mapping[str, Any]) -> int:
    value = int(ds.get("return_iframe_interval", 1))
    if not 1 <= value <= 300:
        raise ValueError("deepstream.return_iframe_interval must be in [1, 300] frames")
    return value


def _return_vbv_bits(ds: Mapping[str, Any]) -> int:
    value = int(ds.get("return_vbv_bits", 0))
    if value != 0 and not 100_000 <= value <= 4_000_000:
        raise ValueError("deepstream.return_vbv_bits must be 0 (encoder default) or in [100000, 4000000]")
    return value

def _frame_trace_split(ds):
    raw = ds.get('frame_trace') or {}
    split = raw.get('split', False)
    if type(split) is not bool:
        raise ValueError('deepstream.frame_trace.split must be boolean')
    if split and not raw.get('enabled', False):
        raise ValueError('frame_trace.split requires enabled trace')
    return split


def _frame_trace(ds: Mapping[str, Any]) -> tuple[bool, str, int]:
    raw=ds.get('frame_trace') or {}
    if not isinstance(raw, Mapping):raise ValueError('deepstream.frame_trace must be a mapping')
    enabled=raw.get('enabled',False)
    if type(enabled) is not bool:raise ValueError('deepstream.frame_trace.enabled must be boolean')
    path=str(raw.get('path','/var/lib/idcs/frame-trace.jsonl')).strip()
    if not path:raise ValueError('deepstream.frame_trace.path must not be empty')
    maximum=int(raw.get('max_frames',4096))
    if not 1<=maximum<=1_000_000:raise ValueError('deepstream.frame_trace.max_frames must be in 1..1000000')
    return enabled,path,maximum


def _roi_feature_clahe_clip(ds: Mapping[str, Any]) -> float:
    value = ds.get("roi_feature_clahe_clip", 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 40.0:
        raise ValueError("deepstream.roi_feature_clahe_clip must be a number within 0..40 (0 = off)")
    return float(value)


def _roi_min_points(ds: Mapping[str, Any]) -> int:
    value = ds.get("roi_min_points", 8)
    if isinstance(value, bool) or not isinstance(value, int) or not 4 <= value <= 16:
        raise ValueError("deepstream.roi_min_points must be an integer within 4..16")
    return int(value)


def _roi_seed_box_scale(ds: Mapping[str, Any]) -> float:
    value = ds.get("roi_seed_box_scale", 1.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 1.0 <= float(value) <= 2.5:
        raise ValueError("deepstream.roi_seed_box_scale must be a number within 1..2.5")
    return float(value)


def _argus_capture_offset(ds: Mapping[str, Any]) -> float:
    value = float(ds.get("argus_capture_offset_ms", -23.5))
    if not -50.0 <= value <= 0.0:
        raise ValueError("deepstream.argus_capture_offset_ms must be within -50..0")
    return value


def _argus_wb_mode(ds: Mapping[str, Any]) -> int:
    value = int(ds.get("argus_wb_mode", 1))
    if not 0 <= value <= 9:
        raise ValueError("deepstream.argus_wb_mode must be an nvarguscamerasrc wbmode, 0-9")
    return value


def _argus_flip_method(ds: Mapping[str, Any]) -> int:
    value = int(ds.get("argus_flip_method", 0))
    if value not in (0, 2, 4, 6):
        raise ValueError("deepstream.argus_flip_method must be 0, 2 (rotate 180), 4 or 6")
    return value


def _id_stitch_max_gap(ds: Mapping[str, Any]) -> int | None:
    stitching = ds.get("id_stitching") or {}
    if not stitching.get("enabled"):
        return None
    gap = int(stitching.get("max_gap_frames", 45))
    if not 1 <= gap <= 300:
        raise ValueError("deepstream.id_stitching.max_gap_frames must be in [1, 300]")
    return gap


def build_pipeline_argv(settings: RuntimeSettings, paths: Sequence[Path], duration_s: float | None = None,
                        report: Path | None = None, ready_file: Path | None = None,
                        health_file: Path | None = None) -> list[str]:
    argv = [
        "--tracker", settings.tracker, "--gpu-osd", "--return-h264",
        "--return-udp-port", str(settings.return_port),
        "--nvinfer-config", str(settings.nvinfer_config),
        "--snapshot-result-bind", settings.snapshot_bind,
        "--return-width", str(settings.return_width),
        "--return-height", str(settings.return_height),
        "--return-fps", str(settings.return_fps),
        "--return-bitrate-kbps", str(settings.return_bitrate_kbps),
        "--return-iframe-interval", str(settings.return_iframe_interval),
        "--return-vbv-bits", str(settings.return_vbv_bits),
        '--return-feedback-port',str(settings.return_feedback_port),
        '--return-sender-report-port',str(settings.return_sender_report_port),
    ]
    if settings.frame_trace_split:
        argv.append('--frame-trace-split')
    if settings.frame_trace_enabled:
        argv.extend(['--frame-trace-path',settings.frame_trace_path,
                     '--frame-trace-max-frames',str(settings.frame_trace_max_frames)])
    if settings.return_host is not None:argv.extend(['--return-udp-host',settings.return_host])
    if settings.resident_return_register:argv.append('--resident-return-register')
    if settings.seamless_roi:
        argv.extend(["--seamless-roi", "--roi-bind", settings.roi_bind,
                     "--return-identity-bind", settings.return_identity_bind,
                     "--roi-feature-clahe", f"{settings.roi_feature_clahe_clip:g}"])
        if settings.roi_min_points != 8:argv.extend(["--roi-min-points", str(settings.roi_min_points)])
        if settings.roi_seed_box_scale != 1.0:argv.extend(["--roi-seed-box-scale", f"{settings.roi_seed_box_scale:g}"])
    for mirror in settings.return_mirror_hosts:
        argv.extend(["--return-mirror-host", mirror])
    if settings.shadow_min_confidence is not None:
        argv.extend(["--shadow-min-confidence", str(settings.shadow_min_confidence),
                     "--shadow-max-age", str(settings.shadow_max_age)])
    if settings.tracker_config is not None:
        argv.extend(["--tracker-config", str(settings.tracker_config)])
    if settings.id_stitch_max_gap is not None:
        argv.extend(["--id-stitch-max-gap", str(settings.id_stitch_max_gap)])
    if settings.input_mode in ("rtp","resident"):
        argv.extend(["--rtp-input-port", str(settings.rtp_input_port), "--header-bind", settings.header_bind,
                     "--uplink-feedback-host",settings.uplink_feedback_host])
        if settings.verified_rtp_headers:
            # Frame id and source time travel inside the RTP stream; the
            # streamer must also run with --verified-rtp-headers.
            argv.append("--verified-rtp-headers")
    if settings.input_mode in ("argus","resident"):
        if settings.input_mode == 'resident' and not settings.resident_camera_branch_enabled:
            pass
        else:
            argv.extend([
                "--live-argus", "--argus-sensor-id", str(settings.argus_sensor_id),
                "--argus-sensor-mode", str(settings.argus_sensor_mode), "--argus-width",
                str(settings.argus_width), "--argus-height", str(settings.argus_height),
                "--argus-fps", str(settings.argus_fps),
                "--argus-flip-method", str(settings.argus_flip_method),
                "--argus-wb-mode", str(settings.argus_wb_mode),
                "--argus-capture-offset-ms", str(settings.argus_capture_offset_ms),
            ])
    if settings.input_mode=='resident':
        argv.extend(['--resident-sim-decoded-queue-buffers',str(settings.resident_sim_decoded_queue_buffers),
                     '--resident-sim-playout-delay-ms',str(settings.resident_sim_playout_delay_ms)])
        if settings.resident_sim_repeat_headers:argv.append('--resident-sim-repeat-headers')
        if settings.resident_yolo_latest:argv.append('--resident-yolo-latest')
        if settings.resident_newest_frame:argv.append('--resident-newest-frame')
        argv.extend(['--resident-sources','--resident-owner-bind',settings.resident_owner_bind,
            '--runtime-snapshot-bind',settings.runtime_snapshot_bind,
            '--resident-mode-connect',settings.resident_mode_connect])
        if not settings.resident_camera_branch_enabled:argv.append('--resident-no-camera')
        if settings.runtime_snapshot_export:argv.extend(['--runtime-snapshot-export',settings.runtime_snapshot_export])
    for path in paths:
        argv.extend(["--idcs-config", str(path)])
    if settings.target_selection:
        argv.append("--target-selection")
        if settings.operator_selection:
            argv.extend(["--operator-selection", settings.operator_selection])
    if duration_s is not None:
        argv.extend(["--duration-s", str(duration_s)])
    if report is not None:
        argv.extend(["--report", str(report)])
    if ready_file is not None:
        argv.extend(["--ready-file", str(ready_file)])
    if health_file is not None:
        argv.extend(["--health-file", str(health_file)])
    return argv


def run(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base")
    parser.add_argument("--config-extra", default="")
    parser.add_argument("--duration-s", type=float)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--ready-file", type=Path, help="create only after first DeepStream metadata frame")
    parser.add_argument("--health-file", type=Path, help="refresh while DeepStream metadata frames arrive")
    parser.add_argument("--check", action="store_true", help="validate settings without opening sockets or video")
    args = parser.parse_args(argv)
    paths = resolve_config_paths(args.config, args.config_extra)
    try:
        bundle = runtime_bundle(paths, required_sections=("net", "deepstream"))
        base_dir = resolve_runtime_base_dir(bundle.paths[0], cwd=Path.cwd())
        settings = load_settings(
            bundle.data,
            base_dir=base_dir,
        )
    except (ConfigError, ValueError) as exc:
        parser.error(str(exc))
    with TemporaryDirectory(prefix="idcs-nvinfer-") as temp_dir:
        settings = replace(
            settings,
            nvinfer_config=materialize_nvinfer_config(
                settings.nvinfer_config,
                base_dir=base_dir,
                output_dir=Path(temp_dir),
            ),
        )
        pipeline_argv = build_pipeline_argv(
            settings, paths, args.duration_s, args.report, args.ready_file,
            args.health_file,
        )
        if args.check:
            from jetson.deepstream.pipeline import run as validate_pipeline
            validated=validate_pipeline(pipeline_argv,validate_only=True)
            print(json.dumps({
                "settings": asdict(settings),
                "pipeline_argv": pipeline_argv,
                "pipeline_validation": validated,
                **bundle.provenance(),
            }, default=str, indent=2))
            return 0
        from jetson.deepstream.pipeline import run as run_pipeline
        from jetson.deepstream.python_scheduling import apply_resident_scheduling
        switch_ms=apply_resident_scheduling(settings)
        if switch_ms is not None:
            print(f"[deepstream.runtime] resident Python switch interval {switch_ms:g} ms",flush=True)
        print("[deepstream.runtime] starting control-free video runtime", flush=True)
        return run_pipeline(pipeline_argv, initial_bundle=bundle)


if __name__ == "__main__":
    import sys
    import traceback

    try:
        exit_code = run()
    except SystemExit as exc:  # argparse and explicit exits print their own message
        exit_code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    except BaseException:  # noqa: BLE001 - report, then leave with a failure code
        traceback.print_exc()
        exit_code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    # ROI resources and their EGL registrations must undergo normal teardown.
    # Do not hide a native finalizer fault with os._exit.
    raise SystemExit(exit_code)
