#!/usr/bin/env python3
"""Measure nvinfer-src -> nvtracker-src latency for replay graph variants.

This is an offline Jetson-only diagnostic.  It deliberately has no resident
endpoints, headers, selection, return video, or control interfaces.  It runs a
recorded MP4 at its source cadence and compares the normal file replay against
one resident-SIM graph difference at a time:

* ``replay``: the existing file-replay source/mux shape;
* ``live_mux``: only ``nvstreammux live-source`` changes to true;
* ``resident_shape``: the SIM decoder queue, selector and normalization path;
* ``resident_pacer``: ``resident_shape`` plus the resident 30 ms pre-mux
  playout pacer.

Run from a scratch copy of a release.  Output must also be under that scratch
directory (or /tmp); this tool never writes deployment/runtime state.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path


ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    point = (len(values) - 1) * fraction
    low, high = int(point), min(int(point) + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (point - low)


def description(clip: Path, nvinfer: Path, tracker: Path, variant: str, *, rtp_port: int = 29100) -> str:
    """Return a graph with only the named resident difference enabled."""
    from jetson.deepstream.pipeline import DS_ROOT, TRACKER_RESOLUTION

    location = str(clip.resolve())
    if any(character.isspace() or character in "'\"" for character in location):
        raise ValueError("clip path must not contain whitespace or quotes")
    file_head = (
        f"filesrc location={location} ! qtdemux name=demux "
        "demux.video_0 ! queue max-size-buffers=2 ! h264parse ! "
        "nvv4l2decoder name=decoder enable-max-performance=1 ! identity sync=true ! "
    )
    if variant in ("replay", "live_mux"):
        source = file_head + "queue name=source_queue max-size-buffers=2 ! mux.sink_0 "
        live_source = "true" if variant == "live_mux" else "false"
    elif variant in ("resident_shape", "resident_pacer"):
        # This is resident_ingest's SIM branch after the RTP receiver, with a
        # file decoder substituted for that receiver.  The selector has one
        # active sink, as it does for an active SIM session.
        source = (
            "input-selector name=source_selector sync-streams=true sync-mode=clock "
            "cache-buffers=false drop-backwards=true ! "
            "nvvideoconvert name=source_normalize disable-passthrough=true ! "
            "video/x-raw(memory:NVMM),format=NV12,width=1280,height=720 ! mux.sink_0 "
            f"filesrc location={location} ! qtdemux name=demux "
            "demux.video_0 ! queue max-size-buffers=2 ! h264parse ! "
            "nvv4l2decoder name=decoder enable-max-performance=1 num-extra-surfaces=4 ! "
            # The actual SIM RTP branch is arrival-paced.  A file source is
            # otherwise allowed to burst through the four-buffer leaky queue,
            # which measures drops rather than the resident graph.
            "identity name=sim_source_pace sync=true ! "
            "queue name=sim_queue max-size-buffers=4 max-size-bytes=0 max-size-time=0 leaky=downstream ! "
            "source_selector.sink_1 "
        )
        live_source = "true"
    elif variant == "rtp_resident":
        # Exact resident SIM receive head, followed by its selected-SIM branch.
        # The matching file sender is created separately by ``run``.
        from common.uplink_rtp import uplink_receiver_head
        source = (
            "input-selector name=source_selector sync-streams=true sync-mode=clock "
            "cache-buffers=false drop-backwards=true ! "
            "nvvideoconvert name=source_normalize disable-passthrough=true ! "
            "video/x-raw(memory:NVMM),format=NV12,width=1280,height=720 ! mux.sink_0 "
            + uplink_receiver_head(rtp_port)
            + "h264parse name=sim_parse ! nvv4l2decoder name=decoder enable-max-performance=1 "
            "num-extra-surfaces=4 ! queue name=sim_queue max-size-buffers=4 "
            "max-size-bytes=0 max-size-time=0 leaky=downstream ! source_selector.sink_1 "
        )
        live_source = "true"
    else:  # argparse validates this; retain a hard failure for direct use.
        raise ValueError(variant)
    return (
        source
        + f"nvstreammux name=mux batch-size=1 width=1280 height=720 live-source={live_source} "
        "batched-push-timeout=16666 ! "
        f"nvinfer name=primary config-file-path={nvinfer.resolve()} ! "
        f"nvtracker name=tracker ll-lib-file={DS_ROOT}/lib/libnvds_nvmultiobjecttracker.so "
        f"ll-config-file={tracker.resolve()} tracker-width={TRACKER_RESOLUTION['nvdcf'][0]} "
        f"tracker-height={TRACKER_RESOLUTION['nvdcf'][1]} ! fakesink name=sink sync=false"
    )


def rtp_sender_description(clip: Path, port: int) -> str:
    location = str(clip.resolve())
    return (
        f"filesrc location={location} ! qtdemux name=sender_demux "
        "sender_demux.video_0 ! queue max-size-buffers=2 ! h264parse config-interval=-1 ! identity sync=true ! "
        "rtph264pay pt=96 config-interval=-1 ! "
        f"udpsink host=127.0.0.1 port={port} sync=false async=false"
    )


def element_properties(element, names: tuple[str, ...]) -> dict[str, object]:
    out = {}
    for name in names:
        try:
            value = element.get_property(name)
            out[name] = int(value) if hasattr(value, "__int__") else value
        except TypeError:
            out[name] = "unavailable"
    return out


def run(variant: str, clip: Path, nvinfer: Path, tracker: Path, max_frames: int, timeout_s: float) -> dict:
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import GLib, Gst
    Gst.init(None)
    rtp_port = 29100
    graph = description(clip, nvinfer, tracker, variant, rtp_port=rtp_port)
    pipeline = Gst.parse_launch(graph)
    sender = None if variant != "rtp_resident" else Gst.parse_launch(rtp_sender_description(clip, rtp_port))
    primary, track = pipeline.get_by_name("primary"), pipeline.get_by_name("tracker")
    mux = pipeline.get_by_name("mux")
    stamps: dict[int, int] = {}
    samples: list[float] = []
    detector_callback_ms: list[float] = []
    frame_count = 0
    loop = GLib.MainLoop()
    stopped = False

    def stop() -> bool:
        nonlocal stopped
        if not stopped:
            stopped = True
            if sender is not None:
                sender.set_state(Gst.State.NULL)
            pipeline.set_state(Gst.State.NULL)
            loop.quit()
        return False

    def infer_probe(_pad, info):
        buffer = info.get_buffer()
        if buffer is not None and buffer.pts != Gst.CLOCK_TIME_NONE:
            stamps[int(buffer.pts)] = time.monotonic_ns()
            if len(stamps) > 512:
                stamps.pop(next(iter(stamps)))
        return Gst.PadProbeReturn.OK

    # This is deliberately the production detector callback, not a synthetic
    # object-count loop.  The live trace's nvinfer_src mark is at its entry,
    # before it converts every NvDsObjectMeta to a V2 observation.
    from jetson.deepstream.pipeline import VerificationStats, _detector_probe
    import pyds  # _detector_probe intentionally obtains this through sys.modules.
    _ = pyds
    detector_stats = VerificationStats()
    def production_detector_probe(pad, info):
        started = time.monotonic_ns()
        result = _detector_probe(pad, info, (Gst, detector_stats))
        detector_callback_ms.append((time.monotonic_ns() - started) / 1e6)
        return result

    def tracker_probe(_pad, info):
        nonlocal frame_count
        buffer = info.get_buffer()
        if buffer is None or buffer.pts == Gst.CLOCK_TIME_NONE:
            return Gst.PadProbeReturn.OK
        started = stamps.pop(int(buffer.pts), None)
        if started is not None:
            samples.append((time.monotonic_ns() - started) / 1e6)
            frame_count += 1
            if frame_count >= max_frames:
                GLib.idle_add(stop)
        return Gst.PadProbeReturn.OK

    primary.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, infer_probe)
    primary.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, production_detector_probe)
    track.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, tracker_probe)
    pacer = None
    if variant in ("resident_pacer", "rtp_resident"):
        from jetson.deepstream.sim_playout import SimPlayoutPacer
        pacer = SimPlayoutPacer()
        pipeline.get_by_name("sim_queue").get_static_pad("src").add_probe(
            Gst.PadProbeType.BUFFER, pacer.probe(Gst))

    errors: list[str] = []
    def on_message(_bus, message):
        if message.type == Gst.MessageType.ERROR:
            error, debug = message.parse_error()
            errors.append(error.message + (" :: " + debug if debug else ""))
            stop()
        elif message.type == Gst.MessageType.EOS:
            stop()
        return True
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", on_message)
    timeout_id = GLib.timeout_add(int(timeout_s * 1000), stop)
    started_ns = time.monotonic_ns()
    pipeline.set_state(Gst.State.PLAYING)
    if sender is not None:
        # Receiver and jitterbuffer are already listening before file RTP begins.
        time.sleep(.1)
        sender.set_state(Gst.State.PLAYING)
    loop.run()
    GLib.source_remove(timeout_id)
    elapsed_s = (time.monotonic_ns() - started_ns) / 1e9
    # First 30 frames include decoder/tracker warm-up; do not let them decide
    # the steady-state result, but retain their count in the evidence.
    steady = samples[30:]
    return {
        "variant": variant, "frames": len(samples), "warmup_discarded": min(30, len(samples)),
        "elapsed_s": round(elapsed_s, 3), "errors": errors,
        "nvinfer_src_to_nvtracker_src_ms": {
            "n": len(steady), "p50": percentile(steady, .5), "p95": percentile(steady, .95),
            "mean": statistics.fmean(steady) if steady else None,
        },
        "production_detector_callback_ms": {
            "n": len(detector_callback_ms[30:]), "p50": percentile(detector_callback_ms[30:], .5),
            "p95": percentile(detector_callback_ms[30:], .95),
            "mean": statistics.fmean(detector_callback_ms[30:]) if detector_callback_ms[30:] else None,
        },
        "mux_properties": element_properties(mux, ("batch-size", "live-source", "batched-push-timeout", "sync-inputs", "attach-sys-ts", "nvbuf-memory-type")),
        "tracker_properties": element_properties(track, ("tracker-width", "tracker-height", "tracking-id-reset-mode", "sub-batches", "compute-hw", "user-meta-pool-size")),
        "sim_playout": None if pacer is None else pacer.diagnostics(),
        "rtp_sender_pipeline": None if sender is None else rtp_sender_description(clip, rtp_port),
        "pipeline": graph,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--nvinfer-config", type=Path, default=Path("configs/deepstream/nvinfer_yolo26s_736_drone_person_smoke.txt"))
    parser.add_argument("--tracker-config", type=Path, default=Path("configs/deepstream/tracker_nvdcf.yml"))
    parser.add_argument("--variants", default="replay,live_mux,resident_shape,resident_pacer")
    parser.add_argument("--max-frames", type=int, default=900)
    parser.add_argument("--timeout-s", type=float, default=45)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.clip.is_file() or not args.nvinfer_config.is_file() or not args.tracker_config.is_file():
        parser.error("clip, nvinfer config and tracker config must exist")
    if not 60 <= args.max_frames <= 5000 or not 5 <= args.timeout_s <= 120:
        parser.error("max-frames must be 60..5000 and timeout-s 5..120")
    variants = args.variants.split(",")
    allowed = {"replay", "live_mux", "resident_shape", "resident_pacer", "rtp_resident"}
    if not variants or any(v not in allowed for v in variants) or len(set(variants)) != len(variants):
        parser.error("variants must be distinct names from " + ", ".join(sorted(allowed)))
    from jetson.deepstream.runtime import materialize_nvinfer_config
    work = args.output.parent / "materialized"
    work.mkdir(parents=True, exist_ok=True)
    nvinfer = materialize_nvinfer_config(args.nvinfer_config, base_dir=ROOT, output_dir=work)
    report = {"clip": str(args.clip), "started_monotonic_ns": time.monotonic_ns(), "runs": []}
    for variant in variants:
        result = run(variant, args.clip, nvinfer, args.tracker_config, args.max_frames, args.timeout_s)
        report["runs"].append(result)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"variant": variant, "result": result["nvinfer_src_to_nvtracker_src_ms"], "errors": result["errors"]}), flush=True)
        if result["errors"]:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
