#!/usr/bin/env python3
"""Offline, bounded DeepStream thread-creation measurement for a scratch copy.

This program has no resident endpoints or control interfaces.  It measures its
own process's /proc task IDs while replaying a supplied recording; use it only
after the external Standby and memory gates have been checked.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

ROOT = Path.cwd()


def tid_snapshot() -> tuple[int, int]:
    tids = [int(item.name) for item in Path('/proc/self/task').iterdir() if item.name.isdigit()]
    return len(tids), max(tids)


def graph(phase: str, clip: Path, infer: Path, tracker: Path) -> str:
    from jetson.deepstream.pipeline import DS_ROOT, TRACKER_RESOLUTION
    location = str(clip.resolve())
    if any(char.isspace() or char in "'\"" for char in location):
        raise ValueError('clip path cannot contain whitespace or quotes')
    decode = (f'filesrc location={location} ! qtdemux name=demux demux.video_0 ! '
              'queue max-size-buffers=2 ! h264parse ! '
              'nvv4l2decoder enable-max-performance=1 ! identity sync=true ! ')
    if phase == 'decode':
        return decode + 'fakesink sync=false'
    common = (decode + 'queue max-size-buffers=2 ! mux.sink_0 '
              'nvstreammux name=mux batch-size=1 width=1280 height=720 live-source=false '
              'batched-push-timeout=16666 ! ')
    if phase == 'infer':
        return common + f'nvinfer config-file-path={infer.resolve()} ! fakesink sync=false'
    common += (f'nvinfer config-file-path={infer.resolve()} ! '
               f'nvtracker ll-lib-file={DS_ROOT}/lib/libnvds_nvmultiobjecttracker.so '
               f'll-config-file={tracker.resolve()} tracker-width={TRACKER_RESOLUTION["nvdcf"][0]} '
               f'tracker-height={TRACKER_RESOLUTION["nvdcf"][1]} ! ')
    if phase == 'tracker':
        return common + 'fakesink sync=false'
    osd = (common + 'nvvideoconvert ! video/x-raw(memory:NVMM),format=RGBA ! '
           'nvdsosd ! nvvideoconvert ! video/x-raw(memory:NVMM),format=NV12 ! ')
    if phase == 'osd':
        return osd + 'fakesink sync=false'
    if phase == 'encoder':
        return osd + 'nvv4l2h264enc bitrate=4000000 ! h264parse ! fakesink sync=false'
    if phase == 'resident_rtp':
        from common.uplink_rtp import uplink_receiver_head
        # A file sender in run() is deliberately loopback-only; this retains no
        # network/session/control contact with the resident process.
        source = (uplink_receiver_head(29100) + 'h264parse ! '
                  'nvv4l2decoder enable-max-performance=1 num-extra-surfaces=4 ! '
                  'queue max-size-buffers=4 max-size-bytes=0 max-size-time=0 leaky=downstream ! selector.sink_0 '
                  'input-selector name=selector sync-streams=true sync-mode=clock cache-buffers=false '
                  'drop-backwards=true ! nvvideoconvert disable-passthrough=true ! '
                  'video/x-raw(memory:NVMM),format=NV12,width=1280,height=720 ! mux.sink_0 '
                  'nvstreammux name=mux batch-size=1 width=1280 height=720 live-source=true batched-push-timeout=16666 ! '
                  f'nvinfer config-file-path={infer.resolve()} ! '
                  f'nvtracker ll-lib-file={DS_ROOT}/lib/libnvds_nvmultiobjecttracker.so '
                  f'll-config-file={tracker.resolve()} tracker-width={TRACKER_RESOLUTION["nvdcf"][0]} '
                  f'tracker-height={TRACKER_RESOLUTION["nvdcf"][1]} ! '
                  'nvvideoconvert ! video/x-raw(memory:NVMM),format=RGBA ! nvdsosd ! '
                  'nvvideoconvert ! video/x-raw(memory:NVMM),format=NV12 ! '
                  'nvv4l2h264enc bitrate=4000000 ! h264parse ! fakesink sync=false')
        return source
    raise ValueError(phase)


def sender_graph(clip: Path) -> str:
    return (f'filesrc location={clip.resolve()} ! qtdemux name=demux demux.video_0 ! queue ! '
            'h264parse config-interval=-1 ! identity sync=true ! rtph264pay pt=96 config-interval=-1 ! '
            'udpsink host=127.0.0.1 port=29100 sync=false async=false')


def run(phase: str, clip: Path, infer: Path, tracker: Path, seconds: float) -> dict:
    import gi
    gi.require_version('Gst', '1.0')
    from gi.repository import GLib, Gst
    Gst.init(None)
    pipeline = Gst.parse_launch(graph(phase, clip, infer, tracker))
    sender = Gst.parse_launch(sender_graph(clip)) if phase == 'resident_rtp' else None
    samples: list[tuple[float, int, int]] = []
    loop = GLib.MainLoop()
    errors: list[str] = []
    started = time.monotonic()
    def sample():
        count, newest = tid_snapshot()
        samples.append((time.monotonic() - started, count, newest))
        return True
    def stop():
        if sender is not None: sender.set_state(Gst.State.NULL)
        pipeline.set_state(Gst.State.NULL)
        loop.quit()
        return False
    def message(_bus, message):
        if message.type == Gst.MessageType.ERROR:
            error, debug = message.parse_error(); errors.append(error.message + (': ' + debug if debug else ''))
            GLib.idle_add(stop)
        return True
    bus = pipeline.get_bus(); bus.add_signal_watch(); bus.connect('message', message)
    sample(); GLib.timeout_add(100, sample); GLib.timeout_add(int(seconds * 1000), stop)
    pipeline.set_state(Gst.State.PLAYING)
    if sender is not None:
        time.sleep(.1); sender.set_state(Gst.State.PLAYING)
    loop.run()
    elapsed = time.monotonic() - started
    if len(samples) < 2: raise RuntimeError('insufficient task samples')
    first, last = samples[0], samples[-1]
    rates = [(b[2] - a[2]) / (b[0] - a[0]) for a, b in zip(samples, samples[1:]) if b[0] > a[0]]
    return dict(phase=phase, elapsed_s=round(elapsed, 3), errors=errors,
                first_threads=first[1], last_threads=last[1], peak_threads=max(row[1] for row in samples),
                tid_growth=last[2]-first[2], threads_per_s=(last[2]-first[2])/(last[0]-first[0]),
                interval_threads_per_s_p50=statistics.median(rates), graph=graph(phase, clip, infer, tracker))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clip', type=Path, required=True)
    parser.add_argument('--nvinfer-config', type=Path, default=Path('configs/deepstream/nvinfer_yolo26s_736_drone_person_smoke.txt'))
    parser.add_argument('--tracker-config', type=Path, default=Path('configs/deepstream/tracker_nvdcf.yml'))
    parser.add_argument('--seconds', type=float, default=20)
    parser.add_argument('--phases', default='decode,infer,tracker,osd,encoder,resident_rtp')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not 5 <= args.seconds <= 60 or not args.clip.is_file(): parser.error('valid clip and seconds 5..60 required')
    from jetson.deepstream.runtime import materialize_nvinfer_config
    materialized = materialize_nvinfer_config(args.nvinfer_config, base_dir=ROOT, output_dir=args.output.parent / 'materialized')
    report = {'started_monotonic_ns': time.monotonic_ns(), 'runs': []}
    allowed = ('decode', 'infer', 'tracker', 'osd', 'encoder', 'resident_rtp')
    phases = args.phases.split(',')
    if not phases or any(phase not in allowed for phase in phases) or len(set(phases)) != len(phases):
        parser.error('--phases must be distinct values from ' + ','.join(allowed))
    for phase in phases:
        result = run(phase, args.clip, materialized, args.tracker_config, args.seconds)
        report['runs'].append(result)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({key: result[key] for key in ('phase', 'threads_per_s', 'peak_threads', 'errors')}), flush=True)
        if result['errors']: return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
