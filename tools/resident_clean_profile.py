"""Read-only resolved-config gate for a final clean resident video trial.

This is a qualification check, never an installer or permission grant. It checks
actual merged settings/argv, so an inherited measurement overlay cannot be
labelled clean merely by choosing a clean collector.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path


def require_clean(settings, argv, *, queue_buffers, playout_ms):
    if settings.input_mode != 'resident':
        raise ValueError('clean resident profile requires resident input')
    if (settings.frame_trace_enabled or settings.frame_trace_split
            or any(str(v).startswith('--frame-trace') for v in argv)):
        raise ValueError('measurement tracing enabled in resolved resident profile')
    actual_queue = getattr(settings, 'resident_sim_decoded_queue_buffers', 4)
    actual_delay = getattr(settings, 'resident_sim_playout_delay_ms', 30)
    if (actual_queue, actual_delay) != (queue_buffers, playout_ms):
        raise ValueError('resolved queue/playout settings differ from reviewed trial')
    return dict(input_mode='resident', queue_buffers=actual_queue,
                python_switch_interval_ms=getattr(settings,'resident_python_switch_interval_ms',5.0),
                playout_ms=actual_delay, frame_trace_enabled=False,
                frame_trace_split=False, service_actions=False)


def review(source: Path, overlay, *, queue_buffers, playout_ms):
    # Imported after the CLI selected the inspected immutable source, not the
    # caller's worktree. No Gst device/context is constructed.
    from common.live_config import runtime_bundle, unit_stacks
    from jetson.deepstream.runtime import load_settings, build_pipeline_argv
    from jetson.deepstream.pipeline import run
    specs = [s for s in unit_stacks(source, 'jetson', topology='resident').values()
             if s['module'] == 'jetson.deepstream.runtime']
    if len(specs) != 1:
        raise ValueError('exactly one resident perception consumer required')
    paths = specs[0]['paths']
    bundle = runtime_bundle(paths, overlay=overlay)
    settings = load_settings(bundle.data, base_dir=source)
    argv = build_pipeline_argv(settings, paths)
    result = require_clean(settings, argv, queue_buffers=queue_buffers,
                           playout_ms=playout_ms)
    validation = run(argv, validate_only=True)
    if validation.get('native_opened') is not False:
        raise RuntimeError('profile validation unexpectedly opened native runtime')
    return dict(result, source=str(source), config_digest=bundle.digest,
                newest_frame=getattr(settings,'resident_newest_frame',False),
                native_opened=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--queue-buffers', type=int, choices=range(1, 5), required=True)
    p.add_argument('--playout-ms', type=int, choices=range(31), required=True)
    args = p.parse_args(argv)
    source = args.source.resolve(strict=True)
    sys.path.insert(0, str(source))
    overlay = json.load(sys.stdin)
    if not isinstance(overlay, dict):
        raise ValueError('explicit reviewed live-overlay mapping required')
    print(json.dumps(review(source, overlay, queue_buffers=args.queue_buffers,
                            playout_ms=args.playout_ms)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
