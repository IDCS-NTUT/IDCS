#!/usr/bin/env python3
"""Replay one recorded SIM Swarm clip through DeepStream (YOLO + NvDCF) per tracker variant; score vs truth.

The clip comes from ``tools/swarm_track_probe.py capture`` (the exact H.264 the
PC sent, plus per-frame truth boxes and drone ids), muxed to MP4. Every run
decodes the same frames and runs the same YOLO engine, so differences in
retention come only from the tracker configuration. The shadow gate is opened
(0.0, 255 frames) so every box NvDCF holds is published; gates are applied
afterwards by the scoring, exactly as in ``swarm_track_probe analyze``.

Runs on the Jetson from a release directory (it needs the release's TensorRT
engine and DeepStream build products); the script may live elsewhere:

    cd IDCS-releases/<release> && PYTHONPATH=. python3 /path/to/nvdcf_replay_bench.py --clip DIR \
        --variants baseline,shadow120 --output report.json

A variant is a set of overrides on configs/deepstream/tracker_nvdcf.yml
(section.key: value), defined in VARIANTS below.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

# The release directory being benchmarked (its engine, parser library and
# tracker YAML); the scoring code is loaded from beside this script.
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))


def _load_analyze_rows():
    import importlib.util
    spec = importlib.util.spec_from_file_location("swarm_track_probe_bench", Path(__file__).with_name("swarm_track_probe.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.analyze_rows, module.match


# Header pairing can start late: frames decoded before the first header are
# withheld and later headers pair with later frames, a constant shift between
# snapshot frame id and clip index. score() picks the shift where detections
# land on truth most often.
analyze_rows, _match = _load_analyze_rows()
BASE_TRACKER = ROOT / "configs/deepstream/tracker_nvdcf.yml"
ENDPOINT = "tcp://127.0.0.1:25599"
HEADERS = "tcp://127.0.0.1:25598"
LEAD = 4  # headers pushed ahead of the snapshots received (the correlator holds 8)
VARIANTS = {
    "baseline": {},
    "shadow120": {"TargetManagement.maxShadowTrackingAge": 120},
    "minconf0.1": {"TargetManagement.minTrackerConfidence": 0.1},
    "shadow120_minconf0.1": {"TargetManagement.maxShadowTrackingAge": 120,
                             "TargetManagement.minTrackerConfidence": 0.1},
    "lr0.15": {"VisualTracker.filterLr": 0.15},
    "assoc_loose": {"DataAssociator.minMatchingScore4Overall": 0.3,
                    "DataAssociator.minMatchingScore4VisualSimilarity": 0.4},
    "probation1": {"TargetManagement.probationAge": 1},
    "shadow120_lr0.15": {"TargetManagement.maxShadowTrackingAge": 120, "VisualTracker.filterLr": 0.15},
    "shadow300": {"TargetManagement.maxShadowTrackingAge": 300},
    "shadow600": {"TargetManagement.maxShadowTrackingAge": 600},
}


def write_variant(overrides: dict, path: Path) -> None:
    """Copy the deployed tracker YAML with ``Section.key: value`` replacements (keeps comments)."""
    lines = BASE_TRACKER.read_text().splitlines()
    section = None
    pending = dict(overrides)
    out = []
    for line in lines:
        m = re.match(r"^([A-Za-z]\w*):\s*$", line)
        if m:
            section = m.group(1)
        k = re.match(r"^(\s+)(\w+):\s*([^#]*?)(\s*#.*)?$", line)
        if k and section and f"{section}.{k.group(2)}" in pending:
            value = pending.pop(f"{section}.{k.group(2)}")
            line = f"{k.group(1)}{k.group(2)}: {value}{k.group(4) or ''}"
        out.append(line)
    if pending:
        raise ValueError(f"tracker keys not found: {sorted(pending)}")
    path.write_text("\n".join(out) + "\n")


def run_variant(name: str, clip: Path, work: Path, nvinfer: str) -> dict:
    import zmq
    tracker = work / f"tracker-{name}.yml"
    write_variant(VARIANTS[name], tracker)
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.setsockopt(zmq.RCVHWM, 100000)
    sub.connect(ENDPOINT)
    push = ctx.socket(zmq.PUSH)
    push.setsockopt(zmq.LINGER, 0)
    total = sum(1 for _ in (clip / "index.jsonl").open())
    # Frame identity: header i (frame_id = clip index) pairs with the i-th
    # decoded frame, so every snapshot names its clip index exactly.
    cmd = [sys.executable, "-m", "jetson.deepstream.pipeline", str(clip / "clip.mp4"), "--paced",
           "--nvinfer-config", nvinfer, "--tracker", "nvdcf", "--tracker-config", str(tracker),
           "--shadow-min-confidence", "0.0", "--shadow-max-age", "1000",
           "--header-bind", HEADERS, "--snapshot-result-bind", ENDPOINT,
           "--report", str(work / f"pipeline-{name}.json")]
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=open(work / f"pipeline-{name}.log", "w"))
    push.connect(HEADERS)
    frames, pushed, newest, last_push = {}, 0, -1, 0.0
    while proc.poll() is None or sub.poll(200):
        # Keep LEAD headers ahead of the newest snapshot; if snapshots stall
        # (startup), trickle at the clip rate so the first frames get theirs.
        now = time.monotonic()
        while pushed < total and (pushed <= newest + LEAD or now - last_push > 1 / 60):
            push.send_json(dict(frame_id=pushed, src_ts_ms=pushed * 1000 // 60))
            pushed += 1
            last_push = now
            if pushed > newest + LEAD:
                break
        if sub.poll(5):
            m = json.loads(sub.recv())
            if "tracks" in m:
                fid = m["frame"]["frame_id"]
                newest = max(newest, fid)
                frames[fid] = [dict(id=t["track_id"], box=[t["box"][k] for k in "xywh"],
                                    missed=t["missed_frames"], conf=round(t["confidence"], 3))
                               for t in m["tracks"]]
    push.close(0)
    sub.close(0)
    ctx.term()
    return dict(returncode=proc.returncode, seconds=round(time.monotonic() - t0, 1), frames=frames)


def _rows(truth, frames, offset):
    return [dict(truth_boxes=truth[i + offset]["boxes"] or [], truth_ids=truth[i + offset]["ids"] or [],
                 tracks=tracks, selected=None)
            for i, tracks in sorted(frames.items())
            if 0 <= i + offset < len(truth) and truth[i + offset]["boxes"] is not None]


def score(clip: Path, frames: dict) -> dict:
    truth = [json.loads(line) for line in (clip / "truth.jsonl").read_text().splitlines()]
    offset, best = 0, -1
    sample = dict(list(sorted(frames.items()))[::10])
    for k in range(-600, 601):
        hits = 0
        for i, tracks in sample.items():
            j = i + k
            if 0 <= j < len(truth) and truth[j]["boxes"]:
                det = [t for t in tracks if t["missed"] == 0]
                hits += len(_match(truth[j]["boxes"], det))
        if hits > best:
            offset, best = k, hits
    rows = _rows(truth, frames, offset)
    out = analyze_rows(rows, activity=[])
    out.pop("selection", None)
    out["frame_offset"] = offset
    out["frames_scored"] = len(rows)
    out["frames_missing"] = len(truth) - len(frames)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clip", type=Path, required=True)
    p.add_argument("--variants", default="baseline")
    p.add_argument("--nvinfer-config", default="configs/deepstream/nvinfer_yolo26s_736_drone_person_smoke.txt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rescore", action="store_true", help="score saved frames-<variant>.json without replaying")
    a = p.parse_args(argv)
    work = a.output.parent / (a.output.stem + "-work")
    work.mkdir(parents=True, exist_ok=True)
    # The runtime's own resolver: checkout-relative engine/parser/label paths -> absolute.
    from jetson.deepstream.runtime import materialize_nvinfer_config
    a.nvinfer_config = str(materialize_nvinfer_config(ROOT / a.nvinfer_config, base_dir=ROOT, output_dir=work))
    report = dict(clip=str(a.clip), variants={})
    for name in a.variants.split(","):
        if a.rescore:
            saved = json.loads((work / f"frames-{name}.json").read_text())
            run = dict(returncode=None, seconds=None, frames={int(k): v for k, v in saved.items()})
        else:
            run = run_variant(name, a.clip, work, a.nvinfer_config)
        (work / f"frames-{name}.json").write_text(json.dumps(run["frames"]))
        report["variants"][name] = dict(overrides=VARIANTS[name], returncode=run["returncode"], seconds=run["seconds"],
                                        frames=len(run["frames"]), score=score(a.clip, run["frames"]))
        print(json.dumps({name: report["variants"][name]["score"]["gates"][2] if run["frames"] else run}), flush=True)
        a.output.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
