#!/usr/bin/env python3
"""Replay one recorded SIM Swarm clip through DeepStream (YOLO + NvDCF) per tracker variant; score vs truth.

The clip comes from ``tools/swarm_track_probe.py capture`` (the exact H.264 the
PC sent, plus per-frame truth boxes and drone ids), muxed to MP4. Every run
decodes the same frames and runs the same YOLO engine, so differences in
retention come only from the tracker configuration. The shadow gate is opened
(0.0, 255 frames) so every box NvDCF holds is published; gates are applied
afterwards by the scoring, exactly as in ``swarm_track_probe analyze``.

Runs on the Jetson from a release directory (it needs the release's TensorRT
engine and DeepStream build products):

    PYTHONPATH=. python3 tools/nvdcf_replay_bench.py --clip DIR --variants baseline,shadow120 --output report.json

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.swarm_track_probe import analyze_rows  # noqa: E402

BASE_TRACKER = ROOT / "configs/deepstream/tracker_nvdcf.yml"
ENDPOINT = "tcp://127.0.0.1:25599"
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
    cmd = [sys.executable, "-m", "jetson.deepstream.pipeline", str(clip / "clip.mp4"),
           "--nvinfer-config", nvinfer, "--tracker", "nvdcf", "--tracker-config", str(tracker),
           "--shadow-min-confidence", "0.0", "--shadow-max-age", "255",
           "--snapshot-result-bind", ENDPOINT, "--report", str(work / f"pipeline-{name}.json")]
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=open(work / f"pipeline-{name}.log", "w"))
    frames = {}
    while proc.poll() is None or sub.poll(200):
        if sub.poll(200):
            m = json.loads(sub.recv())
            if "tracks" in m:
                frames[m["frame"]["frame_id"]] = [dict(id=t["track_id"], box=[t["box"][k] for k in "xywh"],
                                                       missed=t["missed_frames"], conf=round(t["confidence"], 3))
                                                  for t in m["tracks"]]
    sub.close(0)
    ctx.term()
    return dict(returncode=proc.returncode, seconds=round(time.monotonic() - t0, 1), frames=frames)


def score(clip: Path, frames: dict) -> dict:
    truth = [json.loads(line) for line in (clip / "truth.jsonl").read_text().splitlines()]
    ordered = [frames[k] for k in sorted(frames)]
    if len(ordered) != len(truth):
        # Frame ids in a file replay follow decode order; counts must agree to pair by order.
        n = min(len(ordered), len(truth))
        mismatch = dict(replayed=len(ordered), truth=len(truth))
    else:
        n, mismatch = len(truth), None
    rows = [dict(truth_boxes=truth[i]["boxes"] or [], truth_ids=truth[i]["ids"] or [], tracks=ordered[i], selected=None)
            for i in range(n) if truth[i]["boxes"] is not None]
    out = analyze_rows(rows, activity=[])
    out.pop("selection", None)
    out["frame_count_mismatch"] = mismatch
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clip", type=Path, required=True)
    p.add_argument("--variants", default="baseline")
    p.add_argument("--nvinfer-config", default="configs/deepstream/nvinfer_yolo26s_736_drone_person_smoke.txt")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    work = a.output.parent / (a.output.stem + "-work")
    work.mkdir(parents=True, exist_ok=True)
    report = dict(clip=str(a.clip), variants={})
    for name in a.variants.split(","):
        run = run_variant(name, a.clip, work, a.nvinfer_config)
        report["variants"][name] = dict(overrides=VARIANTS[name], returncode=run["returncode"], seconds=run["seconds"],
                                        frames=len(run["frames"]), score=score(a.clip, run["frames"]))
        print(json.dumps({name: report["variants"][name]["score"]["gates"][2] if run["frames"] else run}), flush=True)
        a.output.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
