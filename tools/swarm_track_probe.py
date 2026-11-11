#!/usr/bin/env python3
"""Live SIM Swarm track retention and coasting-action probe, scored against truth.

``record``: selects SIM Swarm (Planner selection), then for ``--seconds`` joins,
per rendered frame, the renderer's loopback truth boxes (sim_seed_truth_v1,
tcp://127.0.0.1:25573, drone ids) with the Jetson's published perception
tracks (box, missed_frames, tracker confidence, selection) and the SIM
mount's control activity; restores the previous mode. Truth only scores;
it never reaches the Jetson or a tracker.

``analyze``: from a recording, per shadow gate (min tracker confidence, max
coast age): how many drone frames YOLO missed are bridged by a published
coasting box on that drone, and how many published coasting boxes are on no
drone (ghosts); plus how the system acts while its selected target is
coasting (mount activity, aim error against truth).

    PYTHONPATH=. python3 tools/swarm_track_probe.py record --seconds 180 --output rec.json
    python3 tools/swarm_track_probe.py analyze rec.json
    PYTHONPATH=. python3 tools/swarm_track_probe.py capture --seconds 120 --name swarm-bench-01

``capture``: the exact H.264 the PC sends (pc.sim_runtime SimUplinkCapture,
under ~/.local/share/idcs/uplink-capture/<name>) plus ``truth.jsonl`` (truth
boxes and drone ids per captured access unit, by frame id), for replaying the
same video through DeepStream offline with different tracker settings.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRUTH = "tcp://127.0.0.1:25573"
WIDTH, HEIGHT = 1280, 720


def _centre(box):
    return (box[0] + box[2] / 2) * WIDTH, (box[1] + box[3] / 2) * HEIGHT


def match(truth_boxes, tracks):
    """Greedy one-to-one by centre distance within 1.5x the truth box size (min 12 px)."""
    pairs = []
    for i, tb in enumerate(truth_boxes):
        tc = _centre(tb)
        limit = max(12.0, 1.5 * max(tb[2] * WIDTH, tb[3] * HEIGHT))
        for j, tr in enumerate(tracks):
            c = _centre(tr["box"])
            d = math.hypot(c[0] - tc[0], c[1] - tc[1])
            if d <= limit:
                pairs.append((d, i, j))
    used_i, used_j, out = set(), set(), {}
    for d, i, j in sorted(pairs):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            out[i] = j
    return out


def capture(args) -> int:
    import zmq
    from common.config import load_config_bundle, resolve_config_paths
    from common.operator_commands import OperatorCommand
    from tools.roi_live_trial import Agent, selected_mode, wait_mode
    net = load_config_bundle(resolve_config_paths("configs/base")).data["net"]
    ctx = zmq.Context()
    agent = Agent(ctx, net["zmq_operator_command"])
    state = agent.state()
    found, found_selection = selected_mode(state), state.get("selection_mode")

    def renderer(message):
        sock = ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 5000)
        sock.connect("tcp://127.0.0.1:25562")
        try:
            sock.send_string(json.dumps(dict(type="SimUplinkCapture", **message)))
            return json.loads(sock.recv())
        finally:
            sock.close(0)

    truth_sock = ctx.socket(zmq.SUB)
    truth_sock.setsockopt(zmq.SUBSCRIBE, b"")
    truth_sock.setsockopt(zmq.RCVHWM, 16384)
    truth_sock.setsockopt(zmq.LINGER, 0)
    truth_sock.connect(TRUTH)
    truth, started = {}, None
    try:
        for _ in range(3):
            agent.send(OperatorCommand("set_mode", mode="sim", scene=args.scene))
            try:
                wait_mode(agent, "sim", args.scene, timeout_s=40)
                break
            except RuntimeError as exc:
                print("retry:", exc, flush=True)
                time.sleep(2)
        agent.send(OperatorCommand("selection_mode", mode="planner"))
        time.sleep(3)
        started = renderer(dict(on=True, name=args.name))
        if not started.get("ok"):
            raise RuntimeError(f"capture refused: {started}")
        end = time.monotonic() + args.seconds
        while time.monotonic() < end:
            if truth_sock.poll(50):
                while True:
                    try:
                        m = truth_sock.recv_json(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    if m.get("type") == "sim_seed_truth_v1" and m.get("scene") == args.scene:
                        truth[m["frame_id"]] = dict(source_time_ns=m["source_time_ns"], boxes=m["boxes"], ids=m.get("ids") or [])
    finally:
        stopped = renderer(dict(on=False)) if started and started.get("ok") else None
        if found_selection in ("planner", "operator"):
            agent.send(OperatorCommand("selection_mode", mode=found_selection))
        if found and found[0]:
            agent.send(OperatorCommand("set_mode", mode=found[0], scene=found[1]))
    directory = Path(stopped["summary"]["path"])
    index = [json.loads(line) for line in (directory / "index.jsonl").read_text().splitlines()]
    matched = 0
    with open(directory / "truth.jsonl", "w") as out:
        for row in index:
            t = truth.get(row["frame_id"])
            ok = t is not None and t["source_time_ns"] == row["source_time_ns"]
            matched += ok
            out.write(json.dumps(dict(frame_id=row["frame_id"], boxes=t["boxes"] if ok else None,
                                      ids=t["ids"] if ok else None)) + "\n")
    print(json.dumps(dict(path=str(directory), access_units=len(index), truth_matched=matched,
                          bytes=stopped["summary"]["bytes"], truncated=stopped["summary"].get("truncated"))))
    return 0


def record(args) -> int:
    import zmq
    from common.config import load_config_bundle, resolve_config_paths
    from common.operator_commands import OperatorCommand
    from tools.roi_live_trial import Agent, selected_mode, wait_mode
    net = load_config_bundle(resolve_config_paths("configs/base")).data["net"]
    ctx = zmq.Context()
    agent = Agent(ctx, net["zmq_operator_command"])
    state = agent.state()
    found, found_selection = selected_mode(state), state.get("selection_mode")
    socks = {}
    for name, endpoint in (("truth", TRUTH), ("perception", net["zmq_perception_v2"]), ("pose", net["zmq_gimbal_state"])):
        s = ctx.socket(zmq.SUB)
        s.setsockopt(zmq.SUBSCRIBE, b"")
        s.setsockopt(zmq.RCVHWM, 8192)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(endpoint)
        socks[name] = s
    poller = zmq.Poller()
    for s in socks.values():
        poller.register(s, zmq.POLLIN)
    truth, frames, activity = OrderedDict(), [], []
    report = dict(started=time.strftime("%Y-%m-%dT%H:%M:%S"), seconds=args.seconds)
    try:
        for _ in range(3):
            agent.send(OperatorCommand("set_mode", mode="sim", scene="swarm"))
            try:
                wait_mode(agent, "sim", "swarm", timeout_s=40)
                break
            except RuntimeError as exc:
                print("retry:", exc, flush=True)
                time.sleep(2)
        agent.send(OperatorCommand("selection_mode", mode="planner"))
        time.sleep(3)
        end = time.monotonic() + args.seconds
        while time.monotonic() < end:
            events = dict(poller.poll(50))
            if socks["truth"] in events:
                while True:
                    try:
                        m = socks["truth"].recv_json(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    if m.get("type") == "sim_seed_truth_v1" and m.get("scene") == "swarm":
                        truth[(m["frame_id"], m["source_time_ns"])] = (m["boxes"], m.get("ids") or [])
                while len(truth) > 4000:
                    truth.popitem(last=False)
            if socks["pose"] in events:
                while True:
                    try:
                        m = socks["pose"].recv_json(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    reason = ((m.get("state") or {}).get("control_activity") or {}).get("reason")
                    if reason:
                        activity.append((time.monotonic(), reason))
            if socks["perception"] in events:
                while True:
                    try:
                        m = json.loads(socks["perception"].recv(zmq.NOBLOCK))
                    except zmq.Again:
                        break
                    snap = m.get("snapshot") or m
                    if "tracks" not in snap:
                        continue
                    f = snap["frame"]
                    sel = (snap.get("selection") or {}).get("track_id")
                    frames.append(dict(t=time.monotonic(), frame_id=f["frame_id"], source_time_ns=f["source_time_ns"],
                                       selected=sel, detections=len(snap.get("detections") or []),
                                       tracks=[dict(id=t["track_id"], box=[t["box"][k] for k in "xywh"],
                                                    missed=t["missed_frames"], conf=round(t["confidence"], 3))
                                               for t in snap["tracks"]]))
        joined = []
        for fr in frames:
            key = (fr["frame_id"], fr["source_time_ns"])
            if key in truth:
                boxes, ids = truth[key]
                joined.append(dict(fr, truth_boxes=boxes, truth_ids=ids))
        report.update(frames=len(frames), joined=len(joined), rows=joined,
                      activity=[(round(t, 3), r) for t, r in activity])
    finally:
        if found_selection in ("planner", "operator"):
            agent.send(OperatorCommand("selection_mode", mode=found_selection))
        if found and found[0]:
            report["restored"] = agent.send(OperatorCommand("set_mode", mode=found[0], scene=found[1])).get("ok")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report) + "\n")
        print(json.dumps({k: report.get(k) for k in ("frames", "joined", "restored")}), flush=True)
    return 0


GATES = ((0.0, 51), (0.1, 51), (0.2, 51), (0.2, 30), (0.3, 30), (0.3, 51), (0.4, 30), (0.2, 120), (0.3, 120), (0.2, 300), (0.2, 600))


def analyze(path: Path, gates=GATES) -> dict:
    rec = json.loads(Path(path).read_text())
    return analyze_rows(rec["rows"], rec.get("activity", []), gates)


def analyze_rows(rows, activity, gates=GATES) -> dict:
    """Score rows (truth_boxes, tracks, selected) — shared with tools/nvdcf_replay_bench.py."""
    out = dict(frames=len(rows))
    # Drone frames and what covers them.
    drone_frames = detected = 0
    missed_by_yolo = []  # (row index, drone index, matched coasting track or None)
    coast_boxes = []     # (conf, missed, on_drone)
    for r in rows:
        tracks = r["tracks"]
        m = match(r["truth_boxes"], tracks)
        on = set(m.values())
        for i in range(len(r["truth_boxes"])):
            drone_frames += 1
            j = m.get(i)
            if j is not None and tracks[j]["missed"] == 0:
                detected += 1
            else:
                missed_by_yolo.append(None if j is None else (tracks[j]["conf"], tracks[j]["missed"]))
        for j, t in enumerate(tracks):
            if t["missed"] > 0:
                coast_boxes.append((t["conf"], t["missed"], j in on))
    out.update(drone_frames=drone_frames, detected=detected, yolo_missed=len(missed_by_yolo))
    sweep = []
    for c, a in gates:
        bridged = sum(1 for x in missed_by_yolo if x is not None and x[0] >= c and x[1] <= a)
        published = [b for b in coast_boxes if b[0] >= c and b[1] <= a]
        ghosts = sum(1 for b in published if not b[2])
        sweep.append(dict(min_confidence=c, max_age_frames=a, bridged=bridged,
                          bridged_share=round(bridged / max(1, len(missed_by_yolo)), 3),
                          coasting_published=len(published), ghosts=ghosts,
                          ghost_share=round(ghosts / max(1, len(published)), 3)))
    out["gates"] = sweep
    # Acting on coasting selections.
    sel_rows = [r for r in rows if r["selected"] is not None]
    coasting_sel, aim = 0, {"detected": [], "coasting": []}
    for r in sel_rows:
        t = next((t for t in r["tracks"] if t["id"] == r["selected"]), None)
        if t is None:
            continue
        kind = "coasting" if t["missed"] > 0 else "detected"
        coasting_sel += kind == "coasting"
        m = match(r["truth_boxes"], r["tracks"])
        idx = next((i for i, j in m.items() if r["tracks"][j]["id"] == r["selected"]), None)
        if idx is not None:
            cx, cy = _centre(r["truth_boxes"][idx])
            aim[kind].append(math.hypot(cx - WIDTH / 2, cy - HEIGHT / 2))
    acts = Counter(reason for _, reason in activity)
    q = lambda v, p: round(sorted(v)[int(p * (len(v) - 1))], 1) if v else None  # noqa: E731
    out["selection"] = dict(
        frames_with_selection=len(sel_rows), selected_coasting=coasting_sel,
        aim_error_px_detected=dict(n=len(aim["detected"]), p50=q(aim["detected"], .5), p90=q(aim["detected"], .9)),
        aim_error_px_coasting=dict(n=len(aim["coasting"]), p50=q(aim["coasting"], .5), p90=q(aim["coasting"], .9)),
        mount_activity=dict(acts))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--seconds", type=float, default=180)
    r.add_argument("--output", type=Path, required=True)
    c = sub.add_parser("capture")
    c.add_argument("--seconds", type=float, default=120)
    c.add_argument("--name", required=True)
    c.add_argument("--scene", choices=("swarm", "fast", "single"), default="swarm")
    a = sub.add_parser("analyze")
    a.add_argument("recording", type=Path)
    args = p.parse_args(argv)
    if args.cmd == "record":
        return record(args)
    if args.cmd == "capture":
        return capture(args)
    print(json.dumps(analyze(args.recording), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
