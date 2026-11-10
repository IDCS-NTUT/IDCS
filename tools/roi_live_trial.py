"""Back-to-back live SIM ROI locks on a moving target; no panel, serial or motor APIs.

Selects Simulator with the given scene (default Fast target) through the
operator agent, switches tracking to ROI, then repeats: open the ROI
selection, seed a lock on an exact cached frame with an operator-sized box
(96x72, centre jittered +-8 px like tools.roi_bench) on the target's SIM box
for that frame, hold it while the SIM mount follows, release. A lock "lost" is
the runtime ending it before release. The SIM box comes from the renderer's
loopback seed-truth channel (pc.sim_runtime --seed-truth-bind): it stands in
for the operator's eye at the seed and scores the tracked box afterwards; the
tracker itself only ever sees video (AGENTS.md exception, 2026-11-07). The
mode found at start is restored at the end.

Run from the PC while nobody uses the panel, menu or PC windows. The per-frame
evidence stays on the Jetson (/var/lib/idcs/visual-lock/seamless/sim/).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import OrderedDict
import uuid
from pathlib import Path

import zmq

from common.config import load_config_bundle, resolve_config_paths
from common.operator_commands import OperatorCommand
from common.perception import perception_snapshot_from_json
from common.visual_roi_seed import VisualRoiMode, VisualRoiRelease, VisualRoiSeed, VisualRoiSelect

OPERATOR_BOX = (96, 72)
SOURCE_CLOCK = "pc_monotonic"
# A following mount must be actively applying the ROI lock for at least half
# of its observed activity ticks.  Tracking and bounded tracker coasting are
# both legitimate following states; clock/capture qualification holds are not.
MOUNT_TRACKING_MIN_FRACTION = .5
MOUNT_TRACKING_REASONS = frozenset(("tracking", "coasting"))


class Agent:
    """Blocking REQ client for the operator agent (one request at a time)."""

    def __init__(self, ctx, endpoint):
        self.ctx, self.endpoint = ctx, endpoint
        self._open()

    def _open(self):
        self.sock = self.ctx.socket(zmq.REQ)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.setsockopt(zmq.RCVTIMEO, 3000)
        self.sock.connect(self.endpoint)

    def send(self, command: OperatorCommand) -> dict:
        self.sock.send_string(command.to_json())
        try:
            return json.loads(self.sock.recv())
        except zmq.Again:
            self.sock.close(0)
            self._open()
            return dict(ok=False, message="operator agent not answering")

    def state(self) -> dict:
        return self.send(OperatorCommand("status")).get("state") or {}


def selected_mode(state):
    return state.get("mode"), state.get("sim_scene")


def operator_box(truth, width, height, rng, jitter_px):
    """[x, y, w, h] normalized truth -> jittered operator box in pixels."""
    cx = (truth[0] + truth[2] / 2) * width + rng.uniform(-jitter_px, jitter_px)
    cy = (truth[1] + truth[3] / 2) * height + rng.uniform(-jitter_px, jitter_px)
    w, h = OPERATOR_BOX
    return (int(round(min(max(cx - w / 2, 0), width - w))),
            int(round(min(max(cy - h / 2, 0), height - h))), w, h)


class Streams:
    def __init__(self, ctx, net, truth_endpoint):
        self.identity = ctx.socket(zmq.SUB)
        self.perception = ctx.socket(zmq.SUB)
        self.truth = ctx.socket(zmq.SUB)
        self.pose = ctx.socket(zmq.SUB)  # the SIM mount's pose, as the renderer reads it
        for sock, endpoint in ((self.identity, net["zmq_return_frame_identity"]),
                               (self.perception, net["zmq_perception_v2"]), (self.truth, truth_endpoint),
                               (self.pose, net["zmq_gimbal_state"])):
            sock.setsockopt(zmq.SUBSCRIBE, b"")
            sock.setsockopt(zmq.RCVHWM, 512)
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(endpoint)
        self.push = ctx.socket(zmq.PUSH)
        self.push.setsockopt(zmq.LINGER, 0)
        self.push.setsockopt(zmq.SNDHWM, 4)
        self.push.setsockopt(zmq.IMMEDIATE, 1)
        self.push.setsockopt(zmq.SNDTIMEO, 2000)
        self.push.connect(net["zmq_visual_roi_seed"])
        self.poller = zmq.Poller()
        for sock in (self.identity, self.perception, self.truth, self.pose):
            self.poller.register(sock, zmq.POLLIN)
        self.poses = []  # (pan, tilt, control activity reason) since the last take
        self.status = None  # (message, monotonic s)
        self.frame = None  # newest return-frame identity (message, monotonic s)
        self.snapshots = []  # every perception snapshot since the last take
        self.terminal = []  # status messages naming a terminal request/selection
        self.results = []
        self.boxes = OrderedDict()  # (session, frame_id, source_time_ns) -> seed-truth message

    def pump(self, timeout_ms=20):
        events = dict(self.poller.poll(timeout_ms))
        now = time.monotonic()
        if self.truth in events:
            for _ in range(256):
                try:
                    m = self.truth.recv_json(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                if m.get("type") == "sim_seed_truth_v1":
                    self.boxes[(m["source_session"], m["frame_id"], m["source_time_ns"])] = m
            while len(self.boxes) > 8000:  # > 120 s at 60 fps: a whole lock's trace
                self.boxes.popitem(last=False)
        if self.pose in events:
            for _ in range(256):
                try:
                    m = self.pose.recv_json(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                state = m.get("state") or {}
                activity = state.get("control_activity") or {}
                if m.get("type") == "MotionPose" and "pan" in state:
                    self.poses.append((state["pan"], state["tilt"], activity.get("reason")))
            del self.poses[:-4096]
        if self.identity in events:
            for _ in range(256):
                try:
                    message = self.identity.recv_json(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                if message.get("type") == "visual_roi_status_v1":
                    self.status = (message, now)
                    if message.get("terminal_request_id") or message.get("terminal_selection_id"):
                        self.terminal.append((message, now))
                elif message.get("type") == "visual_roi_result_v1":
                    self.results.append((message, now))
                elif "rtp_ssrc" in message:
                    self.frame = (message, now)
        if self.perception in events:
            for _ in range(128):
                try:
                    raw = self.perception.recv(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                self.snapshots.append((perception_snapshot_from_json(raw), now))
            del self.snapshots[:-256]
        return now

    def truth_for(self, session, frame_id, source_time_ns):
        message = self.boxes.get((session, frame_id, source_time_ns))
        return message["boxes"][0] if message and message["boxes"] else None

    def trace_from(self, session, frame_id):
        """Seed-truth messages from the seed frame on: re-renders the lock (roi_bench --from-trace)."""
        return [m for (s, f, _), m in self.boxes.items() if s == session and f >= frame_id]

    def send(self, message):
        self.push.send_json(message)

    def close(self):
        for sock in (self.identity, self.perception, self.truth, self.pose, self.push):
            sock.close(0)


def inside(box, width, height, margin=8):
    x, y, w, h = box[0] * width, box[1] * height, box[2] * width, box[3] * height
    return x >= margin and y >= margin and x + w <= width - margin and y + h <= height - margin


def score(streams, request, record, errors, centres=None):
    """Tracked box centre against the target's SIM box on the same frame."""
    for snap, _ in streams.snapshots:
        frame = snap.frame
        if frame.tracker_session != request.tracker_session or snap.selection is None \
                or snap.selection.policy != "operator_visual_lock":
            continue
        record["selected_frames"] += 1
        track = next((t for t in snap.tracks if t.track_id == snap.selection.track_id), None)
        truth = streams.truth_for(frame.tracker_session, frame.frame_id, frame.source_time_ns)
        if track is None or truth is None:
            record["unscored_frames"] = record.get("unscored_frames", 0) + 1
            continue
        b = track.box
        if centres is not None:
            centres.append(((truth[0] + truth[2] / 2) * frame.width, (truth[1] + truth[3] / 2) * frame.height))
        errors.append(math.dist(((b.x + b.w / 2) * frame.width, (b.y + b.h / 2) * frame.height),
                                ((truth[0] + truth[2] / 2) * frame.width, (truth[1] + truth[3] / 2) * frame.height)))
    streams.snapshots.clear()


def summarize_mount(record, poses, follow=True):
    """Add per-lock mount evidence and reject a supposedly-following still mount."""
    reasons = {}
    for *_, reason in poses:
        reasons[str(reason)] = reasons.get(str(reason), 0) + 1
    activity_ticks = sum(reasons.values())
    tracking_ticks = sum(count for reason, count in reasons.items()
                         if reason in MOUNT_TRACKING_REASONS)
    fraction = tracking_ticks / activity_ticks if activity_ticks else None
    mount = dict(activity=reasons, activity_ticks=activity_ticks,
                 tracking_ticks=tracking_ticks, tracking_fraction=fraction)
    if poses:
        mount.update(pan_deg=[round(math.degrees(min(p[0] for p in poses)), 2),
                              round(math.degrees(max(p[0] for p in poses)), 2)],
                     tilt_deg=[round(math.degrees(min(p[1] for p in poses)), 2),
                               round(math.degrees(max(p[1] for p in poses)), 2)])
    record["mount"] = mount
    if follow and (fraction is None or fraction < MOUNT_TRACKING_MIN_FRACTION):
        record.update(lost=True, reason="mount not tracking")
        record.setdefault("lost_after_s", None)


def mount_failure_streak(locks):
    """Number of consecutive terminal mount-follow failures in *locks*."""
    streak = 0
    for record in reversed(locks):
        if record.get("lost") and record.get("reason") == "mount not tracking":
            streak += 1
        else:
            break
    return streak


def one_lock(streams, args, index, rng):
    """Select, seed, hold, release. Returns the lock's record."""
    record = dict(index=index, acquired=False, lost=False, selected_frames=0)
    errors, centres = [], []
    selecting = request = None
    select_sent = seed_at = release_at = 0.
    started = time.monotonic()
    streams.terminal.clear()
    streams.results.clear()
    try:
        while True:
            now = streams.pump()
            if now - started > args.hold_s + 20:
                record["error"] = "timed out" + ("" if request else " before a seed")
                break
            status = streams.status[0] if streams.status else None
            if selecting is None:
                streams.snapshots.clear()
                if status is None or status.get("source_ready") is not True:
                    continue
                if status.get("source_mode") != "sim" or status.get("roi_capable") is not True:
                    record["error"] = f"normal SIM ROI capability required: {status}"
                    break
                if status.get("roi_active") or status.get("roi_selection_id") is not None:
                    continue  # the previous lock is still winding down
                selecting = VisualRoiSelect(str(uuid.uuid4()), status["tracker_session"], True)
            if now - select_sent >= .1 and release_at == 0.:
                streams.send(selecting.as_message())
                select_sent = now
            for message, _ in streams.terminal:
                if message.get("terminal_selection_id") == selecting.selection_id and request is None:
                    record["error"] = f"selection ended before seed: {message.get('reason')}"
                if request is not None and message.get("terminal_request_id") == request.request_id \
                        and release_at == 0.:
                    record.update(lost=True, lost_after_s=round(now - seed_at, 3), reason=message.get("reason"))
            for message, _ in streams.results:
                if request is not None and message.get("request_id") == request.request_id:
                    if message.get("accepted") is True:
                        record["acquired"] = True
                    elif message.get("accepted") is False and release_at == 0.:
                        record.update(lost=True, lost_after_s=round(now - seed_at, 3), reason=message.get("reason"))
            streams.terminal.clear()
            streams.results.clear()
            if request is not None:
                score(streams, request, record, errors, centres)
            if "error" in record or record["lost"]:
                break
            if request is None:
                streams.snapshots.clear()
                current, seen = streams.frame if streams.frame else ({}, 0.)
                if (status is None or now - streams.status[1] > .25 or now - seen > .1
                        or status.get("roi_cache_enabled") is not True or status.get("roi_cache_frames", 0) < 3
                        or status.get("roi_selection_id") != selecting.selection_id
                        or current.get("tracker_session") != status.get("tracker_session")
                        or current.get("source_clock_domain") != SOURCE_CLOCK):
                    continue
                width, height = current.get("width", 1280), current.get("height", 720)
                truth = streams.truth_for(current["tracker_session"], current["frame_id"], current["source_time_ns"])
                if truth is None or not inside(truth, width, height):
                    record["seed_waits"] = record.get("seed_waits", 0) + 1
                    continue  # no SIM box for this frame yet, or the target is at the edge
                x, y, w, h = operator_box(truth, width, height, rng, args.jitter)
                request = VisualRoiSeed.from_mapping(dict(type="visual_roi_seed_v1",
                    request_id=str(uuid.uuid4()), tracker_session=current["tracker_session"],
                    frame_id=current["frame_id"], source_time_ns=current["source_time_ns"],
                    source_clock_domain=current["source_clock_domain"], width=width, height=height,
                    x=x, y=y, w=w, h=h))
                streams.send(request.as_message())
                streams.poses.clear()
                seed_at = now
                record.update(request_id=request.request_id, frame_id=current["frame_id"], box=[x, y, w, h],
                              target_px=[round(truth[2] * width, 1), round(truth[3] * height, 1)])
                continue
            if release_at == 0.:
                if now - seed_at >= args.hold_s:
                    held_poses = list(streams.poses)
                    streams.send(VisualRoiRelease(request.request_id, request.tracker_session).as_message())
                    release_at = now
                continue
            if status is not None and streams.status[1] > release_at and status.get("roi_active") is not True:
                record["release_ms"] = round((now - release_at) * 1000)  # ROI mode: no detector to return to
                break
            if now - release_at > 5:
                record["error"] = "ROI still active 5 s after release"
                break
    finally:
        if request is not None and release_at == 0.:
            try:
                streams.send(VisualRoiRelease(request.request_id, request.tracker_session).as_message())
            except zmq.ZMQError:
                record["release_delivery_failed"] = True
        if selecting is not None:
            try:
                streams.send(VisualRoiSelect(selecting.selection_id, selecting.tracker_session, False).as_message())
            except zmq.ZMQError:
                record["selection_cancel_delivery_failed"] = True
    # Pose collection starts exactly with the seed, and stays available for
    # tracker losses too (the former held_poses snapshot missed both cases).
    summarize_mount(record, streams.poses, args.follow)
    if errors:
        ordered = sorted(errors)
        record["error_px"] = dict(n=len(errors), p50=round(statistics.median(errors), 1),
                                  p95=round(ordered[int(.95 * (len(errors) - 1))], 1), max=round(ordered[-1], 1),
                                  over_24=sum(e > 24 for e in errors))
        # Where the target sat in the image: a following camera keeps it near the middle.
        record["target_centre_px"] = dict(
            x=[round(min(c[0] for c in centres)), round(max(c[0] for c in centres))],
            y=[round(min(c[1] for c in centres)), round(max(c[1] for c in centres))])
    if request is not None and args.traces is not None:
        args.traces.mkdir(parents=True, exist_ok=True)
        rows = streams.trace_from(request.tracker_session, request.frame_id)
        head = dict(type="roi_live_lock_v1", index=index, request=request.as_message(), record=record)
        (args.traces / f"lock-{index:03}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in [head, *rows]), encoding="utf-8")
    return record


class Capture:
    """Asks pc.sim_runtime (loopback) to copy the exact sent H.264 per lock."""

    def __init__(self, ctx, endpoint, prefix):
        self.ctx, self.endpoint, self.prefix = ctx, endpoint, prefix

    def _send(self, message):
        sock = self.ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 3000)
        try:
            sock.connect(self.endpoint)
            sock.send_string(json.dumps(dict(type="SimUplinkCapture", **message)))
            return json.loads(sock.recv())
        except zmq.Again:
            return dict(ok=False, error="renderer not answering")
        finally:
            sock.close(0)

    def start(self, index):
        return self._send(dict(on=True, name=f"{self.prefix}-lock-{index:03}"))

    def stop(self):
        return self._send(dict(on=False))


def set_processing(streams, mode, timeout_s=10):
    """Switch tracking (yolo|roi) as the Pi's toggle does; returns when status shows it."""
    deadline = time.monotonic() + timeout_s
    command = None
    while time.monotonic() < deadline:
        streams.pump()
        if streams.status is None:
            continue
        status = streams.status[0]
        if status.get("processing_mode") == mode:
            return
        if command is None and type(status.get("mode_revision")) is int and status.get("tracker_session"):
            command = VisualRoiMode(str(uuid.uuid4()), status["tracker_session"], mode, status["mode_revision"])
            streams.send(command.as_message())
        if command is not None and status.get("mode_command_id") == command.command_id \
                and status.get("mode_accepted") is False:
            raise RuntimeError(f"processing {mode} refused: {status.get('mode_reason') or status}")
    raise RuntimeError(f"processing {mode} not applied within {timeout_s} s")


def wait_mode(agent, mode, scene, timeout_s=90):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        state = agent.state()
        runtime = state.get("runtime") or {}
        selection = runtime.get("selection") or {}
        # The runtime selection, not the agent's sim_scene (which can lag it).
        if (selection.get("source"), selection.get("scene")) == (mode, scene) and runtime.get("busy") is None \
                and not runtime.get("inhibited") and runtime.get("error") is None:
            return state
        time.sleep(.5)
    raise RuntimeError(f"mode {mode}/{scene} not ready within {timeout_s} s")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--locks", type=int, default=20)
    p.add_argument("--hold-s", type=float, default=10.)
    p.add_argument("--gap-s", type=float, default=3., help="detector time between locks")
    p.add_argument("--scene", choices=("single", "fast"), default="fast")
    p.add_argument("--follow", action=argparse.BooleanOptionalAction, default=True,
                   help="require mount tracking/coasting for >= 50%% of activity ticks (default: true)")
    p.add_argument("--jitter", type=float, default=8., help="operator box centre offset, +-px")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--truth", default="tcp://127.0.0.1:25573", help="pc.sim_runtime --seed-truth-bind")
    p.add_argument("--traces", type=Path, help="directory for each lock's seed-truth trace (for roi_bench)")
    p.add_argument("--capture", action="store_true",
                   help="copy each lock's exact sent H.264 (pc.sim_runtime --capture-root) for roi_bench replay")
    p.add_argument("--renderer", default="tcp://127.0.0.1:25562", help="pc.sim_runtime --commands")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("choose a new report path")
    if not 1 <= args.locks <= 200 or not 1 <= args.hold_s <= 120:
        p.error("locks 1..200, hold 1..120 s")
    net = load_config_bundle(resolve_config_paths("configs/base")).data["net"]
    ctx = zmq.Context()
    agent = Agent(ctx, net["zmq_operator_command"])
    found = selected_mode(agent.state())
    report = dict(type="RoiLiveTrial", started_wall_s=time.time(), scene=args.scene, hold_s=args.hold_s,
                  mode_found=list(found), locks=[])
    streams = None
    rng = random.Random(args.seed)
    try:
        reply = agent.send(OperatorCommand("set_mode", mode="sim", scene=args.scene))
        if not reply.get("ok"):
            raise RuntimeError(f"set_mode refused: {reply.get('message')}")
        wait_mode(agent, "sim", args.scene)
        streams = Streams(ctx, net, args.truth)
        settle = time.monotonic() + 5
        while time.monotonic() < settle:
            streams.pump()
        set_processing(streams, "roi")
        capture = Capture(ctx, args.renderer, args.output.stem + time.strftime("-%Y%m%d-%H%M%S")) \
            if args.capture else None
        for index in range(args.locks):
            # The gap comes first, so a capture begins at a keyframe (GOP 0.5 s) before the seed.
            started = None if capture is None else capture.start(index)
            gap_end = time.monotonic() + (max(args.gap_s, 1.) if capture else args.gap_s if index else 0.)
            while time.monotonic() < gap_end:
                streams.pump()
            record = one_lock(streams, args, index, rng)
            if capture is not None:
                record["capture"] = dict(start=started, stop=capture.stop())
            report["locks"].append(record)
            print(json.dumps(record), flush=True)
            if "error" in record and record["error"].startswith("normal SIM"):
                break
            if mount_failure_streak(report["locks"]) >= 2:
                report["stopped_early"] = "2 consecutive locks failed: mount not tracking"
                break
    except KeyboardInterrupt:
        report["error"] = "interrupted"
    except Exception as exc:
        report["error"] = str(exc)
    finally:
        if streams is not None:
            streams.close()
        mode, scene = found
        if mode in ("camera", "sim", "standby"):
            report["mode_restored"] = agent.send(OperatorCommand("set_mode", mode=mode, scene=scene)).get("ok")
        locks = report["locks"]
        held = [r for r in locks if r["acquired"] and not r["lost"]]
        tracking_fractions = [r["mount"]["tracking_fraction"] for r in locks
                              if r.get("mount", {}).get("tracking_fraction") is not None]
        report["summary"] = dict(
            locks=len(locks), acquired=sum(r["acquired"] for r in locks), lost=sum(r["lost"] for r in locks),
            held=len(held),
            errors=sum("error" in r for r in locks),
            held_s=round(sum(r.get("lost_after_s", args.hold_s) for r in held), 1),
            reasons=sorted({r.get("reason") for r in locks if r["lost"]} - {None}),
            mount_failed=sum(r.get("reason") == "mount not tracking" for r in locks),
            mount_tracking_min_fraction_required=MOUNT_TRACKING_MIN_FRACTION,
            mount_tracking_fraction_min=min(tracking_fractions, default=None),
            error_p95_max=max((r["error_px"]["p95"] for r in locks if "error_px" in r), default=None),
            error_max=max((r["error_px"]["max"] for r in locks if "error_px" in r), default=None),
            frames_over_24px=sum(r["error_px"]["over_24"] for r in locks if "error_px" in r))
        report["elapsed_s"] = time.time() - report["started_wall_s"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        agent.sock.close(0)
        ctx.term()
        print(json.dumps(report["summary"]))
    return int("error" in report or report["summary"]["lost"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
