"""ROI fast-target bench: render SIM clips with truth, replay them through the tracker.

Two steps, no motors and no running service involved:

``render`` (PC, OpenGL): the SIM Fast target scene at 60 fps, with the camera held (as while
the operator selects and locks in MANUAL) or following the target the way the SIM mount does (P control on the target's
bearing, delayed like the live loop, rate and acceleration limits, the
measured F6 speed steps, the fitted first-order lag). The frames go through
the streamer's own H.264 settings (nvh264enc, 8 Mbps SIM profile, GOP 30, no
B-frames), because the live tracker sees decoded video, not clean renders.
Writes ``clip.h264`` (Annex-B, one access unit per frame) and ``truth.jsonl``
(target box and camera pose per frame). Truth is for scoring only.

``replay`` (Jetson, the reviewed native tracker): decodes the clip with
nvv4l2decoder and runs operator locks through ``VisualLockSession`` as the
resident ROI path does (``jetson.deepstream.roi_runtime``): the operator box
(96x72 around the target, jittered) is placed on frame N, the lock request
arrives with live frame N+delay, acquisition runs over the cached frames
N..N+delay with the chosen catch-up policy, live tracking resumes
``resume_gap`` frames later (acquisition blocks the video), then every frame
(optionally skipping one in ``skip_every``). A lock ends when the tracker
reports lost or after ``max_frames``; the next starts ``spacing`` frames on.
Timing is emulated from frame counts, so a busy GPU changes cost, not results.

Scores per lock: acquired, frames tracked, centre error against truth.

    python tools/roi_bench.py render --output DIR [--seconds 40]
    python tools/roi_bench.py replay --clip DIR --library build/visual-lock/libidcs_visual_lock.so \\
        --output result.json [--catchup bounded|every]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from collections import deque
from pathlib import Path

W, H, FPS = 1280, 720, 60
FRAME_NS = round(1e9 / FPS)
OPERATOR_BOX = (96, 72)  # rpi.display.roi_editor "Medium", the default box size


# --- render (PC) -----------------------------------------------------------------------------

def _scene():
    """(sim section, SIM video profile) of the Fast target scene."""
    import yaml
    document = yaml.safe_load(Path("configs/sim/v2_scene.yaml").read_text())
    base = document["sim"]
    fast = yaml.safe_load(Path("configs/sim/target_fast.yaml").read_text())["sim"]
    base["scene"] = dict(base["scene"], targets=fast["scene"]["targets"])  # the target list replaces
    video = document["video"]
    return base, video["profiles"][video["active_profile"]]


def _target_centre(camera, index):
    snapshot = camera.build_ground_truth_snapshot(index, index * FRAME_NS)
    if not snapshot.tracks:
        return None, None
    box = snapshot.tracks[0].box
    return ((box.x + box.w / 2) * W, (box.y + box.h / 2) * H), box


class FollowingMount:
    """The SIM mount's behaviour, from truth: what the camera does while tracking."""

    def __init__(self, fx, fy, *, kp=5.9, delay_frames=6, rate_limit=.8, accel_limit=4.,
                 tau=(.006, .029), signs=(1., 1.)):
        from common.gimbal.f6_speed import f6_level_for_rate, f6_level_speed_rad_s
        self._level, self._speed = f6_level_for_rate, f6_level_speed_rad_s
        self.fx, self.fy, self.kp, self.rate_limit, self.accel_limit = fx, fy, kp, rate_limit, accel_limit
        self.tau, self.signs = tau, signs
        self.errors = deque([(0., 0.)] * delay_frames, maxlen=delay_frames + 1)
        self.command = [0., 0.]
        self.rate = [0., 0.]

    def step(self, centre, pose, dt):
        if centre is None:
            error = (0., 0.)  # nothing seen: hold (the controller coasts, then idles)
        else:
            error = (math.atan((centre[0] - W / 2) / self.fx), math.atan((centre[1] - H / 2) / self.fy))
        self.errors.append(error)
        delayed = self.errors[0]
        position = [pose["pan"], pose["tilt"]]
        for axis in (0, 1):
            wanted = max(-self.rate_limit, min(self.rate_limit, self.kp * delayed[axis] * self.signs[axis]))
            step = self.accel_limit * dt
            self.command[axis] += max(-step, min(step, wanted - self.command[axis]))
            actual = self._speed(self._level(self.command[axis], 1.0, self.rate_limit), 1.0)
            self.rate[axis] += (actual - self.rate[axis]) * (1 - math.exp(-dt / self.tau[axis]))
            position[axis] += self.rate[axis] * dt
        return dict(pan=position[0], tilt=position[1], pan_rate=self.rate[0], tilt_rate=self.rate[1])


def _signs(camera):
    """Which way a positive pan/tilt moves the target in the image (probe, no rendering)."""
    base = camera.get_pose()
    centre, _ = _target_centre(camera, 0)
    signs = []
    for key, axis in (("pan", 0), ("tilt", 1)):
        camera.apply_cam_state(**dict(base, **{key: base[key] + .02}))
        moved, _ = _target_centre(camera, 0)
        camera.apply_cam_state(**base)
        # Following means turning toward the target: the sign that moves it back to centre.
        signs.append(1. if (moved[axis] - centre[axis]) < 0 else -1.)
    return tuple(signs)


class H264File:
    """appsrc -> the streamer's nvh264enc settings -> Annex-B access units in a file."""

    def __init__(self, path, bitrate_kbps):
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        self.Gst = Gst
        self.pipeline = Gst.parse_launch(
            f"appsrc name=src format=time block=true is-live=false "
            f"caps=video/x-raw,format=BGR,width={W},height={H},framerate={FPS}/1 ! videoconvert ! "
            "video/x-raw,format=NV12,colorimetry=bt709,interlace-mode=progressive,chromasite=mpeg2 ! "
            f"nvh264enc preset=low-latency-hq zerolatency=true rc-mode=cbr bframes=0 gop-size=30 bitrate={bitrate_kbps} ! "
            "h264parse config-interval=-1 ! video/x-h264,stream-format=byte-stream,alignment=au ! "
            f"filesink location={path}")
        self.src = self.pipeline.get_by_name("src")
        self.pipeline.set_state(Gst.State.PLAYING)
        self.count = 0

    def write(self, image):
        buffer = self.Gst.Buffer.new_wrapped(image.tobytes())
        buffer.pts = buffer.dts = self.count * FRAME_NS
        buffer.duration = FRAME_NS
        if self.src.emit("push-buffer", buffer) != self.Gst.FlowReturn.OK:
            raise RuntimeError("encoder refused a frame")
        self.count += 1

    def close(self):
        self.src.emit("end-of-stream")
        bus = self.pipeline.get_bus()
        message = bus.timed_pop_filtered(30 * self.Gst.SECOND,
                                         self.Gst.MessageType.EOS | self.Gst.MessageType.ERROR)
        self.pipeline.set_state(self.Gst.State.NULL)
        if message is None or message.type != self.Gst.MessageType.EOS:
            raise RuntimeError("encoder did not finish")


def render_trace(args):
    """Re-render a live lock exactly: each row's scene frame at the pose the live renderer used."""
    from pc.sim_camera import SimCamera
    config, profile = _scene()
    lines = args.from_trace.read_text().splitlines()
    head, rows = json.loads(lines[0]), [json.loads(line) for line in lines[1:]]
    if head.get("type") != "roi_live_lock_v1" or not rows:
        raise ValueError("not a tools.roi_live_trial lock trace")
    args.output.mkdir(parents=True, exist_ok=False)
    camera = SimCamera(W, H, renderer_name="opengl", renderer_opts=config["renderer_opts"],
                       scene=config["scene"], camera=config["camera"], fps_hz=float(FPS))
    video = H264File(args.output / "clip.h264", int(profile["bitrate_kbps"]))
    out, mismatch = [], 0.
    try:
        for index, row in enumerate(rows):
            camera._frame_id = row["scene_frame"] - 1
            camera.apply_cam_state(pan=row["pose"][0], tilt=row["pose"][1])
            ok, image = camera.next_frame()
            if not ok or camera._renderer._gl is None:
                raise RuntimeError("OpenGL rendering unavailable; no CPU fallback accepted")
            video.write(image)
            _, box = _target_centre(camera, index)
            box = None if box is None else [box.x * W, box.y * H, box.w * W, box.h * H]
            live = [v * s for v, s in zip(row["boxes"][0], (W, H, W, H))] if row["boxes"] else None
            if box is not None and live is not None:
                mismatch = max(mismatch, max(abs(a - b) for a, b in zip(box, live)))
            out.append(dict(index=index, live_frame_id=row["frame_id"], source_time_ns=row["source_time_ns"],
                            pose=dict(pan=row["pose"][0], tilt=row["pose"][1]), box=box))
    finally:
        video.close()
    if mismatch > 1.:
        raise RuntimeError(f"re-rendered target box differs from the live one by {mismatch:.2f} px")
    (args.output / "truth.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    (args.output / "clip.json").write_text(json.dumps(dict(
        kind="roi_bench_clip_v1", frames=len(out), fps=FPS, resolution=[W, H], live=head,
        source=str(args.from_trace), truth_mismatch_px=round(mismatch, 3),
        encoder=f"nvh264enc cbr {profile['bitrate_kbps']} kbps gop 30 bframes 0"), indent=2) + "\n")
    print(json.dumps(dict(frames=len(out), truth_mismatch_px=round(mismatch, 3))))
    return 0


def capture_clip(args):
    """A live lock's clip from the exact access units the PC sent (tools.roi_live_trial --capture).

    Bit-exact live input: the re-render reproduces the scene and pose but not
    the live encoder's state and timing. Target boxes come from the trace.
    """
    lines = args.from_trace.read_text().splitlines()
    head, rows = json.loads(lines[0]), [json.loads(line) for line in lines[1:]]
    if head.get("type") != "roi_live_lock_v1":
        raise ValueError("not a tools.roi_live_trial lock trace")
    traced = {row["frame_id"]: row for row in rows}
    index = [json.loads(line) for line in (args.capture / "index.jsonl").read_text().splitlines()]
    if not index or not index[0]["keyframe"] or any(r["frame_id"] is None for r in index):
        raise ValueError("capture must start at a keyframe and name every frame")
    if head["request"]["frame_id"] not in {r["frame_id"] for r in index}:
        raise ValueError("the capture does not contain the seed frame")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "clip.h264").write_bytes((args.capture / "clip.h264").read_bytes())
    out = []
    for i, r in enumerate(index):
        row = traced.get(r["frame_id"])
        box = None if row is None or not row["boxes"] else [v * s for v, s in zip(row["boxes"][0], (W, H, W, H))]
        out.append(dict(index=i, live_frame_id=r["frame_id"], source_time_ns=r["source_time_ns"],
                        pose=None if row is None else dict(pan=row["pose"][0], tilt=row["pose"][1]), box=box))
    (args.output / "truth.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    (args.output / "clip.json").write_text(json.dumps(dict(
        kind="roi_bench_clip_v1", frames=len(out), fps=FPS, resolution=[W, H], live=head,
        source=str(args.from_trace), capture=str(args.capture), encoder="live uplink capture"), indent=2) + "\n")
    print(json.dumps(dict(frames=len(out), traced=sum(r["box"] is not None for r in out))))
    return 0


def render(args):
    import cv2
    from pc.sim_camera import SimCamera
    if args.capture is not None:
        if args.from_trace is None:
            raise SystemExit("--capture needs --from-trace (the target boxes)")
        return capture_clip(args)
    if args.from_trace is not None:
        return render_trace(args)
    config, profile = _scene()
    if (profile["width"], profile["height"], profile["fps"]) != (W, H, FPS):
        raise ValueError("the SIM video profile is not 1280x720 at 60 fps")
    args.output.mkdir(parents=True, exist_ok=False)
    bitrate = int(profile["bitrate_kbps"])
    camera = SimCamera(W, H, renderer_name="opengl", renderer_opts=config["renderer_opts"],
                       scene=config["scene"], camera=config["camera"], fps_hz=float(FPS))
    model = camera.get_camera_model_info()
    mount = FollowingMount(model["fx_px"], model["fy_px"], kp=args.kp, delay_frames=args.delay_frames,
                           signs=_signs(camera))
    video = H264File(args.output / "clip.h264", bitrate)
    rows, speeds, pixels = [], [], hashlib.sha256()
    previous = None
    try:
        for index in range(round(args.seconds * FPS)):
            ok, image = camera.next_frame()
            if not ok or camera._renderer._gl is None:
                raise RuntimeError("OpenGL rendering unavailable; no CPU fallback accepted")
            video.write(image)
            pixels.update(image.tobytes())
            centre, box = _target_centre(camera, index)
            pose = camera.get_pose()
            rows.append(dict(index=index, source_time_ns=index * FRAME_NS, pose=pose,
                             box=None if box is None else [box.x * W, box.y * H, box.w * W, box.h * H]))
            if centre is not None and previous is not None:
                speeds.append(math.dist(centre, previous) * FPS)
            previous = centre
            if index in (0, 300, 600):
                cv2.imwrite(str(args.output / f"frame-{index:04}.png"), image)
            if args.mount == "follow":
                camera.apply_cam_state(**mount.step(centre, pose, 1 / FPS))
    finally:
        video.close()
    (args.output / "truth.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    visible = [r for r in rows if r["box"] is not None]
    info = dict(kind="roi_bench_clip_v1", frames=len(rows), fps=FPS, resolution=[W, H],
                scene="configs/sim/v2_scene.yaml + configs/sim/target_fast.yaml",
                encoder=f"nvh264enc cbr {bitrate} kbps gop 30 bframes 0", pixels_sha256=pixels.hexdigest(),
                mount=dict(mode=args.mount, kp=args.kp, delay_frames=args.delay_frames, rate_limit=.8,
                           accel_limit=4., f6_steps=True, tau_s=[.006, .029], signs=list(mount.signs))
                if args.mount == "follow" else dict(mode="hold"),
                visible_frames=len(visible),
                image_speed_px_s=dict(p50=statistics.median(speeds), p95=sorted(speeds)[int(.95 * len(speeds))],
                                      max=max(speeds)) if speeds else None,
                box_px=dict(w=statistics.median(r["box"][2] for r in visible),
                            h=statistics.median(r["box"][3] for r in visible)) if visible else None)
    (args.output / "clip.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    return 0


# --- replay (Jetson) ----------------------------------------------------------------------------

def decode(path):
    """Decoded RGBA frames, in order, as the live path sees them (nvv4l2decoder)."""
    import gi
    import numpy as np
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    Gst.init(None)
    pipeline = Gst.parse_launch(
        f"filesrc location={path} ! h264parse ! nvv4l2decoder ! nvvidconv ! "
        f"video/x-raw,format=RGBA,width={W},height={H} ! appsink name=sink sync=false max-buffers=4 drop=false")
    sink = pipeline.get_by_name("sink")
    pipeline.set_state(Gst.State.PLAYING)
    try:
        while True:
            sample = sink.emit("try-pull-sample", 10 * Gst.SECOND)
            if sample is None:
                if sink.get_property("eos"):
                    return
                raise RuntimeError("decoder stalled")
            buffer = sample.get_buffer()
            ok, mapped = buffer.map(Gst.MapFlags.READ)
            if not ok:
                raise RuntimeError("decoded frame not readable")
            try:
                image = np.frombuffer(mapped.data, np.uint8, W * H * 4).reshape(H, W, 4).copy()
            finally:
                buffer.unmap(mapped)
            yield image
    finally:
        pipeline.set_state(Gst.State.NULL)


def perception_frame(index):
    from common.perception import PerceptionFrameV2
    t = 1_000_000_000 + index * FRAME_NS
    return PerceptionFrameV2(tracker_session="roi-bench", frame_id=index + 1, source_time_ns=t,
                             observed_time_ns=t + 30_000_000, source_clock_domain="pc_monotonic",
                             observation_clock_domain="jetson_monotonic", source_identity_verified=True,
                             width=W, height=H)


def operator_box(truth_box, rng, jitter_px):
    cx = truth_box[0] + truth_box[2] / 2 + rng.uniform(-jitter_px, jitter_px)
    cy = truth_box[1] + truth_box[3] / 2 + rng.uniform(-jitter_px, jitter_px)
    w, h = OPERATOR_BOX
    x = min(max(cx - w / 2, 0), W - w)
    y = min(max(cy - h / 2, 0), H - h)
    return x, y, w, h


def inside(box, margin=8):
    return box is not None and box[0] >= margin and box[1] >= margin and \
        box[0] + box[2] <= W - margin and box[1] + box[3] <= H - margin


class Lock:
    def __init__(self, seed_index, box):
        self.seed_index, self.operator_box = seed_index, box
        self.acquired = False
        self.reason = None
        self.acquisition_ms = None
        self.acquisition_steps = []
        self.tracked = 0
        self.errors = []
        self.end_index = None
        self.trace = []  # per processed frame, with --trace

    def result(self):
        return dict(seed=self.seed_index, acquired=self.acquired, tracked_frames=self.tracked,
                    end=self.end_index, reason=self.reason, acquisition_ms=self.acquisition_ms,
                    acquisition_steps=self.acquisition_steps, trace=self.trace or None,
                    error_px=None if not self.errors else dict(
                        p50=statistics.median(self.errors), p95=sorted(self.errors)[int(.95 * len(self.errors))],
                        max=max(self.errors)))


def replay(args):
    from common.perception import NormalizedBoxV2
    from jetson.visual_lock.acquisition import acquire_cached
    from jetson.visual_lock.backend import VPIBackend
    from jetson.visual_lock.frame_cache import bounded_catchup
    from jetson.visual_lock.session import VisualLockSession

    info = json.loads((args.clip / "clip.json").read_text())
    truth = [json.loads(line) for line in (args.clip / "truth.jsonl").read_text().splitlines()]
    rng = random.Random(args.seed)
    ring = deque(maxlen=args.delay + 1)
    locks, lock, session = [], None, None
    next_start, resume_at = args.warmup, None
    started = time.monotonic()

    def finish(index, reason):
        nonlocal lock, session, next_start
        lock.end_index, lock.reason = index, reason
        locks.append(lock.result())
        session.close()
        lock = session = None
        next_start = index + args.spacing

    for index, rgba in enumerate(decode(args.clip / "clip.h264")):
        if index >= len(truth):
            break
        ring.append((index, rgba))
        if lock is None:
            seed_index = index - args.delay
            if seed_index < next_start or not inside(truth[seed_index]["box"]):
                continue
            lock = Lock(seed_index, operator_box(truth[seed_index]["box"], rng, args.jitter))
            session = VisualLockSession(lambda w, h: VPIBackend(args.library, w, h))
            cached = [(perception_frame(j), image) for j, image in ring if j >= seed_index]
            if args.catchup == "bounded":
                cached = bounded_catchup(cached, session.lock.gates.max_gap_ns)
            x, y, w, h = lock.operator_box
            began = time.perf_counter()
            acquisition = acquire_cached(session, cached, NormalizedBoxV2(x=x / W, y=y / H, w=w / W, h=h / H))
            lock.acquisition_ms = (time.perf_counter() - began) * 1e3
            lock.acquisition_steps = [dict(frame=s.snapshot.frame.frame_id - 1, state=s.decision.state,
                                           reason=s.decision.reason, ms=round(s.processing_ms, 1))
                                      for s in acquisition.steps]
            if not acquisition.accepted:
                finish(index, acquisition.reason)
                continue
            resume_at = index + args.resume_gap
            continue
        if index < resume_at:
            continue  # the live video moved on while acquisition held the frame callback
        if args.skip_every and (index - resume_at) % args.skip_every == args.skip_every - 1:
            continue
        previous = session.lock.frame.frame_id - 1 if session.lock.frame is not None else None
        output = session.update(perception_frame(index), rgba)
        state = output.decision.state
        if args.trace:
            lock.trace.append(trace_row(index, previous, output, truth))
        if state == "tracking":
            lock.acquired = True
        if output.snapshot.selection is not None and output.decision.box is not None:
            lock.tracked += 1
            box, target = output.decision.box, truth[index]["box"]
            if target is not None:
                lock.errors.append(math.dist((box[0] + box[2] / 2, box[1] + box[3] / 2),
                                             (target[0] + target[2] / 2, target[1] + target[3] / 2)))
        if state == "lost":
            finish(index, output.decision.reason)
        elif lock.tracked >= args.max_frames:
            finish(index, "held to the end of the window")
    if lock is not None:
        finish(index, "clip ended")
    summary = summarize(locks, args.max_frames)
    report = dict(kind="roi_bench_result_v1", clip=str(args.clip), clip_info=info,
                  library_sha256=hashlib.sha256(Path(args.library).read_bytes()).hexdigest(),
                  settings=dict(catchup=args.catchup, delay=args.delay, resume_gap=args.resume_gap,
                                skip_every=args.skip_every, max_frames=args.max_frames, spacing=args.spacing,
                                jitter_px=args.jitter, seed=args.seed),
                  summary=summary, locks=locks, wall_s=round(time.monotonic() - started, 1))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(settings=report["settings"], summary=summary), indent=2))
    return 0


def live_frame(row):
    from common.perception import PerceptionFrameV2
    t = row["source_time_ns"]
    return PerceptionFrameV2(tracker_session="roi-bench", frame_id=row["live_frame_id"], source_time_ns=t,
                             observed_time_ns=t + 30_000_000, source_clock_domain="pc_monotonic",
                             observation_clock_domain="jetson_monotonic", source_identity_verified=True,
                             width=W, height=H)


def replay_live(args):
    """One live lock, frame for frame: its seed, catch-up frames and every frame the Jetson processed.

    ``--live-session`` is the Jetson's session directory for the lock
    (``frames.jsonl``, ``roi-acquisitions.jsonl``); the clip comes from
    ``render --from-trace`` of the same lock. Reports where the replay's
    decisions first differ from the live ones.
    """
    from common.perception import NormalizedBoxV2
    from jetson.visual_lock.acquisition import acquire_cached
    from jetson.visual_lock.backend import VPIBackend
    from jetson.visual_lock.session import VisualLockSession

    info = json.loads((args.clip / "clip.json").read_text())
    request = info["live"]["request"]
    truth = [json.loads(line) for line in (args.clip / "truth.jsonl").read_text().splitlines()]
    index_of = {row["live_frame_id"]: row["index"] for row in truth}
    acquisitions = [json.loads(line) for line in (args.live_session / "roi-acquisitions.jsonl").read_text().splitlines()]
    acquisition = next(a for a in acquisitions if a["request"]["request_id"] == request["request_id"])
    steps = [index_of[step["frame"]["frame_id"]] for step in acquisition["steps"]]
    live = [json.loads(line) for line in (args.live_session / "frames.jsonl").read_text().splitlines()]
    live = [row for row in live if row["frame"]["frame_id"] in index_of
            and index_of[row["frame"]["frame_id"]] > steps[-1]]
    live_by_index = {index_of[row["frame"]["frame_id"]]: row for row in live}
    x, y, w, h = (request[k] for k in ("x", "y", "w", "h"))
    session = VisualLockSession(lambda width, height: VPIBackend(args.library, width, height))
    cache, rows, errors = {}, [], []
    first_difference, end = None, None
    try:
        for index, rgba in enumerate(decode(args.clip / "clip.h264")):
            if index in steps:
                cache[index] = rgba.copy()
                if index == steps[-1]:
                    acq = acquire_cached(session, [(live_frame(truth[j]), cache.pop(j)) for j in steps],
                                         NormalizedBoxV2(x=x / W, y=y / H, w=w / W, h=h / H))
                    if not acq.accepted:
                        end = dict(index=index, reason=acq.reason)
                        break
                continue
            if index not in live_by_index:
                continue
            previous = session.lock.frame.frame_id if session.lock.frame is not None else None
            output = session.update(live_frame(truth[index]), rgba)
            trace = trace_row(index, None if previous is None else index_of.get(previous), output, truth)
            mine, theirs = output.decision, live_by_index[index]
            trace["live"] = dict(state=theirs["state"], reason=theirs["reason"])
            rows.append(trace)
            if first_difference is None and (mine.state, mine.reason) != (theirs["state"], theirs["reason"]):
                first_difference = index
            if output.decision.box is not None and truth[index]["box"] is not None:
                errors.append(trace["box_error_px"])
            if mine.state == "lost":
                end = dict(index=index, reason=mine.reason)
                break
    finally:
        session.close()
    last_live = live[-1] if live else None
    report = dict(kind="roi_bench_live_replay_v1", clip=str(args.clip), session=str(args.live_session),
                  live_end=None if last_live is None else dict(state=last_live["state"], reason=last_live["reason"],
                                                               frames=len(live)),
                  replay_end=end or dict(reason="followed every live frame", frames=len(rows)),
                  first_difference=first_difference, frames=len(rows),
                  error_px=None if not errors else dict(p50=statistics.median(errors), max=max(errors)),
                  trace=rows if args.trace else None)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "trace"}, indent=2))
    return 0


def _centre(box):
    return None if box is None else (box[0] + box[2] / 2, box[1] + box[3] / 2)


def trace_row(index, previous, output, truth):
    """What the tracker saw on one frame, against truth (scoring only)."""
    target = _centre(truth[index]["box"])
    p, d = output.proposal, output.decision
    step = None
    if previous is not None and truth[previous]["box"] is not None and target is not None:
        step = round(math.dist(target, _centre(truth[previous]["box"])), 2)
    def error(box):
        return None if box is None or target is None else round(math.dist(_centre(box), target), 2)
    flow = None
    if p is not None and len(p.fb):
        import numpy as np
        fb = np.asarray(p.fb)
        valid = (fb >= 0) & (fb <= 1.)  # the default max_fb_px gate
        if valid.any():
            moved = np.median(np.asarray(p.after)[valid] - np.asarray(p.before)[valid], axis=0)
            truth_vec = None
            if previous is not None and truth[previous]["box"] is not None and target is not None:
                before = _centre(truth[previous]["box"])
                truth_vec = (target[0] - before[0], target[1] - before[1])
            flow = dict(valid=int(valid.sum()), step=[round(float(v), 2) for v in moved],
                        error_px=None if truth_vec is None else round(math.dist(moved, truth_vec), 2))
        else:
            flow = dict(valid=0)
    return dict(frame=index, gap=None if previous is None else index - previous, truth_step_px=step, flow=flow,
                state=d.state, reason=d.reason, psr=None if p is None else round(p.psr, 2),
                dcf_error_px=None if p is None else error(p.box), box_error_px=error(d.box),
                disagreement_px=None if d.disagreement_px is None else round(d.disagreement_px, 2),
                inliers=d.inliers, features=None if p is None else int(len(p.fb)))


def summarize(locks, max_frames):
    if not locks:
        return dict(locks=0)
    acquired = [lock for lock in locks if lock["acquired"]]
    held = [lock for lock in locks if lock["tracked_frames"] >= max_frames]
    errors = [lock["error_px"]["p95"] for lock in acquired if lock["error_px"]]
    reasons = {}
    for lock in locks:
        if lock["tracked_frames"] < max_frames:
            reasons[lock["reason"]] = reasons.get(lock["reason"], 0) + 1
    return dict(locks=len(locks), acquired=len(acquired), held_full_window=len(held),
                median_tracked_frames=statistics.median(lock["tracked_frames"] for lock in locks),
                error_p95_px_median=None if not errors else statistics.median(errors),
                losses=dict(sorted(reasons.items(), key=lambda item: -item[1])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("render")
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--seconds", type=float, default=40.)
    r.add_argument("--mount", choices=("follow", "hold"), default="follow",
                   help="follow: the SIM mount tracks the target; hold: the camera stays put, as while "
                        "the operator selects and locks in MANUAL")
    r.add_argument("--kp", type=float, default=5.9)  # controller.sim.yaw_kp / pitch_kp
    r.add_argument("--delay-frames", type=int, default=6)  # render -> perception -> controller -> mount
    r.add_argument("--from-trace", type=Path, help="a tools.roi_live_trial lock trace: re-render that live lock")
    r.add_argument("--capture", type=Path,
                   help="with --from-trace: use that lock's captured live H.264 instead of re-rendering")
    p = sub.add_parser("replay")
    p.add_argument("--clip", type=Path, required=True)
    p.add_argument("--library", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--catchup", choices=("bounded", "every"), default="bounded")
    p.add_argument("--delay", type=int, default=6, help="frames from the seed frame to the live frame (measured 6-7)")
    p.add_argument("--resume-gap", type=int, default=4, help="live frames missed during acquisition (measured 4)")
    p.add_argument("--skip-every", type=int, default=20, help="skip one live frame in N (measured ~1 in 20); 0 none")
    p.add_argument("--max-frames", type=int, default=600, help="a lock that tracks this long counts as held")
    p.add_argument("--spacing", type=int, default=30, help="frames between one lock's end and the next seed")
    p.add_argument("--warmup", type=int, default=60)
    p.add_argument("--jitter", type=float, default=8., help="operator box centre offset, +-px")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--trace", action="store_true", help="keep a per-frame trace of every lock")
    p.add_argument("--live-session", type=Path,
                   help="the Jetson session directory of a live lock (clip from render --from-trace): replay it exactly")
    args = parser.parse_args(argv)
    if args.command == "render":
        return render(args)
    if args.delay < 1 or args.resume_gap < 1 or args.skip_every in (1,) or args.max_frames < 1:
        parser.error("delay, resume gap and max frames must be positive; skip-every 0 or >= 2")
    if args.live_session is not None:
        return replay_live(args)
    return replay(args)


if __name__ == "__main__":
    sys.exit(main())
