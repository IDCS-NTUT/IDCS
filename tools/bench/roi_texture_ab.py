"""ROI start/hold on a fixed box grid, camera still, NO motion (bench 2026-11-26: CLAHE before Harris A/B).

Selects camera mode (software only: HIL stays off, nothing arms), switches tracking to ROI, then for each grid box:
select + seed on the newest frame, watch for --hold-s, release. Records accepted / refusal reason, acquisition time,
how long the lock held, and how far the tracked box drifted from the seed (camera still => drift = tracking error).
Run from a release tree on the PC: PYTHONPATH=. python3 <worktree>/tools/bench/roi_texture_ab.py --out x.jsonl --tag off
"""
import argparse, json, math, sys, time, uuid
import zmq
sys.path.insert(0, '.')
from common.config import load_config_bundle, resolve_config_paths
from common.operator_commands import OperatorCommand
from common.visual_roi_seed import VisualRoiRelease, VisualRoiSeed, VisualRoiSelect
from tools.roi_live_trial import Agent, Streams, set_processing

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
p.add_argument('--tag', required=True)
p.add_argument('--box', type=int, nargs=2, default=(96, 96))
p.add_argument('--xs', default='160,320,480,640,800,960,1120')
p.add_argument('--ys', default='120,240,360,480,600')
p.add_argument('--hold-s', type=float, default=6.0)
a = p.parse_args()
out = open(a.out, 'w')
def log(**kw):
    kw.update(tag=a.tag, wall=round(time.time(), 3)); out.write(json.dumps(kw) + '\n'); out.flush()
    print(json.dumps(kw)[:300], flush=True)

net = load_config_bundle(resolve_config_paths('configs/base')).data['net']
ctx = zmq.Context(); agent = Agent(ctx, net['zmq_operator_command'])
streams = Streams(ctx, net, 'tcp://127.0.0.1:25999')


def pump(s):
    end = time.monotonic() + s
    while time.monotonic() < end: streams.pump()


def one(cx, cy):
    w, h = a.box; rec = dict(cx=cx, cy=cy, w=w, h=h, accepted=None)
    t0 = time.monotonic(); status = None
    while status is None or status.get('roi_active') or status.get('roi_selection_id') is not None:
        streams.pump(); status = streams.status[0] if streams.status else None
        if time.monotonic() - t0 > 10: rec['error'] = f'ROI not idle: {status}'; return rec
    sel = VisualRoiSelect(str(uuid.uuid4()), status['tracker_session'], True)
    request = None; sent = 0.0; t0 = time.monotonic(); streams.results.clear(); streams.terminal.clear()
    while request is None:
        now = streams.pump(); status = streams.status[0]
        if now - sent > 0.1: streams.send(sel.as_message()); sent = now
        cur = streams.frame[0] if streams.frame else {}
        if (status.get('roi_cache_enabled') is True and status.get('roi_cache_frames', 0) >= 3
                and status.get('roi_selection_id') == sel.selection_id
                and cur.get('tracker_session') == status.get('tracker_session') and now - streams.frame[1] < 0.1):
            request = VisualRoiSeed.from_mapping(dict(type='visual_roi_seed_v1', request_id=str(uuid.uuid4()),
                tracker_session=cur['tracker_session'], frame_id=cur['frame_id'], source_time_ns=cur['source_time_ns'],
                source_clock_domain=cur['source_clock_domain'], width=cur.get('width', 1280),
                height=cur.get('height', 720), x=cx - w // 2, y=cy - h // 2, w=w, h=h))
            streams.send(request.as_message()); seed_at = now
        if time.monotonic() - t0 > 10: rec['error'] = f'no seedable frame: {status}'; return rec
    streams.snapshots.clear(); drift = []; sizes = []
    while True:
        now = streams.pump()
        if now - sent > 0.1: streams.send(sel.as_message()); sent = now
        for m, _ in streams.results:
            if m.get('request_id') == request.request_id:
                if m.get('accepted') is True and rec['accepted'] is None:
                    rec.update(accepted=True, acquire_ms=round(1000 * (now - seed_at)))
                elif m.get('accepted') is False:
                    rec.update(accepted=False, reason=m.get('reason'))
        for m, _ in streams.terminal:
            if m.get('terminal_request_id') == request.request_id and rec.get('lost_after_s') is None:
                rec.update(lost_after_s=round(now - seed_at, 2), lost_reason=m.get('reason'))
        streams.results.clear(); streams.terminal.clear()
        for snap, _ in streams.snapshots:
            f = snap.frame
            if snap.selection is None or snap.selection.policy != 'operator_visual_lock': continue
            tr = next((t for t in snap.tracks if t.track_id == snap.selection.track_id), None)
            if tr is None: continue
            b = tr.box
            drift.append(math.hypot((b.x + b.w / 2) * f.width - cx, (b.y + b.h / 2) * f.height - cy))
            sizes.append(b.w * f.width / w)
        streams.snapshots.clear()
        if rec['accepted'] is False or rec.get('lost_after_s') is not None or now - seed_at > a.hold_s: break
    rec['held_s'] = rec.get('lost_after_s') or (round(a.hold_s, 2) if rec['accepted'] else 0.0)
    if drift:
        rec.update(tracked_frames=len(drift), drift_px_max=round(max(drift), 1),
                   drift_px_final=round(drift[-1], 1), size_ratio_final=round(sizes[-1], 3))
    streams.send(VisualRoiRelease(request.request_id, request.tracker_session).as_message())
    streams.send(VisualRoiSelect(sel.selection_id, sel.tracker_session, False).as_message()); pump(1.5)
    return rec


try:
    reply = agent.send(OperatorCommand('set_mode', mode='camera')); log(event='set_mode', message=reply.get('message'))
    # Camera without HIL is backend 'disabled' and inhibited by design (no motion): wait for source/busy/error only.
    deadline = time.monotonic() + 90
    while True:
        rt = agent.state().get('runtime') or {}; sl = rt.get('selection') or {}
        if sl.get('source') == 'camera' and rt.get('busy') is None and rt.get('error') is None: break
        if time.monotonic() > deadline: raise RuntimeError(f'camera mode not ready: {rt}')
        time.sleep(0.5)
    log(event='mode', selection=sl, inhibited=rt.get('inhibited')); pump(3.0)
    set_processing(streams, 'roi'); log(event='processing', mode='roi')
    for cy in map(int, a.ys.split(',')):
        for cx in map(int, a.xs.split(',')):
            log(event='result', **one(cx, cy))
finally:
    try: set_processing(streams, 'yolo')
    except Exception as exc: log(event='processing_restore_failed', error=repr(exc))
