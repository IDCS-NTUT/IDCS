"""Automatic camera ROI lock test on the real gimbal (bench 2026-11-24).

For each target box (camera frame px, seen from the home pose): drive home with the PC panel (manual joystick),
switch to automatic (MANUAL off), select + seed an ROI lock on the box, set FIRE CTRL ON and let the controller
centre the target for --hold-s, record the tracked box and the pose, then FIRE CTRL OFF and release. Run from a
release tree on the PC with PYTHONPATH=. ; nothing else may use the panel meanwhile.
"""
import argparse, json, math, statistics, subprocess, sys, threading, time, uuid
import zmq
sys.path.insert(0, '.')
from common.config import load_config_bundle, resolve_config_paths
from common.visual_roi_seed import VisualRoiRelease, VisualRoiSeed, VisualRoiSelect
from rpi.display.menu_link import MenuLinkClient
from rpi.remote_panel import PanelInput
from tools.roi_live_trial import Streams, set_processing

TARGETS = dict(junction=(723, 286, 56, 48), speaker=(678, 227, 44, 56), sticker=(812, 438, 24, 24),
               poster=(465, 400, 80, 110))
p = argparse.ArgumentParser()
p.add_argument('--targets', default='junction,speaker,poster,sticker')
p.add_argument('--hold-s', type=float, default=10.0)
p.add_argument('--out', required=True)
p.add_argument('--targets-json', help='pick_targets.py output (overrides --targets)')
p.add_argument('--sweep', action='store_true', help='open loop: after acquisition, joystick yaw sweep (manual)')
p.add_argument('--want', type=int, default=3, help='stop after this many acquired locks')
p.add_argument('--no-enable', action='store_true', help='HIL already READY: do not re-enable (keeps the pose)')
a = p.parse_args()
if a.targets_json:
    TARGETS = json.load(open(a.targets_json))['targets']; a.targets = ','.join(TARGETS)
out = open(a.out, 'w')
def log(**kw):
    kw['wall'] = round(time.time(), 3); out.write(json.dumps(kw) + '\n'); out.flush()
    if 'sample' not in kw: print(json.dumps(kw)[:400], flush=True)

net = load_config_bundle(resolve_config_paths('configs/base')).data['net']
ctx = zmq.Context()
link = MenuLinkClient(ctx, 'tcp://192.168.0.3:5583', 'tcp://192.168.0.3:5584')
tel = ctx.socket(zmq.SUB); tel.setsockopt_string(zmq.SUBSCRIBE, ''); tel.connect('tcp://192.168.0.5:5565')
state = dict(control=True, manual=False, auto=False, safety=False, fire=False, joystick=(0.0, 0.0)); stop = threading.Event()
views = [None]
pose = dict(yaw=None, pitch=None, t=0.0); last_tel = [None]; pose_log = []
def sender():
    while not stop.is_set():
        link.send_panel(PanelInput(**state)); now = time.monotonic(); link.poll(now); views[0] = link.visible(now)
        time.sleep(0.05)
def reader():
    while not stop.is_set():
        if tel.poll(50):
            m = json.loads(tel.recv()); g = (m.get('observation') or {}).get('gimbal') or {}
            if g.get('yaw_rad') is not None:
                pose.update(yaw=g['yaw_rad'], pitch=g['pitch_rad'], t=time.monotonic()); last_tel[0] = m
                o = m.get('observation') or {}
                if o.get('created_monotonic_ns') is not None and g.get('sample_age_ms') is not None:
                    pose_log.append((o['created_monotonic_ns'] - round(g['sample_age_ms'] * 1e6), g['yaw_rad'],
                                     g['pitch_rad'], o.get('source_time_ns')))
threading.Thread(target=sender, daemon=True).start(); threading.Thread(target=reader, daemon=True).start()
from tools.bench.pc_takeover import take_over
take_over(lambda: views[0], state)  # the Pi grants control only with matching switches (see pc_takeover)
streams = Streams(ctx, net, 'tcp://127.0.0.1:25999')   # no seed truth on the camera

def pump(s):
    end = time.monotonic() + s
    while time.monotonic() < end: streams.pump()

def go_home(home, timeout=40):
    state.update(manual=True, auto=True); pump(1.0); t0 = time.monotonic(); settled = 0
    while time.monotonic() - t0 < timeout:
        streams.pump()
        ey, ep = home[0] - pose['yaw'], home[1] - pose['pitch']
        def rate(e):
            r = max(-0.4, min(0.4, 1.2 * e))
            return 0.0 if abs(e) <= 0.004 else (math.copysign(0.04, e) if abs(r) < 0.04 else r)
        jy, jp = rate(ey), rate(ep)
        state.update(joystick=(jy, jp)); settled = settled + 1 if jy == jp == 0.0 else 0
        if settled >= 20: break
        time.sleep(0.05)
    state.update(joystick=(0.0, 0.0)); pump(0.5); state.update(auto=False); pump(0.5); state.update(manual=False); pump(1.0)
    log(event='home', yaw=pose['yaw'], pitch=pose['pitch'], err_mrad=[round(1000 * (home[0] - pose['yaw']), 1),
        round(1000 * (home[1] - pose['pitch']), 1)])

def sweep_profile():
    state.update(manual=True); time.sleep(0.5); state.update(auto=True)
    for j, dur in ((0.0, 1.0), (-0.1, 1.6), (0.0, 1.0), (0.1, 3.2), (0.0, 1.0), (-0.1, 1.6), (0.0, 1.5)):
        state.update(joystick=(j, 0.0)); time.sleep(dur)

def lock(name, box):
    rec = dict(target=name, acquired=False, lost=False)
    status = None; t0 = time.monotonic()
    while status is None or status.get('roi_active') or status.get('roi_selection_id') is not None:
        streams.pump(); status = streams.status[0] if streams.status else None
        if time.monotonic() - t0 > 10: rec['error'] = f'ROI not idle: {status}'; return rec
    selecting = VisualRoiSelect(str(uuid.uuid4()), status['tracker_session'], True)
    request = None; sent = 0.0; t0 = time.monotonic(); streams.results.clear(); streams.terminal.clear()
    while request is None:
        now = streams.pump(); status = streams.status[0]
        if now - sent > 0.1: streams.send(selecting.as_message()); sent = now
        cur = streams.frame[0] if streams.frame else {}
        if (status.get('roi_cache_enabled') is True and status.get('roi_cache_frames', 0) >= 3
                and status.get('roi_selection_id') == selecting.selection_id
                and cur.get('tracker_session') == status.get('tracker_session') and now - streams.frame[1] < 0.1):
            cx, cy, w, h = box
            request = VisualRoiSeed.from_mapping(dict(type='visual_roi_seed_v1', request_id=str(uuid.uuid4()),
                tracker_session=cur['tracker_session'], frame_id=cur['frame_id'], source_time_ns=cur['source_time_ns'],
                source_clock_domain=cur['source_clock_domain'], width=cur.get('width', 1280),
                height=cur.get('height', 720), x=cx - w // 2, y=cy - h // 2, w=w, h=h))
            streams.send(request.as_message()); seed_at = now
            log(event='seed', target=name, box=[cx - w // 2, cy - h // 2, w, h], frame=cur['frame_id'],
                clock=cur['source_clock_domain'])
        if time.monotonic() - t0 > 10: rec['error'] = f'no seedable frame: {status}'; return rec
    streams.snapshots.clear(); armed = None; errs = []; first_centre = None
    start_pose = (pose['yaw'], pose['pitch'])
    while True:
        now = streams.pump()
        if now - sent > 0.1:   # the selection lease is renewed for the whole lock, as the operator display does
            streams.send(selecting.as_message()); sent = now
        for m, _ in streams.results:
            if m.get('request_id') == request.request_id:
                if m.get('accepted') is True and not rec['acquired']:
                    rec['acquired'] = True; rec['acquire_ms'] = round(1000 * (now - seed_at))
                    if a.sweep:
                        armed = time.monotonic()
                        threading.Thread(target=sweep_profile, daemon=True).start()
                    else:
                        state.update(auto=True)
                    armed = armed or now; log(event='armed', target=name)
                elif m.get('accepted') is False:
                    rec.update(lost=True, reason=m.get('reason'))
        for m, _ in streams.terminal:
            if m.get('terminal_request_id') == request.request_id:
                rec.update(lost=True, reason=m.get('reason'), lost_after_s=round(now - seed_at, 2))
        streams.results.clear(); streams.terminal.clear()
        for snap, _ in streams.snapshots:
            f = snap.frame
            if snap.selection is None or snap.selection.policy != 'operator_visual_lock': continue
            tr = next((t for t in snap.tracks if t.track_id == snap.selection.track_id), None)
            if tr is None: continue
            b = tr.box; ex = (b.x + b.w / 2 - .5) * f.width; ey = (b.y + b.h / 2 - .5) * f.height
            t = 0.0 if armed is None else now - armed
            errs.append((t, ex, ey)); first_centre = first_centre or (ex, ey)
            log(sample=1, src_ns=f.source_time_ns, target=name, t=round(t, 3), ex=round(ex, 1), ey=round(ey, 1), w=round(b.w * f.width, 1),
                h=round(b.h * f.height, 1), yaw=pose['yaw'], pitch=pose['pitch'])
        streams.snapshots.clear()
        if rec['lost'] or (armed is not None and now - armed >= a.hold_s) or now - seed_at > a.hold_s + 10: break
    state.update(auto=False, joystick=(0.0, 0.0)); pump(0.5); state.update(manual=False); pump(0.3)
    streams.send(VisualRoiRelease(request.request_id, request.tracker_session).as_message())
    streams.send(VisualRoiSelect(selecting.selection_id, selecting.tracker_session, False).as_message()); pump(1.5)
    moved = [e for e in errs if e[0] > 0]
    if moved:
        r = [math.hypot(e[1], e[2]) for e in moved]
        within = next((e[0] for e, d in zip(moved, r) if d <= 20), None)
        tail = [math.hypot(e[1], e[2]) for e in moved if e[0] >= a.hold_s - 3]
        rec.update(start_err_px=[round(first_centre[0]), round(first_centre[1])], t_within_20px_s=within,
                   final_err_px_median=round(statistics.median(tail), 1) if tail else None,
                   final_err_px_max=round(max(tail), 1) if tail else None,
                   final_err_xy=[round(statistics.median(e[1] for e in moved if e[0] >= a.hold_s - 3), 1),
                                 round(statistics.median(e[2] for e in moved if e[0] >= a.hold_s - 3), 1)] if tail else None,
                   tracked_frames=len(moved),
                   pose_delta_mrad=[round(1000 * (pose['yaw'] - start_pose[0]), 1),
                                    round(1000 * (pose['pitch'] - start_pose[1]), 1)])
    return rec

try:
    pump(2.0)
    r = subprocess.CompletedProcess([], 0, stdout='skipped (--no-enable)') if a.no_enable else subprocess.run(['ssh', '-i', '/home/idcs/.ssh/id_ed25519_lan', '-o', 'BatchMode=yes', 'idcs@192.168.0.5',
        '/home/idcs/Desktop/project/bin/python3 /home/idcs/gate1/bench-tools/hilop.py enable'],
        capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    log(event='enable', reply=r.stdout.strip()[-160:]); pump(3.0)
    home = (pose['yaw'], pose['pitch']); log(event='home_pose', yaw=home[0], pitch=home[1])
    set_processing(streams, 'roi'); log(event='processing', mode='roi')
    results = []
    for name in a.targets.split(','):
        if sum(1 for r in results if r.get('acquired')) >= a.want: break
        go_home(home)
        rec = lock(name, TARGETS[name]); results.append(rec); log(event='result', **rec)
    go_home(home)
    log(event='summary', results=results)
    json.dump(pose_log, open(a.out.replace('.jsonl', '-pose.json'), 'w'))
finally:
    state.update(joystick=(0.0, 0.0), auto=False); time.sleep(0.5); state.update(manual=False); time.sleep(0.5)
    try: set_processing(streams, 'yolo')
    except Exception as exc: log(event='processing_restore_failed', error=repr(exc))
    state.update(control=False); time.sleep(0.5); stop.set()
