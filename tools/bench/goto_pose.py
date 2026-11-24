"""PC panel: drive yaw to a target angle with a slowing P loop, pitch untouched (bench 2026-11-24)."""
import json, math, sys, threading, time, subprocess
import zmq
sys.path.insert(0, '.')
from rpi.display.menu_link import MenuLinkClient
from rpi.remote_panel import PanelInput
target, ptarget = float(sys.argv[1]), float(sys.argv[2]); out = open(sys.argv[3], "w")
ctx = zmq.Context(); link = MenuLinkClient(ctx, 'tcp://192.168.0.3:5583', 'tcp://192.168.0.3:5584')
tel = ctx.socket(zmq.SUB); tel.setsockopt_string(zmq.SUBSCRIBE, ''); tel.connect('tcp://192.168.0.5:5565')
state = dict(control=True, manual=False, auto=False, joystick=(0.0, 0.0)); stop = threading.Event(); yaw = [None]; pit = [None]
def sender():
    while not stop.is_set(): link.send_panel(PanelInput(**state)); time.sleep(0.05)
def reader():
    while not stop.is_set():
        if tel.poll(50):
            m = json.loads(tel.recv()); g = (m.get('observation') or {}).get('gimbal') or {}
            if g.get('yaw_rad') is not None: yaw[0] = g['yaw_rad']; pit[0] = g['pitch_rad']
threading.Thread(target=sender, daemon=True).start(); threading.Thread(target=reader, daemon=True).start()
def log(**kw): out.write(json.dumps(dict(t=round(time.time(), 2), **kw)) + '\n'); out.flush(); print(json.dumps(kw), flush=True)
try:
    time.sleep(2.0)
    r = subprocess.run(['ssh', '-i', '/home/idcs/.ssh/id_ed25519_lan', '-o', 'BatchMode=yes', 'idcs@192.168.0.5',
        '/home/idcs/Desktop/project/bin/python3 /home/idcs/gate1/bench-tools/hilop.py enable'], capture_output=True, text=True, timeout=60)
    log(enable=r.stdout.strip()[-160:])
    state.update(manual=True); time.sleep(1.0); state.update(auto=True); time.sleep(1.5)
    log(start_yaw=yaw[0], start_pitch=pit[0])
    t0 = time.time(); settled = 0
    while time.time() - t0 < 60:
        if yaw[0] is None: time.sleep(0.05); continue
        def rate(e):
            r = max(-0.4, min(0.4, 1.2 * e))
            return 0.0 if abs(e) <= 0.004 else (math.copysign(0.04, e) if abs(r) < 0.04 else r)
        jy, jp = rate(target - yaw[0]), rate(ptarget - pit[0])
        settled = settled + 1 if jy == jp == 0.0 else 0
        state.update(joystick=(jy, jp))
        if settled >= 20: break
        time.sleep(0.05)
    state.update(joystick=(0.0, 0.0)); time.sleep(1.0); log(end_yaw=yaw[0], end_pitch=pit[0])
finally:
    state.update(joystick=(0.0, 0.0), auto=False); time.sleep(0.5); state.update(manual=False); time.sleep(0.5)
    state.update(control=False); time.sleep(0.5); stop.set()
