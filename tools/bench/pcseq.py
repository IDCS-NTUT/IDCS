"""PC-panel step sequence on the real gimbal with yaw telemetry (bench 2026-11-24).
argv: out.jsonl steps.json -- steps: [name, {state changes} | "ENABLE" | "DROP", hold_s].
AXIS=pitch (env) records pitch instead of yaw (interrupts.sh moves the step files' joystick x to y); keys stay
yaw_from/yaw_to for the checker. Bench 2026-11-25: the loose yaw coupling trips the camera stage stop."""
import json, os, sys, threading, time, subprocess
import zmq
sys.path.insert(0, '.')
from rpi.display.menu_link import MenuLinkClient
from rpi.remote_panel import PanelInput
out = open(sys.argv[1], 'w'); steps = json.loads(open(sys.argv[2]).read())
ctx = zmq.Context(); link = MenuLinkClient(ctx, 'tcp://192.168.0.3:5583', 'tcp://192.168.0.3:5584')
tel = ctx.socket(zmq.SUB); tel.setsockopt_string(zmq.SUBSCRIBE, ''); tel.connect('tcp://192.168.0.5:5565')
state = dict(control=True, manual=False, auto=False, estop=False, joystick=(0.0, 0.0)); stop = threading.Event(); mute = threading.Event()
yaw = []; t0 = time.time()
def sender():
    while not stop.is_set():
        if not mute.is_set(): link.send_panel(PanelInput(**state))
        time.sleep(0.05)
def reader():
    while not stop.is_set():
        if tel.poll(50):
            m = json.loads(tel.recv()); g = (m.get('observation') or {}).get('gimbal') or {}
            key = 'pitch_rad' if os.environ.get('AXIS') == 'pitch' else 'yaw_rad'
            if g.get(key) is not None: yaw.append((round(time.time() - t0, 2), g[key], (m.get('intent') or {}).get('reason')))
threading.Thread(target=sender, daemon=True).start(); threading.Thread(target=reader, daemon=True).start()
def log(**kw): out.write(json.dumps(dict(t=round(time.time() - t0, 2), **kw)) + '\n'); out.flush()
try:
    for name, change, hold in steps:
        mark = len(yaw)
        if change == 'ENABLE':
            r = subprocess.run(['ssh', '-i', '/home/idcs/.ssh/id_ed25519_lan', '-o', 'BatchMode=yes', 'idcs@192.168.0.5',
                '/home/idcs/Desktop/project/bin/python3 /home/idcs/gate1/bench-tools/hilop.py enable'], capture_output=True, text=True, timeout=60)
            log(step=name, enable=r.stdout.strip()[-200:])
        elif change == 'DROP':
            mute.set(); time.sleep(hold); mute.clear(); log(step=name); continue
        else:
            state.update({k: tuple(v) if k == 'joystick' else v for k, v in change.items()}); log(step=name, state=dict(state))
        time.sleep(hold)
        seg = yaw[mark:]
        if seg: log(step_end=name, yaw_from=round(seg[0][1], 3), yaw_to=round(seg[-1][1], 3), reasons=sorted({r for *_, r in seg if r}))
finally:
    state.update(joystick=(0.0, 0.0), auto=False, estop=False); time.sleep(0.4); state.update(manual=False); time.sleep(0.4)
    state.update(control=False); time.sleep(0.5); stop.set()
