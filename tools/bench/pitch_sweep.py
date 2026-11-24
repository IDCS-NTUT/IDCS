"""Open-loop joystick pitch sweep (manual mode); logs Jetson-clock pose to argv[1]."""
import json, sys, threading, time
import zmq
sys.path.insert(0, '.')
from rpi.display.menu_link import MenuLinkClient
from rpi.remote_panel import PanelInput
ctx = zmq.Context(); link = MenuLinkClient(ctx, 'tcp://192.168.0.3:5583', 'tcp://192.168.0.3:5584')
tel = ctx.socket(zmq.SUB); tel.setsockopt_string(zmq.SUBSCRIBE, ''); tel.connect('tcp://192.168.0.5:5565')
state = dict(control=True, manual=False, auto=False, joystick=(0.0, 0.0)); stop = threading.Event(); log = []
def sender():
    while not stop.is_set(): link.send_panel(PanelInput(**state)); time.sleep(0.05)
def reader():
    while not stop.is_set():
        if tel.poll(50):
            m = json.loads(tel.recv()); o = m.get('observation') or {}; g = o.get('gimbal') or {}
            if g.get('pitch_rad') is not None and g.get('sample_age_ms') is not None:
                log.append((o['created_monotonic_ns'] - round(g['sample_age_ms'] * 1e6), g['yaw_rad'], g['pitch_rad']))
threading.Thread(target=sender, daemon=True).start(); threading.Thread(target=reader, daemon=True).start()
try:
    time.sleep(2); state.update(manual=True); time.sleep(1); state.update(auto=True); time.sleep(1.5)
    for j, dur in ((0.1, 1.6), (0.0, 1.0), (-0.1, 1.6), (0.0, 1.0), (0.1, 1.6), (0.0, 1.0), (-0.1, 1.6), (0.0, 1.5)):
        state.update(joystick=(0.0, j)); time.sleep(dur)
finally:
    state.update(joystick=(0.0, 0.0), auto=False); time.sleep(0.5); state.update(manual=False); time.sleep(0.5)
    state.update(control=False); time.sleep(0.5); stop.set()
    json.dump(log, open(sys.argv[1], 'w')); print('pose samples', len(log))
