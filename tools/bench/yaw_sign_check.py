"""Joystick yaw right briefly; report pose change. Run with the UI stopped (PC panel)."""
import json, sys, threading, time
import zmq
sys.path.insert(0, '.')
from rpi.display.menu_link import MenuLinkClient
from rpi.remote_panel import PanelInput
ctx = zmq.Context(); link = MenuLinkClient(ctx, 'tcp://192.168.0.3:5583', 'tcp://192.168.0.3:5584')
tel = ctx.socket(zmq.SUB); tel.setsockopt_string(zmq.SUBSCRIBE, ''); tel.connect('tcp://192.168.0.5:5565')
state = dict(control=True, manual=False, auto=False, joystick=(0.0, 0.0)); stop = threading.Event(); g = {}
def sender():
    while not stop.is_set(): link.send_panel(PanelInput(**state)); time.sleep(0.05)
def reader():
    while not stop.is_set():
        if tel.poll(50):
            m = json.loads(tel.recv()); x = (m.get('observation') or {}).get('gimbal') or {}
            if x.get('yaw_rad') is not None: g.update(x)
threading.Thread(target=sender, daemon=True).start(); threading.Thread(target=reader, daemon=True).start()
try:
    time.sleep(2); state.update(manual=True); time.sleep(1); state.update(auto=True); time.sleep(1.5)
    y0 = g['yaw_rad']; state.update(joystick=(float(sys.argv[1]), 0.0)); time.sleep(float(sys.argv[2]))
    state.update(joystick=(0.0, 0.0)); time.sleep(1.5)
    print(json.dumps(dict(joystick=float(sys.argv[1]), yaw_before=y0, yaw_after=g['yaw_rad'], delta_deg=round((g['yaw_rad'] - y0) * 57.2958, 2))))
finally:
    state.update(joystick=(0.0, 0.0), auto=False); time.sleep(0.5); state.update(manual=False); time.sleep(0.5)
    state.update(control=False); time.sleep(0.5); stop.set()
