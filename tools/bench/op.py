"""Scripted operator: PC panel (sent continuously), menu keys, and the Pi's view read back. Run from a release tree."""
import sys, time, json, threading
sys.path.insert(0, '.')
import zmq
from rpi.display.menu_link import MenuLinkClient
from rpi.remote_panel import PanelInput

class Op:
    def __init__(self, log=None):
        self.ctx = zmq.Context(); self.link = MenuLinkClient(self.ctx, 'tcp://192.168.0.3:5583', 'tcp://192.168.0.3:5584')
        self.state = dict(control=False, estop=False, manual=False, auto=False, safety=False, fire=False, joystick=(0.0, 0.0))
        self.stop = threading.Event(); self.lock = threading.Lock(); self.logf = open(log, 'a') if log else None
        threading.Thread(target=self._sender, daemon=True).start()
        self.wait(1.5)
    def _sender(self):
        while not self.stop.is_set():
            with self.lock: self.link.send_panel(PanelInput(**self.state)); self.link.poll(time.monotonic())
            time.sleep(0.05)
    def set(self, **kw):
        with self.lock: self.state.update(kw)
    def take_over(self, timeout_s=8.0):
        """Take PC panel control: mirror the physical switches until the Pi grants it (see pc_takeover)."""
        from tools.bench.pc_takeover import take_over
        return take_over(self.view, self.state, timeout_s)
    def wait(self, s):
        end = time.time() + s
        while time.time() < end: time.sleep(0.05)
    def view(self):
        with self.lock: self.link.poll(time.monotonic()); return self.link.visible(time.monotonic())
    def key(self, name, settle=0.5):
        with self.lock: self.link.send(name, time.monotonic())
        self.wait(settle); return self.view()
    def menu(self):
        v = self.view(); return None if v is None else v.view
    def log(self, tag, **kw):
        v = self.view()
        rec = dict(t=round(time.time(), 2), tag=tag, panel=None if v is None else v.panel, notice=None if v is None else v.notice,
                   screen=None if v is None else v.screen, faults=None if v is None else v.faults,
                   menu=None if v is None or v.view is None else _menu(v.view), **kw)
        line = json.dumps(rec, default=str)
        if self.logf: self.logf.write(line + '\n'); self.logf.flush()
        print(f"[{tag}] notice={rec['notice']!r} menu={rec['menu']} screen={rec['screen'] and rec['screen'].get('fields')} faults={rec['faults'] and rec['faults'].get('banner')}"[:900], flush=True)
        return rec
    def goto(self, *labels):
        """Open the menu and select each label in turn (prefix match on the row text)."""
        v = self.menu()
        if v is None: self.key('m'); v = self.menu()
        while v is not None and v.depth > 1: self.key("esc"); v = self.menu()
        for label in labels:
            v = self.menu(); rows = [getattr(r, 'label', None) or str(r) for r in v.rows]
            idx = next((i for i, r in enumerate(rows) if r.lower().startswith(label.lower())), None)
            if idx is None: raise RuntimeError(f'menu item {label!r} not in {rows}')
            for _ in range(40):
                v = self.menu()
                if v.cursor == idx: break
                self.key('down' if (v.cursor or 0) < idx else 'up', 0.25)
            self.key('enter', 0.6)
        return self.menu()
    def confirm(self, choice='Confirm'):
        """On a Cancel/Confirm dialog, move to `choice` and select it."""
        v = self.menu()
        if v is None or not any((getattr(r,'label','') or '').startswith(choice) for r in v.rows): return False
        idx = next(i for i, r in enumerate(v.rows) if r.label.startswith(choice))
        for _ in range(10):
            v = self.menu()
            if v.cursor == idx: break
            self.key('down' if (v.cursor or 0) < idx else 'up', 0.25)
        self.key('enter', 0.8); return True
    def close(self):
        self.set(control=False, auto=False, manual=False, joystick=(0.0, 0.0)); self.wait(0.6); self.stop.set()

def _menu(view):
    rows = [getattr(r, 'label', None) or str(r) for r in (view.rows or ())]
    return dict(title=view.title, cursor=view.cursor, rows=rows, lines=list(view.lines or ()), kind=view.kind, depth=view.depth)

CHECK_ACTIONS = {"Press E-STOP": dict(estop=True), "Release E-STOP": dict(estop=False), "FIRE CTRL OFF": dict(auto=False),
                 "FIRE CTRL ON": dict(auto=True), "Manual ON": dict(manual=True), "Manual OFF": dict(manual=False),
                 "Centre the joystick": dict(joystick=(0.0, 0.0))}

def check_lines(v):
    lines = []
    if v is not None and v.view is not None: lines += list(v.view.lines or ())
    if v is not None and v.notice: lines += [v.notice]
    return lines

def run_panel_check(o, timeout=90):
    """Follow the guided check's '>> step' prompt like an operator; returns the final status line."""
    end = time.time() + timeout; last = None
    while time.time() < end:
        lines = check_lines(o.view())
        cur = next((l[3:] for l in lines if l.startswith('>> ')), None)
        status = next((l for l in lines if l.startswith(('HIL READY', 'FAILED', 'Cancelled', 'Enabling'))), None)
        if cur != last: o.log('check', step=cur, status=status); last = cur
        if cur in CHECK_ACTIONS: o.set(**CHECK_ACTIONS[cur])
        if status and status.startswith(('HIL READY', 'FAILED', 'Cancelled')): return status
        time.sleep(0.1)
    return 'timeout'

def pose():
    c = zmq.Context.instance(); s = c.socket(zmq.SUB); s.setsockopt(zmq.CONFLATE, 1); s.setsockopt_string(zmq.SUBSCRIBE, '')
    s.connect('tcp://192.168.0.5:5565')
    if not s.poll(2000): s.close(0); return None
    m = json.loads(s.recv()); s.close(0); o_ = m.get('observation') or {}; g = o_.get('gimbal') or {}
    return dict(yaw=g.get('yaw_rad'), pitch=g.get('pitch_rad'), reason=(m.get('diagnostics') or {}).get('reason'),
                safety=o_.get('safety'))

def manual_moves(o, tag):
    """MANUAL on, FIRE CTRL on (edge), joystick yaw right/back then pitch up/back; returns pose deltas."""
    o.set(manual=False, auto=False, joystick=(0.0, 0.0)); o.wait(1.0)
    o.set(manual=True); o.wait(0.8); o.set(auto=True); o.wait(1.0)
    p0 = pose(); out = {}
    for name, js in (('yaw+', (0.3, 0.0)), ('yaw-', (-0.3, 0.0)), ('pitch+', (0.0, 0.3)), ('pitch-', (0.0, -0.3))):
        a = pose(); o.set(joystick=js); o.wait(1.2); o.set(joystick=(0.0, 0.0)); o.wait(0.8); b = pose()
        out[name] = (round(b['yaw'] - a['yaw'], 3), round(b['pitch'] - a['pitch'], 3)) if a and b and a['yaw'] is not None else None
    o.set(auto=False); o.wait(0.6); o.set(manual=False); o.wait(0.6)
    o.log(tag, moves=out); return out

def slew_to(o, yaw, pitch, timeout=60, tol=0.01):
    """Operator slew: MANUAL on, FIRE CTRL edge, joystick toward (yaw, pitch) from the pose; panel only."""
    import math
    # Bench 2026-11-30: a pose with None axes (HIL stopped mid-slew) raised inside the loop and left the joystick
    # deflected (pitch 0.71 rad/s); with F5 limit targets pitch then ran to its +45 deg travel limit. Any missing
    # pose now ends the slew, and the joystick/MANUAL/FIRE CTRL are released on every exit path.
    ok = lambda q: q is not None and q.get('yaw') is not None and q.get('pitch') is not None
    o.set(manual=False, auto=False, joystick=(0.0, 0.0)); o.wait(0.8)
    try:
        o.set(manual=True); o.wait(0.6); o.set(auto=True); o.wait(0.8)
        end = time.time() + timeout; p = pose()
        while time.time() < end and ok(p):
            ey, ep = yaw - p['yaw'], pitch - p['pitch']
            if abs(ey) <= tol and abs(ep) <= tol: break
            f = lambda e: 0.0 if abs(e) <= tol else max(-0.8, min(0.8, 2.0 * e)) if abs(2.0 * e) >= 0.08 else math.copysign(0.08, e)
            o.set(joystick=(f(ey), f(ep))); time.sleep(0.1); p = pose()
    finally:
        o.set(joystick=(0.0, 0.0)); o.wait(0.8); o.set(auto=False); o.wait(0.5); o.set(manual=False); o.wait(0.5)
    p = pose(); o.log('slew', target=[yaw, pitch], pose=p and [p['yaw'], p['pitch']]); return p if ok(p) else None

def roi_snapshot():
    """Newest perception snapshot's ROI view: selection policy, tracked box centre, roi_state."""
    c = zmq.Context.instance(); s = c.socket(zmq.SUB); s.setsockopt(zmq.CONFLATE, 1); s.setsockopt_string(zmq.SUBSCRIBE, '')
    s.connect('tcp://192.168.0.5:25568')
    if not s.poll(2000): s.close(0); return None
    snap = json.loads(s.recv())['snapshot']; s.close(0)
    sel = snap.get('selection') or {}; tracks = {t['track_id']: t for t in snap.get('tracks') or []}
    t = tracks.get(sel.get('track_id')); b = t and t.get('box')
    return dict(policy=sel.get('policy'), box_centre=b and [round((b['x'] + b['w'] / 2) * 1280), round((b['y'] + b['h'] / 2) * 720)],
                roi_state=snap.get('roi_state'))
