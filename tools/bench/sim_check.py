"""SIM check per scene: software SIM (--hil off) or SIM HIL (--hil on, real motors, PC panel armed).

Per scene: set_mode sim <scene>; [hil_enable sim + PC panel FIRE CTRL edge in automatic]; settle; then for
--duration-s: the controller's own observed bearing error (telemetry raw_error_rad: the image, i.e. where the
SIM camera stage points, mapped with the controller's camera model -- SIM sessions use sim.camera since candidate67) and, in parallel, operator status (HIL state / runtime error) and controller telemetry
(reasons, source frame age). Run from a tree on the PC with PYTHONPATH=. ; nothing else may use the panel.
"""
import argparse, json, statistics, subprocess, sys, threading, time
import zmq
sys.path.insert(0, '.')
from common.config import load_config_bundle, resolve_config_paths
from common.operator_commands import OperatorCommand
from rpi.display.menu_link import MenuLinkClient
from rpi.remote_panel import PanelInput
from tools.roi_live_trial import Agent, wait_mode

p = argparse.ArgumentParser()
p.add_argument('--hil', choices=('on', 'off'), required=True)
p.add_argument('--scenes', default='single,fast,swarm')
p.add_argument('--duration-s', type=float, default=40.0)
p.add_argument('--settle-s', type=float, default=8.0)
p.add_argument('--config-extra', default='configs/bench/hil_session.yaml')
p.add_argument('--out', required=True)
a = p.parse_args()
out = open(a.out, 'a')
def log(**kw):
    kw['wall'] = round(time.time(), 2); out.write(json.dumps(kw) + '\n'); out.flush(); print(json.dumps(kw)[:700], flush=True)

net = load_config_bundle(resolve_config_paths('configs/base')).data['net']
ctx = zmq.Context(); agent = Agent(ctx, net['zmq_operator_command'])
# Automatic following needs FIRE CTRL on in automatic in SIM too (controller safety_allowed), so the PC panel
# is armed in both modes.
link = MenuLinkClient(ctx, 'tcp://192.168.0.3:5583', 'tcp://192.168.0.3:5584')
state = dict(control=True, manual=False, auto=False, safety=False, fire=False, joystick=(0.0, 0.0)); stop = threading.Event()
views = [None]
remote_seen = [None]
def sender():
    while not stop.is_set():
        if link is not None:
            link.send_panel(PanelInput(**state)); now = time.monotonic(); link.poll(now); views[0] = link.visible(now)
            # Record every change of the Pi's PC-control grant (bench 2026-11-25: control dropped silently mid-run).
            panel = getattr(views[0], 'panel', None) or {}
            r = panel.get('remote') or {}
            key = (r.get('in_control'), r.get('reason'), bool(panel.get('auto')), bool(panel.get('manual')))
            if key != remote_seen[0]:
                remote_seen[0] = key
                log(event='remote', in_control=key[0], reason=key[1], pi_auto=key[2], pi_manual=key[3],
                    pc=dict(state))
        time.sleep(0.05)
threading.Thread(target=sender, daemon=True).start()
from tools.bench.pc_takeover import take_over
take_over(lambda: views[0], state)  # the Pi grants control only with matching switches (see pc_takeover)

def collect(seconds):
    """Telemetry reasons/frame age and operator status for `seconds`."""
    tel = ctx.socket(zmq.SUB); tel.setsockopt_string(zmq.SUBSCRIBE, ''); tel.setsockopt(zmq.RCVHWM, 2000)
    tel.connect('tcp://192.168.0.5:5565')
    reasons = {}; ages = []; errs = []; perrs = []; states = {}; errors = set(); end = time.monotonic() + seconds
    next_status = 0; scores = []; safety_seen = {}
    sc = ctx.socket(zmq.SUB); sc.setsockopt_string(zmq.SUBSCRIBE, ''); sc.connect('tcp://127.0.0.1:25572')
    status_agent = Agent(ctx, net['zmq_operator_command'])
    while time.monotonic() < end:
        if tel.poll(50):
            m = json.loads(tel.recv()); d = m.get('diagnostics') or {}
            sf = (m.get('observation') or {}).get('safety') or {}
            k = f"auto={sf.get('auto_allowed')} manual={sf.get('manual_active')} estop={sf.get('emergency_active')}"
            safety_seen[k] = safety_seen.get(k, 0) + 1
            reasons[d.get('reason')] = reasons.get(d.get('reason'), 0) + 1
            age = (d.get('timing') or {}).get('source_frame_age_ms')
            if age is not None: ages.append(age)
            e = (d.get('yaw') or {}).get('raw_error_rad')
            if e is not None: errs.append(abs(e) * 1000)
            e = (d.get('pitch') or {}).get('raw_error_rad')
            if e is not None: perrs.append(abs(e) * 1000)
        while sc.poll(0):
            m = json.loads(sc.recv())
            if m.get('score'): scores.append(m['score'])
        if time.monotonic() >= next_status:
            next_status = time.monotonic() + 1.0
            st = status_agent.state(); rt = st.get('runtime') or {}; h = rt.get('hil') or {}
            key = h.get('state') if a.hil == 'on' else (rt.get('selection') or {}).get('backend')
            states[key] = states.get(key, 0) + 1
            if rt.get('error') or h.get('error'): errors.add(str(rt.get('error') or h.get('error'))[:160])
    tel.close(0); sc.close(0)
    q = lambda v, f: round(sorted(v)[int(f * (len(v) - 1))], 1) if v else None
    total = sum(reasons.values()) or 1
    score = None
    if scores:
        first, last = scores[0], scores[-1]
        score = {k: last.get(k, 0) - first.get(k, 0) for k in ('spawned', 'eliminated', 'breached')} \
            if last.get('epoch') == first.get('epoch') else dict(last=last)
    return dict(tracking_fraction=round(reasons.get('tracking', 0) / total, 3), reasons=reasons,
                yaw_err_mrad=dict(p50=q(errs, .5), p95=q(errs, .95), n=len(errs)),
                pitch_err_mrad=dict(p50=q(perrs, .5), p95=q(perrs, .95)),
                frame_age_ms=dict(p50=q(ages, .5), p95=q(ages, .95), n=len(ages)),
                swarm_score_delta=score, states=states, errors=sorted(errors), safety=safety_seen)

try:
    for scene in a.scenes.split(','):
        reply = agent.send(OperatorCommand('set_mode', mode='sim', scene=scene))
        log(scene=scene, event='set_mode', ok=reply.get('ok'), message=reply.get('message'))
        wait_mode(agent, 'sim', scene)
        if a.hil == 'on':
            r = agent.send(OperatorCommand('hil_enable', mode='sim')); log(scene=scene, event='hil_enable', message=r.get('message'))
            for _ in range(30):
                time.sleep(1); h = ((agent.state().get('runtime') or {}).get('hil') or {})
                if h.get('state') in ('HIL READY', 'HIL ACTIVE') or h.get('error'): break
            log(scene=scene, event='hil_state', state=h.get('state'), error=h.get('error'))
        state.update(manual=False, auto=False); time.sleep(1.0); state.update(auto=True)  # FIRE CTRL edge
        time.sleep(a.settle_s)
        log(scene=scene, event='result', hil=a.hil, **collect(a.duration_s))
        state.update(auto=False); time.sleep(1.0)
finally:
    state.update(auto=False, manual=False); time.sleep(0.5); state.update(control=False); time.sleep(0.5); stop.set()
