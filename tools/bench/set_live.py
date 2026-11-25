"""Set Jetson live controller keys and apply them safely (bench tool; runs on the desktop, ssh to the Jetson).

1. idcs_config set for each key=value; a non-zero exit (agent refused/busy) stops here with the reply printed.
2. The overlay must then contain every value (re-read; one retry after 2 s) -- a set that silently did not land
   cost a test run on 2026-11-25.
3. HIL revoke, then restart serial, bridge, controller and operator-agent TOGETHER (a partial restart left the
   bridge forwarding nothing, 2026-11-25).
4. Print the effective camera / SIM HIL / SIM profiles from the code the controller actually runs (its
   WorkingDirectory, so a dev tree counts), and each unit's state and CPU set.
usage: set_live.py [key=value ...] [--release f5-laptop-20261125-candidate53] [--no-restart]
"""
import argparse, json, subprocess, sys, time

SSH = ['ssh', '-i', '/home/idcs/.ssh/id_ed25519_lan', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', 'idcs@192.168.0.5']
PY = '/home/idcs/Desktop/project/bin/python3'
UNITS = ('idcs-serial', 'idcs-bridge', 'idcs-controller', 'idcs-operator-agent')

def remote(cmd, timeout=120):
    r = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr

def overlay(rel):
    code, out, err = remote(f'cd /home/idcs/Desktop/project/IDCS-releases/{rel} && PYTHONPATH=. {PY} -c '
                            '"import json,yaml,pathlib;p=pathlib.Path.home()/\'.config/idcs/live.yaml\';'
                            'print(json.dumps(yaml.safe_load(p.read_text()) or {}))"')
    if code: raise SystemExit('cannot read the live overlay: ' + err)
    return json.loads(out)

def get(d, key):
    for part in key.split('.'):
        if not isinstance(d, dict) or part not in d: return None
        d = d[part]
    return d

def main():
    p = argparse.ArgumentParser(); p.add_argument('pairs', nargs='*')
    p.add_argument('--release', default='f5-laptop-20261125-candidate53'); p.add_argument('--no-restart', action='store_true')
    p.add_argument('--actor', default='claude-desktop-bench')
    a = p.parse_args()
    wanted = {}
    for kv in a.pairs:
        k, v = kv.split('=', 1); wanted[k] = json.loads(v) if v not in ('', None) else v
    for k, v in wanted.items():
        code, out, err = remote(f'cd /home/idcs/Desktop/project/IDCS-releases/{a.release} && PYTHONPATH=. {PY} -m tools.idcs_config '
                                f'--host jetson --actor {a.actor} set {k} {json.dumps(v)}')
        if code:
            print(out[-2000:], err[-1000:]); raise SystemExit(f'set {k} refused (exit {code})')
    for attempt in (1, 2):
        ov = overlay(a.release); missing = {k: v for k, v in wanted.items() if get(ov, k) != v}
        if not missing: break
        if attempt == 1: time.sleep(2)
    else:
        raise SystemExit(f'overlay does not hold {missing}: {json.dumps(ov)}')
    print('overlay ok:', {k: get(ov, k) for k in wanted} or '(no changes)')
    if a.no_restart: return
    remote(f'{PY} /home/idcs/gate1/bench-tools/hilop.py revoke >/dev/null 2>&1; sleep 1; sudo -n systemctl restart {" ".join(UNITS)}; sleep 10')
    code, out, err = remote(
        'for u in ' + ' '.join(UNITS) + '; do pid=$(systemctl show -p MainPID --value $u); '
        'echo "$u $(systemctl is-active $u) cpus=$(taskset -cp $pid 2>/dev/null | awk \'{print $NF}\') '
        'cwd=$(readlink -f /proc/$pid/cwd)"; done')
    print(out.strip())
    cwd = [l.split('cwd=')[1] for l in out.splitlines() if l.startswith('idcs-controller ')][0]
    code, out, err = remote(f'cd {cwd} && PYTHONPATH=. {PY} -c "' +
        'from common.config import resolve_config_paths\n'
        'from common.live_config import runtime_bundle\n'
        'from jetson.control.resident import ResidentControlProfile as P\n'
        'b=runtime_bundle(resolve_config_paths(\'configs/base\',None)).data\n'
        'cam=getattr(P,\'camera_from_config\',None);c=cam(b) if cam else P.from_config(b,source_clock=\'jetson_monotonic\')\n'
        'h=P.from_config(b,source_clock=\'pc_monotonic\');s=P.from_config(dict(controller=b[\'controller\'][\'sim\']),source_clock=\'pc_monotonic\')\n'
        'f=lambda p:{k:getattr(p,k,None) for k in (\'yaw_kp\',\'pitch_kp\',\'feedforward_scale\',\'rate_limit\',\'acceleration_limit\',\'yaw_acceleration_limit\',\'pitch_acceleration_limit\',\'yaw_deadband_rad\',\'pitch_deadband_rad\')}\n'
        'print(\'camera  \',f(c));print(\'sim-hil \',f(h));print(\'sim     \',f(s))\n'
        'from common import hil_timing\n'
        'print(\'command_deadband_mrad\',getattr(hil_timing.from_config(b)[1],\'command_deadband_mrad\',None))"')
    print(out.strip() or err.strip())

if __name__ == '__main__':
    main()
