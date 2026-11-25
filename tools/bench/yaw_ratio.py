"""Yaw transmission check (Jetson, direct bus; idcs-serial stopped, HIL revoked).

Takes up the slack toward +, then N steps of +STEP deg and N steps back at 1 RPM, pausing still after each step.
Logs the yaw motor encoder (0x31) and the pitch-stage IMU gyro (bias-corrected) at ~100 Hz, and the pause windows
in wall time (to pair with Pi screenshots taken by a separate loop). Any bus error or a target outside +-(N*STEP+1)
deg from the start sends F7 and exits non-zero.
usage: PYTHONPATH=. yaw_ratio.py out.jsonl [--steps 5] [--step-deg 6] [--pause-s 2.5]
"""
import argparse, importlib.util, json, math, sys, time

p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--steps', type=int, default=5)
p.add_argument('--step-deg', type=float, default=6.0); p.add_argument('--pause-s', type=float, default=2.5)
p.add_argument('--port', default='/dev/ttyCH341USB0'); p.add_argument('--baud', type=int, default=256000)
p.add_argument('--rpm', type=int, default=1); p.add_argument('--arrive-s', type=float, default=20.0)
p.add_argument('--sweep-tool', default='/home/idcs/gate1/bench-tools/f5_response_sweep_c54.py')
a = p.parse_args()
assert 1 <= a.steps <= 8 and 1 <= a.step_deg <= 10
spec = importlib.util.spec_from_file_location('sweep', a.sweep_tool); sw = importlib.util.module_from_spec(spec); spec.loader.exec_module(sw)
CPR = 16384; YAW = 1; RPM = a.rpm; ACC = 50
assert 1 <= RPM <= 6
bus = sw.Bus(a.port, a.baud); imu, bias = sw.open_imu()
out = open(a.out, 'w')
def log(**kw):
    kw.update(wall=time.time(), mono=time.monotonic()); out.write(json.dumps(kw) + '\n'); out.flush()
start = bus.counts(YAW); limit = round((a.steps * a.step_deg + 1) / 360 * CPR)
log(event='start', counts=start, imu_bias=bias)

def sample():
    c = bus.counts(YAW); t, g, _ = imu.read(); log(event='s', counts=c, gyro=list(g))
    return c

def move(target, settle_s, tag):
    if abs(target - start) > limit: raise RuntimeError(f'target {target} beyond the +-{limit} count window')
    bus.f5(YAW, RPM, ACC, target); log(event='move', tag=tag, target=target)
    t0 = time.monotonic()
    while True:  # wait to arrive (within 8 counts), then hold still for settle_s
        c = sample()
        if abs(c - target) <= 8 or time.monotonic() - t0 > a.arrive_s: break
        time.sleep(0.01)
    log(event='arrived', tag=tag, counts=c)
    p0 = time.time(); log(event='pause_start', tag=tag)
    end = time.monotonic() + settle_s
    while time.monotonic() < end: sample(); time.sleep(0.01)
    log(event='pause_end', tag=tag, pause_wall=[p0, time.time()])

try:
    step = round(a.step_deg / 360 * CPR)
    move(start - round(1 / 360 * CPR), 1.0, 'preload_minus')
    move(start, a.pause_s, 'p0')
    for k in range(1, a.steps + 1): move(start + k * step, a.pause_s, f'p{k}')
    for k in range(a.steps - 1, -1, -1): move(start + k * step, a.pause_s, f'r{k}')
    log(event='done', counts=bus.counts(YAW)); print(json.dumps(dict(ok=True, out=a.out)))
except Exception as exc:
    bus.stop(YAW); log(event='ABORT_F7', reason=repr(exc)); print('ABORT_F7', repr(exc)); sys.exit(1)
