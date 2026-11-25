"""Offline SIM-HIL loop model to compare deadbands (bench 2026-11-25). One axis (pitch by default).

Loop: target(t) -> camera frame at FPS with LATENCY and Gaussian detector noise -> real BasicPID (candidate54,
incl. the soft error deadband) at 50 Hz with rate/acceleration limits -> bridge F5 limit actuation (soft mode):
|rate| >= 1 RPM: speed run at integer RPM; 0 < |rate| < 1 RPM: position target ref + rate*lead driven at 1 RPM
(short steps); 0: hold at the motor position. Optional bridge COMMAND deadband: a sub-RPM target within CMD_DB of
the motor position is not sent (the motor keeps holding). Motor: velocity follows the driver command with a
first-order lag (TAU) and the driver's ramp. SIM HIL renders from the motor pose, so no backlash in the loop.
This is a model for comparing variants, not a replacement for the hardware SIM test.
usage: PYTHONPATH=. deadband_sim.py [--kp 5] [--latency 0.10] [--noise 0.010] [--seeds 5]
"""
import argparse, math, random, statistics, sys
sys.path.insert(0, '.')
from jetson.control.pid import AxisPIDConfig, BasicPID

RPM = 2 * math.pi / 60

def scenario(name):
    if name == 'static':  return lambda t: 0.0
    if name == 'step':    return lambda t: 0.0 if t < 1.0 else 0.10
    if name == 'ramp':    return lambda t: 0.03 * t                       # 0.03 rad/s: below 1 RPM
    if name == 'sine':    return lambda t: 0.10 * math.sin(2 * math.pi * 0.2 * t)
    raise ValueError(name)

def run(name, *, kp, err_db, cmd_db, latency, noise, seed, accel=2.0, rate_limit=0.5, fps=60.0, tick=0.02,
        lead=0.1, tau=0.03, driver_acc=20.0, T=12.0, dt=0.001):
    rnd = random.Random(seed); tgt = scenario(name)
    pid = BasicPID(*(AxisPIDConfig(kp, 0.0, 0.0, 0.0, rate_limit, accel, err_db),) * 2)
    pos = 0.0; vel = 0.0; ref = 0.0; mode = ('hold', 0.0)  # driver command: ('speed', v) | ('target', x) | ('hold', x)
    frames = []; next_frame = 0.0; next_tick = 0.0; err_seen = 0.0
    log = []; writes = 0; last_sent = None; rate_cmd = 0.0
    t = 0.0
    while t < T:
        if t >= next_frame:  # camera captures now; the measurement arrives after the latency
            frames.append((t + latency, tgt(t) - pos + rnd.gauss(0.0, noise))); next_frame += 1.0 / fps
        while frames and frames[0][0] <= t:
            err_seen = frames.pop(0)[1]
        if t >= next_tick:
            d = pid._axis(1, err_seen, 0.0, 0.0, tick); rate_cmd = d.final_rad_s; next_tick += tick
            if abs(rate_cmd) >= RPM:
                ref = pos; cmd = ('speed', math.copysign(round(abs(rate_cmd) / RPM) * RPM, rate_cmd))
            elif rate_cmd != 0.0:
                ref += rate_cmd * tick; target = ref + rate_cmd * lead
                cmd = ('target', target) if abs(target - pos) >= cmd_db else ('hold', pos)
            else:
                ref = pos; cmd = ('hold', pos)
            if cmd[0] == 'hold' and mode[0] == 'hold':
                cmd = mode  # an unchanged hold is not rewritten
            if cmd != last_sent:
                writes += 1; last_sent = cmd
            mode = cmd
        # driver: desired velocity
        if mode[0] == 'speed':
            want = mode[1]
        elif mode[0] == 'target':
            gap = mode[1] - pos; want = 0.0 if abs(gap) < 1e-4 else math.copysign(min(RPM, abs(gap) / 0.02), gap)
        else:
            gap = mode[1] - pos; want = max(-RPM, min(RPM, gap / 0.02))
        dv = (want - vel) * dt / tau
        dv = max(-driver_acc * dt, min(driver_acc * dt, dv)); vel += dv; pos += vel * dt
        log.append((t, tgt(t) - pos, vel))
        t += dt
    return log, writes

def metrics(name, log, writes, T=12.0):
    after = 2.0 if name in ('static', 'ramp', 'sine') else 1.0
    err = [e for t, e, v in log if t >= after]
    vel = [v for t, e, v in log if t >= after]
    rev = sum(1 for a, b in zip(vel, vel[1:]) if a * b < 0 and abs(a - b) > 1e-3) / (T - after)
    m = dict(rms_mrad=1000 * math.sqrt(statistics.fmean(e * e for e in err)),
             p95_mrad=1000 * sorted(abs(e) for e in err)[int(.95 * len(err))],
             reversals_s=rev, writes_s=writes / T)
    if name == 'step':
        m['overshoot_mrad'] = 1000 * max(0.0, -min(e for t, e, v in log if t >= 1.0))
        settle = [t for t, e, v in log if t >= 1.0 and abs(e) > 0.02]
        m['settle_s'] = (settle[-1] - 1.0) if settle else 0.0
    if name == 'static':
        m['jitter_mrad'] = 1000 * statistics.pstdev([e for e in err])
    return m

def main():
    p = argparse.ArgumentParser(); p.add_argument('--kp', type=float, default=5.0); p.add_argument('--latency', type=float, default=0.10)
    p.add_argument('--noise', type=float, default=0.010); p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--err-db', type=float, default=0.010); p.add_argument('--cmd-db', type=float, default=0.009)
    a = p.parse_args()
    variants = [('none', 0.0, 0.0), ('error db', a.err_db, 0.0), ('command db', 0.0, a.cmd_db), ('both', a.err_db, a.cmd_db)]
    print(f'kp {a.kp}, latency {1000*a.latency:.0f} ms, noise {1000*a.noise:.0f} mrad, {a.seeds} seeds; mean over seeds')
    for name in ('static', 'step', 'ramp', 'sine'):
        print(f'\n[{name}]')
        for label, edb, cdb in variants:
            ms = [metrics(name, *run(name, kp=a.kp, err_db=edb, cmd_db=cdb, latency=a.latency, noise=a.noise, seed=s))
                  for s in range(a.seeds)]
            avg = {k: statistics.fmean(m[k] for m in ms) for k in ms[0]}
            print(f'  {label:11s} ' + '  '.join(f'{k} {v:6.1f}' for k, v in avg.items()))

if __name__ == '__main__':
    main()
