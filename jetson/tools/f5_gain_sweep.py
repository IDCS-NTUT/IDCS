"""Hardware PID gain sweep through the f5_lead actuation (stage 6 for the F5 gimbal).

Same method as ``jetson.tools.step_count_gain_sweep`` -- the real ``BasicPID`` (and optional
``TargetRateKalman`` feedforward) tracks a synthetic target from ``tools.latency_gain_sweep`` /
``tools.feedforward_sweep`` scenarios, a camera is emulated (bearing error captured every 1/fps,
visible ``latency`` later) -- but the rate command is applied as the resident f5_lead backend does:
an integrated reference latched at zero rate, target = reference + rate x lead, integer-RPM speed
field; pitch drives A and B together in one synchronized 0xFC frame (B mirrored). Angles come from
the 0x31 encoder with the bench signs (yaw +counts = CCW = +angle; pitch +A counts = DOWN).

Guards (F7 to every driven motor, then exit non-zero): excursion beyond --guard-rad from the run start;
pitch A-count window; pitch twist (steady limit for > --twist-transient-s, or above the hard limit);
reference/encoder divergence beyond 0.035 rad + |rate| x 0.15 s; missing replies. Runs end by HOLDING
(no torque release -- the loaded pitch must not drop). Needs the user's motion authorization; the
resident stack must not own the bus. Writes one JSON line per run (settings + metrics) and traces.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from jetson.control.feedforward import TargetRateKalman  # noqa: E402
from jetson.control.pid import AxisPIDConfig, BasicPID, PIDInput  # noqa: E402
from jetson.tools.f5_response_sweep import Bus, RAD_PER_COUNT, rpm_of  # noqa: E402
from jetson.tools.step_count_gain_sweep import _VALID, _interp  # noqa: E402
from tools.feedforward_sweep import fast_scenarios  # noqa: E402
from tools.latency_gain_sweep import search_scenarios  # noqa: E402

CPR = 16384


class Actuator:
    def __init__(self, bus: Bus, args):
        self.bus, self.a = bus, args
        self.pitch = args.axis == 'pitch'
        self.bonly = self.pitch and getattr(args, 'pitch_motor', 'both') == 'b'
        self.dual = self.pitch and not self.bonly
        self.addrs = (3,) if self.bonly else (2, 3) if self.pitch else (1,)
        self.sign = 1 if self.bonly else -1 if self.pitch else 1   # B +counts = up, A +counts = down
        if self.pitch:  # window in A-count convention (+ = down), mirrored onto B in B-only mode
            self.pmin, self.pmax = ((-args.pitch_max_a, -args.pitch_min_a) if self.bonly
                                    else (args.pitch_min_a, args.pitch_max_a))
        if self.bonly and bus.read(2, 0x3A, 1)[0] != 0:
            raise SystemExit('pitch A is enabled: disable it first (jetson/tools/pitch_hold_share.py off)')
        self.twist_since = None
        # Session references (fixed for the whole sweep): cumulative excursion and A/B twist are guarded
        # against these, not against each run's start (2026-11-22: per-run resets hid ~3 deg of
        # accumulated A/B offset from a slipping coupling and 161 deg of yaw drift).
        self.session = self.counts()
        self.reset()

    def counts(self):
        return [self.bus.counts(ad) for ad in self.addrs]

    def reset(self):
        c = self.counts()
        self.start = c; self.ref = float(c[0]); self.ref_t = time.monotonic(); self.last = c

    def angle(self):
        c = self.counts(); self.last = c
        a = self.a
        if self.pitch and not self.pmin <= c[0] <= self.pmax:
            raise RuntimeError(f'pitch window {c[0]}')
        if self.dual:
            twist = abs(c[0] + c[1] - a.pitch_b_offset) * RAD_PER_COUNT  # absolute mirror error
            if twist > math.radians(a.twist_hard_deg):
                raise RuntimeError(f'pitch twist {math.degrees(twist):.2f} deg > hard limit')
            if twist > math.radians(a.twist_deg):
                self.twist_since = self.twist_since or time.monotonic()
                if time.monotonic() - self.twist_since > a.twist_transient_s:
                    raise RuntimeError(f'pitch twist {math.degrees(twist):.2f} deg sustained')
            else:
                self.twist_since = None
        session_excursion = abs(c[0] - self.session[0]) * RAD_PER_COUNT
        if session_excursion > a.session_guard_rad:
            raise RuntimeError(f'cumulative excursion {session_excursion:.2f} rad from the session start')
        return self.sign * (c[0] - self.start[0]) * RAD_PER_COUNT

    def command(self, rate):
        a = self.a
        now = time.monotonic(); dt = now - self.ref_t; self.ref_t = now
        self.ref += self.sign * rate * dt / RAD_PER_COUNT
        if self.pitch:
            self.ref = min(self.pmax, max(self.pmin, self.ref))
        if abs(self.ref - self.last[0]) * RAD_PER_COUNT > 0.035 + abs(rate) * 0.15:
            raise RuntimeError('reference/encoder divergence (stall, collision or slip)')
        target = round(self.ref + self.sign * rate * a.lead_s / RAD_PER_COUNT)
        rpm = max(1, rpm_of(rate))
        if self.bonly:
            target = min(self.pmax, max(self.pmin, target))
            self.bus.f5(3, rpm, a.acc, target)
        elif self.pitch:
            target = min(self.pmax, max(self.pmin, target))
            self.bus.multi_f5([(2, rpm, a.acc, target), (3, rpm, a.acc, a.pitch_b_offset - target)])
        else:
            self.bus.f5(1, rpm, a.acc, target)

    def hold(self):
        target = round(self.ref)
        if self.dual:
            self.bus.multi_f5([(2, 1, self.a.acc, target), (3, 1, self.a.acc, self.a.pitch_b_offset - target)])
        else:
            self.bus.f5(self.addrs[0], 1, self.a.acc, target)

    def recentre(self, rpm=3, tolerance=60, timeout_s=15.0, clock=time.monotonic, sleep=time.sleep):
        """Return slowly to the SESSION start between scenarios: they end away from their start (a ramp
        holds at +0.3 rad), and chaining them made the session excursion guard trip (2026-11-23).
        Tolerance 60 counts (1.3 deg): the loaded yaw stops 10-60 counts short at low speed; the next
        scenario starts from wherever this ends (its own start reference)."""
        target = self.session[0]
        if self.dual:
            self.bus.multi_f5([(2, rpm, self.a.acc, target), (3, rpm, self.a.acc, self.a.pitch_b_offset - target)])
        else:
            self.bus.f5(self.addrs[0], rpm, self.a.acc, target)
        end = clock() + timeout_s
        while True:
            c = self.counts(); self.last = c
            if abs(c[0] - target) <= tolerance and all(self.bus.read(ad, 0xF1, 1)[0] == 1 for ad in self.addrs):
                break
            if clock() > end:
                raise RuntimeError(f'recentre timeout at {c} (target {target})')
            sleep(0.02)
        sleep(0.3)
        self.reset()

    def stop_all(self):
        for ad in self.addrs:
            try: self.bus.stop(ad)
            except Exception: pass


def run_once(act: Actuator, scenario, *, kp, ki, kd, latency_s, args, trace, ff=(0.0, 0.0, 0.4)):
    pid = BasicPID(
        AxisPIDConfig(kp, ki, kd, integral_limit_rad_s=args.rate_limit,
                      rate_limit_rad_s=args.rate_limit, acceleration_limit_rad_s2=args.accel_limit),
        AxisPIDConfig(0, 0, 0, 1, 1, 1))
    act.reset()
    tick, frame = 1.0 / args.tick_hz, 1.0 / args.fps
    rate_scale, predict, sigma = ff
    kalman = (TargetRateKalman(measurement_sigma_rad=0.002, acceleration_sigma_rad_s2=sigma,
                               max_sample_age_s=latency_s + 0.002 + 2.0 / args.fps + tick, innovation_limit_rad=1.0)
              if (rate_scale or predict) else None)
    hist_t, hist_a, pending, errors = [], [], [], []
    latest_error = latest_capture = prev = None
    t0 = time.monotonic(); next_tick = next_frame = t0
    while True:
        now = time.monotonic(); t = now - t0
        if t > scenario.duration_s:
            break
        if now < next_tick:
            time.sleep(min(next_tick - now, 0.002)); continue
        next_tick += tick
        angle = act.angle(); read_t = time.monotonic() - t0
        if abs(angle) > args.guard_rad:
            raise RuntimeError(f'guard exceeded: {angle:.3f} rad')
        hist_t.append(read_t); hist_a.append(angle)
        while next_frame - t0 <= read_t:
            ct = next_frame - t0
            pending.append((ct + latency_s, scenario.target(ct) - angle, ct, angle)); next_frame += frame
        while pending and pending[0][0] <= read_t:
            _, latest_error, latest_capture, cam = pending.pop(0)
            if kalman is not None:
                kalman.observe(track_id=1, angle_rad=latest_error + cam, sample_ns=int(latest_capture * 1e9) + 1)
        rate = 0.0 if prev is None else (angle - prev[1]) / max(1e-6, read_t - prev[0])
        prev = (read_t, angle)
        command = 0.0
        if latest_error is not None:
            error, feedforward = latest_error, 0.0
            if kalman is not None and latest_capture is not None:
                eval_t = latest_capture + predict * (read_t - latest_capture)
                est = kalman.estimate(decision_ns=int(eval_t * 1e9) + 1, track_id=1)
                if est.valid:
                    if predict:
                        error = est.position_rad - _interp(eval_t, hist_t, hist_a)
                    feedforward = rate_scale * est.rate_rad_s
            decision = pid.decide(PIDInput(decision_ns=int(read_t * 1e9) + 1, track_id=1, error_rad=(error, 0.0),
                gimbal_rate_rad_s=(rate, 0.0), timing=_VALID, safety_allowed=True, gimbal_valid=True,
                feedforward_rad_s=(feedforward, 0.0)))
            command = decision.yaw.final_rad_s
        act.command(command)
        errors.append(scenario.target(read_t) - angle)
        if trace is not None:
            point = (round(read_t, 4), round(scenario.target(read_t), 6), round(angle, 6),
                     None if latest_error is None else round(latest_error, 6), round(command, 5), act.last)
            if getattr(act, 'imu', None) is not None:  # --imu: + (imu_t_ns, gyro xyz rad/s, accel xyz g)
                t_imu, g, acc = act.imu.read()
                point += (t_imu, *(round(x, 5) for x in g), *(round(x, 4) for x in acc))
            trace.append(point)
    act.hold(); time.sleep(0.4)
    rms = math.sqrt(sum(e * e for e in errors) / len(errors))
    return {'rms_error_rad': rms, 'ticks': len(errors), 'tick_hz_achieved': len(errors) / scenario.duration_s,
            'final_abs_error_rad': abs(errors[-1]), 'max_abs_error_rad': max(abs(e) for e in errors)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--axis', choices=('yaw', 'pitch'), required=True)
    p.add_argument('--port', default='/dev/ttyCH341USB0'); p.add_argument('--baud', type=int, default=256000)
    p.add_argument('--kps', default='4,8,12,16'); p.add_argument('--ki', type=float, default=0.0)
    p.add_argument('--kd', type=float, default=0.0); p.add_argument('--latencies-ms', default='0,60,120')
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--scenarios', default='step_pos_0p06,step_neg_0p06,ramp_0p05,sine_0p06_3s')
    p.add_argument('--ff-configs', default='0:0:0.4'); p.add_argument('--tick-hz', type=float, default=50.0)
    p.add_argument('--fps', type=float, default=60.0); p.add_argument('--rate-limit', type=float, default=1.0)
    p.add_argument('--accel-limit', type=float, default=4.0); p.add_argument('--acc', type=int, default=250)
    p.add_argument('--lead-s', type=float, default=0.1); p.add_argument('--guard-rad', type=float, default=0.3)
    p.add_argument('--pitch-min-a', type=int); p.add_argument('--pitch-max-a', type=int)
    # Tight again (2026-11-22): the wide 1.5/2.0 deg limits were a workaround for pitch A's slipping coupling;
    # after the repair A and B held within +-7 counts (0.15 deg).
    p.add_argument('--twist-deg', type=float, default=0.5); p.add_argument('--twist-hard-deg', type=float, default=1.0)
    p.add_argument('--twist-transient-s', type=float, default=0.1)
    p.add_argument('--pitch-b-offset', type=int, default=0, help='pitch B target = -A target + offset (shared 92H zero)')
    p.add_argument('--pitch-motor', choices=('both', 'b'), default='both', help="'b': B drives pitch alone, A disabled")
    p.add_argument('--session-guard-rad', type=float, default=0.5,
                   help='max excursion from the SESSION start (cumulative over runs)')
    p.add_argument('--seed', type=int, default=1); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--imu', action='store_true', help='append pitch-stage gyro/accel to every trace point')
    a = p.parse_args(argv)
    if a.axis == 'pitch':
        if a.pitch_min_a is None or a.pitch_max_a is None: p.error('pitch needs --pitch-min-a/--pitch-max-a')
        if a.acc == 0: p.error('acc 0 made the coupled pitch motors diverge (2026-11-22)')
    by_name = {s.name: s for s in (*search_scenarios(), *fast_scenarios())}
    scenarios = [by_name[n] for n in a.scenarios.split(',')]
    ffs = [tuple(float(v) for v in item.split(':')) for item in a.ff_configs.split(',')]
    order = [(float(kp), float(ms), ff, rep) for kp in a.kps.split(',') for ms in a.latencies_ms.split(',')
             for ff in ffs for rep in range(a.repeats)]
    random.Random(a.seed).shuffle(order)
    plan = {'event': 'plan', 'axis': a.axis, 'runs': len(order), 'scenarios': [s.name for s in scenarios],
            'est_s': round(len(order) * sum(s.duration_s + 0.5 for s in scenarios)), 'args': {k: str(v) for k, v in vars(a).items()}}
    print(json.dumps(plan), flush=True)
    if not a.execute:
        return 0
    a.out.mkdir(parents=True, exist_ok=False)
    log = (a.out / 'runs.jsonl').open('x')
    log.write(json.dumps(plan) + '\n')
    act = Actuator(Bus(a.port, a.baud), a)
    act.imu = None
    if a.imu:
        from jetson.tools.f5_response_sweep import open_imu
        act.imu, bias = open_imu()
        log.write(json.dumps({'event': 'imu_bias', **bias}) + '\n')
    try:
        for index, (kp, ms, ff, rep) in enumerate(order):
            per = {}
            for sc in scenarios:
                trace = []
                per[sc.name] = run_once(act, sc, kp=kp, ki=a.ki, kd=a.kd, latency_s=ms / 1000.0, args=a, trace=trace, ff=ff)
                act.recentre()
                tag = 'ff' + '_'.join(f'{v:g}' for v in ff)
                (a.out / f'{a.axis}_kp{kp:g}_L{ms:g}_{tag}_r{rep}_{sc.name}.json').open('x').write(json.dumps(trace))
            row = {'event': 'run', 'index': index, 'axis': a.axis, 'kp': kp, 'ki': a.ki, 'kd': a.kd, 'latency_ms': ms,
                   'repeat': rep, 'cost_rad': sum(m['rms_error_rad'] for m in per.values()) / len(per),
                   'ff_rate_scale': ff[0], 'ff_predict': ff[1], 'ff_accel_sigma': ff[2], 'scenarios': per}
            print(json.dumps(row), flush=True); log.write(json.dumps(row) + '\n'); log.flush()
        return 0
    except Exception as exc:  # noqa: BLE001
        act.stop_all()
        row = {'event': 'abort', 'reason': repr(exc)}
        print(json.dumps(row), flush=True); log.write(json.dumps(row) + '\n')
        return 3
    finally:
        log.close()


if __name__ == '__main__':
    raise SystemExit(main())
