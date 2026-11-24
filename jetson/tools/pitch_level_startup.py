"""Startup pitch levelling from the pitch-stage IMU (bench/startup tool, user request 2026-11-22).

Needs: the resident stack NOT owning the RS485 bus, the pitch motors enabled, the user's motion
authorization, and someone able to see the gimbal (pitch moves up to MAX_CORRECTION, 20 deg).

Sequence (rules and limits in common/gimbal/pitch_level.py):
  92H A+B at the current position -> null move -> IMU-averaged level move(s), synchronized A/B F5,
  slow (--rpm, --acc) -> 92H at level -> null move -> record JSON (exclusive create) with the
  IMU-minus-encoder baseline for the slip monitor.
Every motion step watches the A/B mirror (twist), the travel from the start, and replies; any
violation sends F7 to both pitch motors and exits 2. A refusal before motion exits 3.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.gimbal import pitch_level as pl  # noqa: E402
from common.gimbal.slip_monitor import ImuMount, imu_pitch_up_rad  # noqa: E402
from jetson.motion.imu_sampler import Mpu9255 as _Mpu9255  # noqa: E402

PA, PB = 2, 3


class Mpu9255(_Mpu9255):
    """Shared reader (jetson/motion/imu_sampler.py); wakes the MPU only if it is asleep."""

    def average(self, seconds=1.0, hz=100):
        """Mean accel and a stillness measure: the largest change between the first- and second-half
        means of the gyro (rad/s). Stepper holding vibration reaches the IMU (DLPF off by default:
        per-sample gyro spread ~0.01 rad/s, tilt jitter ~0.5 deg) but averages out; real motion of the
        stage shifts the half means (bench 2026-11-23)."""
        n = max(4, int(seconds * hz)); acc = [0.0] * 3; gyros = []
        for _ in range(n):
            a, g = self.read(); acc = [acc[i] + a[i] / n for i in range(3)]
            gyros.append(g); time.sleep(1 / hz)
        h = n // 2
        first = [sum(g[i] for g in gyros[:h]) / h for i in range(3)]
        second = [sum(g[i] for g in gyros[h:]) / (n - h) for i in range(3)]
        return acc, max(abs(first[i] - second[i]) for i in range(3))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--port', default='/dev/ttyCH341USB0'); p.add_argument('--baud', type=int, default=256000)
    p.add_argument('--rpm', type=int, default=2); p.add_argument('--acc', type=int, default=50)
    p.add_argument('--imu-bus', type=int, default=7)
    p.add_argument('--null-max', type=int, default=pl.NULL_MAX_COUNTS,
        help='null-move limit in counts; a frame mismatch moves ~70 (bench 2026-11-22), both pitch motors coupled ~25')
    p.add_argument('--settle-s', type=float, default=1.5, help='wait before each IMU averaging window')
    p.add_argument('--static-gyro', type=float, default=0.005,
                   help='max change of the mean gyro between the halves of the averaging window (rad/s)')
    p.add_argument('--record', required=True, help='JSON record path (must not exist)')
    a = p.parse_args(argv)
    from f5_response_sweep import Bus  # same bench bus helpers as the sysid tool

    mount = ImuMount(); rec = dict(started=time.time(), args=vars(a), steps=[])
    out = Path(a.record)
    if out.exists():
        raise SystemExit(f'{out} exists (records are never overwritten)')
    bus = Bus(a.port, a.baud); imu = Mpu9255(a.imu_bus)

    def save(result):
        rec['result'] = result
        with open(out, 'x') as fh:
            json.dump(rec, fh, indent=1)

    def stop(reason, code=2):
        for ad in (PA, PB):
            try: bus.stop(ad)
            except Exception: pass
        save(dict(ok=False, reason=reason)); print('ABORT:', reason); sys.exit(code)

    def step(name, **kw):
        kw['name'] = name; rec['steps'].append(kw); print(json.dumps(kw))

    def zero_here():
        for ad in (PA, PB):
            r = bus.read(ad, 0x92, 1)
            if r[0] != 1: stop(f'92H failed on {ad}')
        time.sleep(0.2); c = (bus.counts(PA), bus.counts(PB)); step('92H', counts=c)
        if c != (0, 0) and max(map(abs, c)) > 3: stop(f'encoders not zero after 92H: {c}')

    def null_move():
        a0, b0 = bus.counts(PA), bus.counts(PB); dev = 0; t0 = time.monotonic(); trace = []
        while time.monotonic() - t0 < 1.0:
            bus.multi_f5([(PA, 1, a.acc, a0), (PB, 1, a.acc, b0)]); time.sleep(0.02)
            da, db = bus.counts(PA) - a0, bus.counts(PB) - b0; dev = max(dev, abs(da), abs(db))
            trace.append((round(time.monotonic() - t0, 2), da, db))
            if dev > a.null_max: stop(f'null move moved {dev} counts (A {da}, B {db}; trace {trace[-6:]}): F5 frame != encoder')
        step('null_move', max_deviation_counts=dev, trace_ab=trace[::5])

    def imu_pitch():
        # The stage keeps swaying briefly after streamed hold frames or a move (bench 2026-11-23):
        # settle first, then up to three averaging windows.
        for attempt in range(3):
            time.sleep(a.settle_s)
            acc, gmax = imu.average()
            step('imu_window', attempt=attempt, mean_gyro_change=round(gmax, 5))
            if gmax <= a.static_gyro:
                break
        else:
            stop(f'IMU not static (mean gyro changed {gmax:.4f} rad/s within the window, 3 tries)', 3)
        ax, ay, az = acc; roll = math.atan2(-ay, az)
        return imu_pitch_up_rad(ax, ay, az, mount), roll, acc

    def move(mv):
        # Absolute mirror from the shared 92H zero (B = -A): relative mirroring let offsets accumulate.
        a0, b0 = bus.counts(PA), bus.counts(PB); ta = a0 + mv.delta_a; tb = -ta
        bus.multi_f5([(PA, a.rpm, a.acc, ta), (PB, a.rpm, a.acc, tb)]); time.sleep(0.02)
        t_lim = time.monotonic() + 3 + abs(mv.up_rad) / (a.rpm * 2 * math.pi / 60) * 2
        while True:
            ca, cb = bus.counts(PA), bus.counts(PB)
            if not pl.mirror_ok(ca, cb): stop(f'A/B twist during levelling: A {ca} B {cb}')
            if abs(ca - a0) > abs(mv.delta_a) + pl.NULL_MAX_COUNTS: stop(f'overtravel {ca - a0} for {mv.delta_a}')
            if abs(ca - ta) <= 10 and bus.read(PA, 0xF1, 1)[0] == 1 and bus.read(PB, 0xF1, 1)[0] == 1: break
            if time.monotonic() > t_lim: stop(f'move timeout at {ca},{cb} target {ta},{tb}')
            time.sleep(0.01)
        time.sleep(0.8); step('move', up_deg=round(math.degrees(mv.up_rad), 3), counts=(bus.counts(PA), bus.counts(PB)))

    for ad in (PA, PB):
        if bus.read(ad, 0x3A, 1)[0] != 1: stop(f'pitch motor {ad} not enabled', 3)
    zero_here(); null_move()
    for i in range(pl.MAX_ITERATIONS + 1):
        pitch, roll, acc = imu_pitch()
        step('imu', iteration=i, pitch_up_deg=round(math.degrees(pitch), 3), roll_deg=round(math.degrees(roll), 2), acc=acc)
        try:
            mv = pl.plan_level_move(pitch, roll)
        except ValueError as e:
            stop(str(e), 3)
        if mv is None: break
        if i == pl.MAX_ITERATIONS: stop(f'not level after {i} moves ({math.degrees(pitch):.2f} deg)')
        move(mv)
    zero_here(); null_move()
    pitch, roll, _ = imu_pitch()
    save(dict(ok=True, imu_pitch_at_zero_deg=round(math.degrees(pitch), 3), imu_baseline_rad=pitch,
              roll_deg=round(math.degrees(roll), 2)))
    print(f'LEVEL: encoder zero = level, IMU {math.degrees(pitch):+.2f} deg; record {out}')


if __name__ == '__main__':
    main()
