"""Move pitch to an A-count target with B at the exact mirror (B = offset - A), from the shared 92H zero.

Bench tool (replaces /home/idcs/gate1/centre_pitch.py, which mirrored B relative to its current reading
and so preserved and accumulated any A/B offset -- 2026-11-23: 1.3 deg over a sysid session). Also
re-centres an accumulated offset: B is driven back to the mirror of A through the couplings' play.

Guards (F7 both, exit 2): A outside the window, overtravel past the target, mirror error above
--hard-deg at any time, timeout. Reports the mirror error before and after (counts and degrees).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

CPR = 16384
PA, PB = 2, 3


def main(argv=None, bus=None, clock=time.monotonic, sleep=time.sleep):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--port', default='/dev/ttyCH341USB0'); p.add_argument('--baud', type=int, default=256000)
    p.add_argument('--target-a', type=int, required=True, help='A counts (+ = down; 0 = level after 92H)')
    p.add_argument('--pitch-b-offset', type=int, default=0)
    p.add_argument('--rpm', type=int, default=2); p.add_argument('--acc', type=int, default=50)
    p.add_argument('--min-a', type=int, default=-2048); p.add_argument('--max-a', type=int, default=455)
    p.add_argument('--hard-deg', type=float, default=1.5)
    p.add_argument('--record', type=Path, default=None)
    a = p.parse_args(argv)
    if not a.min_a <= a.target_a <= a.max_a:
        raise SystemExit('target outside the pitch window')
    if bus is None:
        from jetson.tools.f5_response_sweep import Bus
        bus = Bus(a.port, a.baud)
    hard = round(a.hard_deg / 360 * CPR)
    a0, b0 = bus.counts(PA), bus.counts(PB)
    before = a0 + b0 - a.pitch_b_offset
    rec = dict(start=(a0, b0), mirror_before=before)

    def stop(reason):
        for ad in (PA, PB):
            try: bus.stop(ad)
            except Exception: pass
        rec.update(ok=False, reason=reason); finish(); print('ABORT:', reason); sys.exit(2)

    def finish():
        if a.record is not None:
            with open(a.record, 'x') as fh:
                json.dump(rec, fh, indent=1)

    if abs(before) > hard:
        stop(f'mirror error {before} counts already above the hard limit; inspect the couplings')
    ta, tb = a.target_a, a.pitch_b_offset - a.target_a
    bus.multi_f5([(PA, a.rpm, a.acc, ta), (PB, a.rpm, a.acc, tb)]); sleep(0.02)
    t_end = clock() + 3 + abs(ta - a0) / CPR * 60 / a.rpm * 2
    while True:
        ca, cb = bus.counts(PA), bus.counts(PB)
        if not a.min_a - 30 <= ca <= a.max_a + 30: stop(f'A {ca} outside the window')
        if abs(ca - a0) > abs(ta - a0) + 40: stop(f'overtravel: A {ca} for target {ta}')
        if abs(ca + cb - a.pitch_b_offset) > hard: stop(f'mirror error {ca + cb - a.pitch_b_offset} counts')
        if (abs(ca - ta) <= 10 and abs(cb - tb) <= 10 and bus.read(PA, 0xF1, 1)[0] == 1
                and bus.read(PB, 0xF1, 1)[0] == 1):
            break
        if clock() > t_end: stop(f'timeout at A {ca} B {cb} (targets {ta} {tb})')
        sleep(0.01)
    sleep(0.4)
    ca, cb = bus.counts(PA), bus.counts(PB)
    rec.update(ok=True, end=(ca, cb), mirror_after=ca + cb - a.pitch_b_offset)
    finish()
    print(f'centred: A {ca} B {cb}; mirror error {before} -> {ca + cb - a.pitch_b_offset} counts '
          f'({before * 360 / CPR:.2f} -> {(ca + cb - a.pitch_b_offset) * 360 / CPR:.2f} deg)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
