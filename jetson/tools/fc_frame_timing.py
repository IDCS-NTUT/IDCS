"""How soon after a 0xFC multi-command frame do the pitch drivers answer again? (+ 40H firmware read)

Bench tool, no intended motion: needs the resident stack NOT owning the bus, pitch enabled and F5-aligned
(92H / startup levelling done). Sequence:
  1. 40H version on addresses 1, 2, 3 (calibration flag, hardware, firmware, boot).
  2. Null check: one FC "hold here" frame (targets = current 0x31, 1 RPM); if A or B moves more than
     --move-limit counts in 0.5 s, F7 both and exit 2.
  3. For each delay d in --delays-ms (shuffled, --repeats each): FC hold frame, wait d, ONE encoder read
     of A with no retry; record answered / not and the reply time. A moving motor aborts as in 2.
Result: success rate per delay and the shortest delay that always answered (the frame's processing cost on
the bus), plus a plain 0x31 round trip for reference. JSON written with exclusive create.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

PA, PB = 2, 3


def parse_version(data: bytes) -> dict:
    """40H payload: cal(b7-4)|hardVer(b3-0), firmVer[3], bootVer."""
    hw = {1: 'S42D_485', 2: 'S42D_CAN', 3: 'S57D_485', 4: 'S57D_CAN'}
    return dict(calibrated=bool(data[0] >> 4), hardware=hw.get(data[0] & 0x0F, data[0] & 0x0F),
                firmware='.'.join(str(b) for b in data[1:4]), boot=hex(data[4]))


def summarize(trials: list[tuple[float, bool, float | None]]) -> dict:
    """trials: (delay_ms, answered, reply_ms). Per-delay rate and the shortest always-answered delay
    above which every longer delay also always answered."""
    by: dict[float, list] = {}
    for d, ok, rt in trials:
        by.setdefault(d, []).append((ok, rt))
    rows = []
    for d in sorted(by):
        oks = [ok for ok, _ in by[d]]; rts = [rt for ok, rt in by[d] if ok and rt is not None]
        rows.append(dict(delay_ms=d, n=len(oks), answered=sum(oks), rate=sum(oks) / len(oks),
                         reply_ms_median=sorted(rts)[len(rts) // 2] if rts else None))
    safe = None
    for row in reversed(rows):
        if row['rate'] < 1.0:
            break
        safe = row['delay_ms']
    return dict(per_delay=rows, shortest_reliable_delay_ms=safe)


def main(argv=None, bus=None, clock=time.monotonic, sleep=time.sleep):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--port', default='/dev/ttyCH341USB0'); p.add_argument('--baud', type=int, default=256000)
    p.add_argument('--delays-ms', default='0,1,2,3,4,5,6,8,10,12,15,20')
    p.add_argument('--repeats', type=int, default=20); p.add_argument('--acc', type=int, default=50)
    p.add_argument('--move-limit', type=int, default=20, help='counts; ~0.44 deg')
    p.add_argument('--seed', type=int, default=1); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f'{a.out} exists (records are never overwritten)')
    if bus is None:
        from jetson.tools.f5_response_sweep import Bus
        bus = Bus(a.port, a.baud)
    rec = dict(args={k: str(v) for k, v in vars(a).items()}, versions={}, trials=[])

    def finish(code, **result):
        rec.update(result)
        with open(a.out, 'x') as fh:
            json.dump(rec, fh, indent=1)
        print(json.dumps({k: v for k, v in rec.items() if k != 'trials'}, indent=1))
        return code

    for addr in (1, 2, 3):
        try:
            rec['versions'][addr] = parse_version(bus.read(addr, 0x40, 5))
        except Exception as exc:  # noqa: BLE001 - old firmware may not answer 40H
            rec['versions'][addr] = dict(error=repr(exc))
    a0, b0 = bus.counts(PA), bus.counts(PB)
    t = clock(); bus.counts(PA); rec['plain_read_ms'] = round((clock() - t) * 1e3, 3)

    def hold_and_check():
        bus.multi_f5([(PA, 1, a.acc, a0), (PB, 1, a.acc, b0)])

    def moved():
        da, db = bus.counts(PA) - a0, bus.counts(PB) - b0
        return max(abs(da), abs(db)) > a.move_limit, (da, db)

    hold_and_check(); sleep(0.5)
    bad, delta = moved()
    if bad:
        for ad in (PA, PB):
            bus.stop(ad)
        return finish(2, ok=False, reason=f'null check moved {delta}: F5 frame != encoder (92H first)')
    plan = [float(d) for d in a.delays_ms.split(',') for _ in range(a.repeats)]
    random.Random(a.seed).shuffle(plan)
    for i, d in enumerate(plan):
        hold_and_check(); sleep(d / 1000.0)
        t = clock(); raw = bus._tx(bus.frame(PA, 0x31), 4 + 6); rt = (clock() - t) * 1e3
        ok = len(raw) == 10 and raw[0] == 0xFB and raw[1] == PA and raw[2] == 0x31 and sum(raw[:-1]) & 0xFF == raw[-1]
        rec['trials'].append((d, ok, round(rt, 3) if ok else None))
        sleep(0.03)  # let any late reply drain before the next frame
        if i % 20 == 19:
            bad, delta = moved()
            if bad:
                for ad in (PA, PB):
                    bus.stop(ad)
                return finish(2, ok=False, reason=f'moved during timing {delta}', **summarize(rec['trials']))
    return finish(0, ok=True, **summarize(rec['trials']))


if __name__ == '__main__':
    raise SystemExit(main())
