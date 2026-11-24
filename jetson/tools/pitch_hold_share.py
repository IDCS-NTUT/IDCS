"""Switch pitch motor A in or out of the hold (single-motor pitch, user decision 2026-11-23).

B drives and senses pitch for every motion (A's drive chain shifted ~2.6 deg relative to B during
motion, without a visible coupling slip). A only shares the load while parked:
  off: disable A (its shaft follows freely) -- before any sweep, gain run or HIL session.
  on:  enable A where it is (target = current position, so it holds without fighting B) -- when parked.
Bench tool; the resident stack must not own the bus. Prints and records the before/after state.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
PA = 2


def main(argv=None, bus=None, sleep=time.sleep):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('state', choices=('on', 'off'))
    p.add_argument('--port', default='/dev/ttyCH341USB0'); p.add_argument('--baud', type=int, default=256000)
    p.add_argument('--record', type=Path, default=None)
    a = p.parse_args(argv)
    if bus is None:
        from jetson.tools.f5_response_sweep import Bus
        bus = Bus(a.port, a.baud)
    want = 1 if a.state == 'on' else 0
    before = bus.read(PA, 0x3A, 1)[0]
    now = before
    for _ in range(4):  # after an enable the driver may need a moment (seen after 80H restarts)
        if now == want:
            break
        bus._tx(bus.frame(PA, 0xF3, bytes([want])), 5)
        sleep(0.4)
        now = bus.read(PA, 0x3A, 1)[0]
    err = int.from_bytes(bus.read(PA, 0x39, 4), 'big', signed=True) * 360 / 51200
    rec = dict(state=a.state, enabled_before=before, enabled_after=now, a_counts=bus.counts(PA), a_error_deg=round(err, 2))
    if a.record is not None:
        with open(a.record, 'x') as fh:
            json.dump(rec, fh)
    print(json.dumps(rec))
    if now != want:
        raise SystemExit(f'pitch A did not switch {a.state}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
