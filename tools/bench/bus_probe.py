"""Read-only RS485 health probe (bench 2026-11-30): per driver, N encoder reads (0x31) with a generous deadline --
failures and reply latency -- plus the 47H parameter block (mode, microsteps, response method, baud, address).
Run on the Jetson from a release tree with the serial owner stopped. Never writes to a driver."""
import argparse, json, statistics, sys, time

FIELDS = {0: 'work_mode', 4: 'microsteps', 5: 'en_level', 6: 'direction', 9: 'stall_protect', 11: 'baud_code',
          12: 'slave_addr', 13: 'group_addr', 14: 'respond', 15: 'active_respond', 17: 'button_lock'}


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--port', default='/dev/ttyCH341USB0')
    ap.add_argument('-n', type=int, default=100); ap.add_argument('--addresses', default='1,3')
    a = ap.parse_args(argv)
    sys.path.insert(0, '.')
    from common.gimbal.mks_servo42_rs485 import RS485Bus
    out = {}
    with RS485Bus(a.port, baudrate=256000, timeout=0.1, max_retries=1) as bus:
        for addr in map(int, a.addresses.split(',')):
            lat, fails = [], 0
            for _ in range(a.n):
                t0 = time.perf_counter()
                try:
                    bus.send_command(addr, 0x31, (), response_expected=True, expected_response_len=6, retries=0)
                    lat.append((time.perf_counter() - t0) * 1000)
                except Exception:  # noqa: BLE001
                    fails += 1
                time.sleep(0.005)
            try:
                p = bytes(bus.send_command(addr, 0x47, (), response_expected=True, expected_response_len=34, retries=2))
                params = {name: p[i] for i, name in FIELDS.items() if i < len(p)}; params['hex'] = p.hex()
            except Exception as exc:  # noqa: BLE001
                params = dict(error=repr(exc))
            out[addr] = dict(reads=a.n, failed=fails,
                             latency_ms=None if not lat else dict(p50=round(statistics.median(lat), 2),
                                                                  p95=round(sorted(lat)[int(.95 * (len(lat) - 1))], 2),
                                                                  max=round(max(lat), 2)),
                             params=params)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    raise SystemExit(main())
