"""Read-only RS485 listen (bench 2026-11-30): with nobody transmitting, a healthy bus is silent. Counts and shows
unsolicited bytes for --seconds, then reads each driver's protection/stall status (3EH) and enable state (3AH:
01 enabled, 00 disabled). Serial owner must be stopped. Never writes to a driver except the status queries."""
import argparse, json, sys, time


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--port', default='/dev/ttyCH341USB0')
    ap.add_argument('--seconds', type=float, default=5.0); ap.add_argument('--addresses', default='1,2,3')
    a = ap.parse_args(argv)
    import serial
    s = serial.Serial(a.port, 256000, timeout=0.05)
    s.reset_input_buffer()
    end = time.monotonic() + a.seconds; got = bytearray(); bursts = 0
    while time.monotonic() < end:
        chunk = s.read(256)
        if chunk:
            bursts += 1; got += chunk
    s.close()
    print(json.dumps(dict(listen_s=a.seconds, unsolicited_bytes=len(got), bursts=bursts,
                          first_bytes=got[:48].hex(' '))))
    sys.path.insert(0, '.')
    from common.gimbal.mks_servo42_rs485 import RS485Bus
    with RS485Bus(a.port, baudrate=256000, timeout=0.1, max_retries=1) as bus:
        for addr in map(int, a.addresses.split(',')):
            row = dict(address=addr)
            for name, func in (('protect_status_3E', 0x3E), ('enabled_3A', 0x3A)):
                try:
                    row[name] = bytes(bus.send_command(addr, func, (), response_expected=True,
                                                       expected_response_len=1, retries=2)).hex()
                except Exception as exc:  # noqa: BLE001
                    row[name] = None; row[name + '_error'] = repr(exc)[:120]
            print(json.dumps(row))


if __name__ == '__main__':
    raise SystemExit(main())
