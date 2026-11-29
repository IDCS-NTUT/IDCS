"""Set the MKS microsteps of yaw (1) and pitch B (3), keeping each axis's home (bench 2026-11-29).

User 2026-11-29: "do use the higher microstep setting for higher accuracy" (128: speed unit 0.125 RPM, 25600 steps/rev).
Run on the Jetson from a release tree, HIL revoked and the serial owner stopped (this opens the bus directly).
Never touches pitch A (address 2: the user's own En setting, see the memory note).

Per axis: read 47H/31H/33H; already at the target -> skip. The driver's absolute position bookkeeping is in pulses and
is not rescaled by 84H (laptop trial 2026-11-29: a 177-count F5 offset), so after 84H the position is re-zeroed (92H).
To keep the home (= travel limits) where it is, the axis must sit at its zero first: within ZERO_TOL counts, or moved
there with --home-first (slow F5, announce it). Then 84H, 92H, verify 47H byte 4, 31H ~0, 33H 0, and a 1 s hold.

  set_microsteps.py state
  set_microsteps.py set 128 [--home-first]      (16 to go back)
"""
import argparse, json, sys, time

ALLOWED = (1, 3)
ZERO_TOL = 20          # counts (0.44 deg)
HOLD_TOL = 10
PORT = '/dev/ttyCH341USB0'


def state(bus, addr):
    p = bytes(bus.send_command(addr, 0x47, (), response_expected=True, expected_response_len=34, retries=2))
    enc = int.from_bytes(bytes(bus.send_command(addr, 0x31, (), response_expected=True, expected_response_len=6, retries=2)), 'big', signed=True)
    steps = int.from_bytes(bytes(bus.send_command(addr, 0x33, (), response_expected=True, expected_response_len=4, retries=2)), 'big', signed=True)
    return dict(address=addr, microsteps=p[4] or 256, encoder=enc, steps=steps, params=p.hex())


def ack(bus, addr, func, payload, what):
    st = bytes(bus.send_command(addr, func, payload, response_expected=True, expected_response_len=1, retries=2))
    if st != b'\x01':
        raise RuntimeError(f'address {addr}: {what} not acknowledged ({st.hex()})')


def f5(bus, addr, target, field, acc=50):
    payload = [(field >> 8) & 0x0F, field & 0xFF, acc] + list(int(target).to_bytes(4, 'big', signed=True))
    ack(bus, addr, 0xF5, payload, 'F5')


def encoder(bus, addr):
    return int.from_bytes(bytes(bus.send_command(addr, 0x31, (), response_expected=True, expected_response_len=6, retries=2)), 'big', signed=True)


def set_axis(bus, addr, ms, home_first, log=print, sleep=time.sleep):
    if addr not in ALLOWED:
        raise ValueError(f'address {addr} is not yaw (1) or pitch B (3); pitch A is never written')
    s = state(bus, addr)
    if s['microsteps'] == ms:
        return dict(s, result='already set')
    if abs(s['encoder']) > ZERO_TOL:
        if not home_first:
            raise RuntimeError(f"address {addr} is {s['encoder']} counts from its zero; use --home-first (moves it)")
        unit = 1 if s['microsteps'] in (16, 32, 64) else 16 / s['microsteps']
        field = max(1, round(2 / unit))                    # ~2 RPM
        f5(bus, addr, 0, field)
        t0 = time.monotonic()
        while abs(encoder(bus, addr)) > ZERO_TOL:
            if time.monotonic() - t0 > 60: raise RuntimeError(f'address {addr}: did not reach its zero in 60 s')
            sleep(0.2)
        sleep(0.5)
    ack(bus, addr, 0x84, (ms & 0xFF,), f'84H {ms}'); sleep(0.2)
    ack(bus, addr, 0x92, (), '92H'); sleep(0.3)
    after = state(bus, addr)
    if after['microsteps'] != ms or abs(after['encoder']) > ZERO_TOL or after['steps'] != 0:
        raise RuntimeError(f'address {addr}: verify failed {after}')
    f5(bus, addr, after['encoder'], 1); sleep(1.0)
    drift = encoder(bus, addr) - after['encoder']
    if abs(drift) > HOLD_TOL:
        raise RuntimeError(f'address {addr}: hold moved {drift} counts after the change')
    return dict(after, result='set', before=s, hold_drift=drift)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('state', 'set')); ap.add_argument('microsteps', nargs='?', type=int)
    ap.add_argument('--home-first', action='store_true'); ap.add_argument('--port', default=PORT)
    a = ap.parse_args(argv)
    sys.path.insert(0, '.')
    from common.gimbal.mks_servo42_rs485 import RS485Bus
    with RS485Bus(a.port, baudrate=256000, timeout=0.1, max_retries=1) as bus:
        if a.cmd == 'state':
            print(json.dumps([state(bus, x) for x in ALLOWED])); return 0
        if a.microsteps not in (16, 32, 64, 128):
            raise SystemExit('microsteps must be 16, 32, 64 or 128')
        out = []
        for x in ALLOWED:
            out.append(set_axis(bus, x, a.microsteps, a.home_first)); print(json.dumps(out[-1]), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
