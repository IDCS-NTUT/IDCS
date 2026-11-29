"""Yaw (address 1) MKS work mode: SR_CLOSE (04H) or SR_vFOC (05H) (bench 2026-11-29).

User 2026-11-29: "also test later to see if vFOC works to reduce the dragging on yaw". vFOC adapts the phase current up
to the configured working current (manual 3.2: "self-adaption, the Max current is Ma"); it never exceeds Ma, so this is
not a current increase. Hold current (9BH) does not apply in vFOC. Only yaw: pitch A (2) is never written and pitch B
stays as it is.

Run on the Jetson from a release tree, HIL revoked and the serial owner stopped (this opens the bus directly).
The axis is held where it is (F5 to its own position) before and after the change; a 1 s hold check follows.

  yaw_work_mode.py state
  yaw_work_mode.py set vfoc|close
"""
import argparse, json, sys, time

ADDRESS = 1
MODES = {'close': 0x04, 'vfoc': 0x05}
NAMES = {0: 'CR_OPEN', 1: 'CR_CLOSE', 2: 'CR_vFOC', 3: 'SR_OPEN', 4: 'SR_CLOSE', 5: 'SR_vFOC'}
HOLD_TOL = 10          # counts
PORT = '/dev/ttyCH341USB0'


def state(bus, addr=ADDRESS):
    p = bytes(bus.send_command(addr, 0x47, (), response_expected=True, expected_response_len=34, retries=2))
    enc = int.from_bytes(bytes(bus.send_command(addr, 0x31, (), response_expected=True, expected_response_len=6,
                                                retries=2)), 'big', signed=True)
    return dict(address=addr, mode=p[0], mode_name=NAMES.get(p[0], f'?{p[0]}'), microsteps=p[4] or 256,
                encoder=enc, params=p.hex())


def ack(bus, addr, func, payload, what):
    st = bytes(bus.send_command(addr, func, payload, response_expected=True, expected_response_len=1, retries=2))
    if st != b'\x01':
        raise RuntimeError(f'address {addr}: {what} not acknowledged ({st.hex()})')


def hold(bus, addr, target):
    ack(bus, addr, 0xF5, [0, 1, 50] + list(int(target).to_bytes(4, 'big', signed=True)), 'F5 hold')


def set_mode(bus, mode, *, addr=ADDRESS, sleep=time.sleep):
    if addr != ADDRESS:
        raise ValueError('yaw (address 1) only')
    code = MODES[mode]
    before = state(bus, addr)
    if before['mode'] == code:
        return dict(before, result='already set')
    if before['mode'] not in MODES.values():
        raise RuntimeError(f"address {addr} is in {before['mode_name']}, not a serial closed-loop mode; not touching it")
    ack(bus, addr, 0x82, (code,), f'82H {code:02X}'); sleep(0.3)
    after = state(bus, addr)
    if after['mode'] != code:
        raise RuntimeError(f'address {addr}: mode verify failed {after}')
    changed = [i for i, (a, b) in enumerate(zip(bytes.fromhex(before['params']), bytes.fromhex(after['params'])))
               if a != b and i != 0]
    hold(bus, addr, after['encoder']); sleep(1.0)
    drift = state(bus, addr)['encoder'] - after['encoder']
    if abs(drift) > HOLD_TOL:
        raise RuntimeError(f'address {addr}: hold moved {drift} counts after the mode change')
    return dict(after, result='set', before=before, other_param_bytes_changed=changed, hold_drift=drift)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('state', 'set')); ap.add_argument('mode', nargs='?', choices=tuple(MODES))
    ap.add_argument('--port', default=PORT)
    a = ap.parse_args(argv)
    sys.path.insert(0, '.')
    from common.gimbal.mks_servo42_rs485 import RS485Bus
    with RS485Bus(a.port, baudrate=256000, timeout=0.1, max_retries=1) as bus:
        if a.cmd == 'state':
            print(json.dumps(state(bus))); return 0
        if a.mode is None:
            raise SystemExit('set needs vfoc or close')
        print(json.dumps(set_mode(bus, a.mode)), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
