"""Direct pitch move at 0.2 rad/s, B (3) drives up/down by one F5 target, A (2) mirrored; reads 32H speed + 0x31."""
import json, math, sys, time
sys.path.insert(0, '.')
from common.gimbal.mks_servo42_rs485 import RS485Bus
out = open(sys.argv[1], 'a'); CPR = 16384; RATE = 0.2; DUR = 2.5; ACC = 50; A, B = 2, 3
rpm = max(1, round(RATE * 60 / (2 * math.pi))); span = round(RATE * DUR * CPR / (2 * math.pi))
def log(**kw): kw['wall'] = time.time(); out.write(json.dumps(kw) + '\n'); out.flush()
def payload(speed, acc, counts):
    counts &= 0xFFFFFFFF
    return (speed >> 8 & 0xFF, speed & 0xFF, acc, counts >> 24 & 0xFF, counts >> 16 & 0xFF, counts >> 8 & 0xFF, counts & 0xFF)
with RS485Bus('/dev/ttyCH341USB0', baudrate=256000, timeout=0.05, max_retries=1) as bus:
    def counts(a): return int.from_bytes(bus.send_command(a, 0x31, response_expected=True, expected_response_len=6, retries=2), 'big', signed=True)
    def speed(a): return int.from_bytes(bus.send_command(a, 0x32, response_expected=True, expected_response_len=2, retries=1), 'big', signed=True)
    def release_a():
        bus.send_command(A, 0xF3, (0,), response_expected=True, expected_response_len=1, retries=1); time.sleep(0.1)
        bus.send_command(A, 0xF3, (1,), response_expected=True, expected_response_len=1, retries=1)
    release_a(); time.sleep(0.3)
    for direction in (1, -1):                       # +1 = pitch up (B +counts, A -counts)
        a0, b0 = counts(A), counts(B); log(phase='start', direction=direction, a=a0, b=b0, rpm=rpm, span=span)
        bus.send_command(B, 0xF5, payload(rpm, ACC, b0 + direction * span), response_expected=False, retries=0)
        bus.send_command(A, 0xF5, payload(rpm, ACC, a0 - direction * span), response_expected=False, retries=0)
        t0 = time.monotonic()
        while time.monotonic() - t0 < DUR + 1.0:
            log(phase='move', direction=direction, t=round(time.monotonic() - t0, 3), rpm_b=speed(B), rpm_a=speed(A), b=counts(B) - b0, a=counts(A) - a0)
            time.sleep(0.03)
        release_a(); time.sleep(0.4)
        log(phase='end', direction=direction, a=counts(A) - a0, b=counts(B) - b0)
