"""Move pitch B (addr 3) to an absolute count at 2 RPM, acc 50; wait and report."""
import sys, time; sys.path.insert(0, '.')
from common.gimbal.mks_servo42_rs485 import RS485Bus
target = int(sys.argv[1])
with RS485Bus('/dev/ttyCH341USB0', baudrate=256000, timeout=0.05, max_retries=1) as bus:
    rd = lambda: int.from_bytes(bus.send_command(3, 0x31, response_expected=True, expected_response_len=6, retries=2), 'big', signed=True)
    a_en = bus.send_command(2, 0x3A, response_expected=True, expected_response_len=1, retries=2).hex()
    c0 = rd(); t = target & 0xFFFFFFFF
    bus.send_command(3, 0xF5, (0, 2, 50, t >> 24 & 255, t >> 16 & 255, t >> 8 & 255, t & 255), response_expected=False, retries=0)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 12 and abs(rd() - target) > 10: time.sleep(0.1)
    print('pitch B', c0, '->', rd(), 'target', target, 'A enabled' , a_en)
