import sys; sys.path.insert(0, '.')
from common.gimbal.mks_servo42_rs485 import RS485Bus
addr, on = int(sys.argv[1]), sys.argv[2] == 'on'
with RS485Bus('/dev/ttyCH341USB0', baudrate=256000, timeout=0.05, max_retries=1) as bus:
    r = bus.send_command(addr, 0xF3, (1 if on else 0,), response_expected=True, expected_response_len=1, retries=2)
    print('F3', addr, 'on' if on else 'off', 'status', r.hex())
