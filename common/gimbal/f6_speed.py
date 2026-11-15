"""Measured MKS SERVO42 F6 speed model; no serial or device imports.

Shared by the RS485 driver (what the wire sends), the bridge's rate caps and
the simulated mount (what the motor actually runs), so all three agree.
"""

from __future__ import annotations

import math


# Measured F6 speed per commanded integer level, in microsteps/s at the
# deployed 16x subdivision (3200 microsteps/rev). Bench probes 2026-09-27,
# timed F6 re-sent every 20 ms, acc 0 and 10 identical: levels 1/2/3/5 on all
# three motors, 4 and 6-10 on yaw. Level n runs at roughly (n + 1) RPM, not n.
# Level 9 is interpolated; levels above 10 are extrapolated as (n + 1).
F6_MEASURED_MICROSTEPS_PER_S = {
    1: 114.0, 2: 164.0, 3: 228.0, 4: 279.0, 5: 342.0,
    6: 392.0, 7: 454.0, 8: 503.0, 10: 611.0,
}
F6_TABLE_MICROSTEPS_PER_REV = 3200
F6_MAX_LEVEL = 3000


def _f6_level_microsteps_per_s(level: int) -> float:
    table = F6_MEASURED_MICROSTEPS_PER_S
    top = max(table)
    if level == 0:
        return 0.0
    if level in table:
        return table[level]
    if level > top:
        return table[top] * (level + 1) / (top + 1)
    below = max(k for k in table if k < level)
    above = min(k for k in table if k > level)
    fraction = (level - below) / (above - below)
    return table[below] + fraction * (table[above] - table[below])


def f6_level_speed_rad_s(level: int, gear_ratio: float = 1.0) -> float:
    """Measured axis rate produced by a signed integer F6 level."""

    if not math.isfinite(gear_ratio) or gear_ratio <= 0.0:
        raise ValueError("gear_ratio must be positive and finite")
    magnitude = _f6_level_microsteps_per_s(min(abs(int(level)), F6_MAX_LEVEL))
    motor_rad_s = magnitude * 2.0 * math.pi / F6_TABLE_MICROSTEPS_PER_REV
    return math.copysign(motor_rad_s / gear_ratio, level) if level else 0.0


def f6_level_for_rate(
    omega_rad_s: float, gear_ratio: float = 1.0, max_rate_rad_s: float | None = None
) -> int:
    """Signed F6 level whose measured speed is nearest the request.

    The chosen level never runs faster than ``max_rate_rad_s`` (axis rad/s),
    so a rate cap is a cap on actual motion, not on the nominal RPM field.
    Requests below half the slowest nonzero speed encode as zero.
    """

    if not math.isfinite(omega_rad_s):
        raise ValueError("omega_rad_s must be finite")
    target = abs(omega_rad_s)
    cap = math.inf if max_rate_rad_s is None else abs(max_rate_rad_s)
    level, best = 0, target
    candidate = 1
    while candidate <= F6_MAX_LEVEL:
        speed = abs(f6_level_speed_rad_s(candidate, gear_ratio))
        if speed > cap:
            break
        error = abs(speed - target)
        if error < best:
            level, best = candidate, error
        elif speed > target:
            break
        candidate += 1
    return int(math.copysign(level, omega_rad_s)) if level else 0


def min_f6_speed_rad_s(gear_ratio: float = 1.0) -> float:
    """Slowest nonzero speed F6 can produce on an axis."""

    return abs(f6_level_speed_rad_s(1, gear_ratio))


def encode_speed_level_payload(level: int, acc: int) -> tuple[int, int, int]:
    """Established F6 signed level/direction and acceleration encoding."""
    speed_value = min(abs(int(level)), F6_MAX_LEVEL)
    acc_byte = int(min(max(acc, 0), 255))
    byte4 = ((0x01 if level < 0 else 0x00) << 7) | ((speed_value >> 8) & 0x0F)
    return byte4, speed_value & 0xFF, acc_byte


def encode_speed_payload(omega_rad_s, acc, gear_ratio, max_rate_rad_s=None):
    return encode_speed_level_payload(f6_level_for_rate(omega_rad_s, gear_ratio, max_rate_rad_s), acc)


def encode_timed_speed_payload(omega_rad_s, *, acc, gear_ratio, max_rate, runtime_ms):
    """Existing bridge F6 timer encoding, in big-endian 10ms units."""
    if runtime_ms <= 0:
        raise ValueError('runtime_ms must be positive')
    units = max(1, min(0xFFFFFFFF, int(math.ceil(runtime_ms / 10.0))))
    return (*encode_speed_payload(omega_rad_s, acc, gear_ratio, max_rate), *units.to_bytes(4, 'big'))
