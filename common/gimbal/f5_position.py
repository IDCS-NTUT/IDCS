"""MKS SERVO42D/57D F5H (absolute motion by axis) for streamed lead targets; no device imports.

Manual V1.0.9 section 11.4: F5H moves to an absolute coordinate in cumulative multi-turn
encoder counts (the value 0x31 reads, 16384/turn), at `speed` RPM (0-3000) with `acc`
(0-255), and accepts real-time updates of speed and coordinate while running.

Resident use ("f5_lead"): every control tick sends target = position + rate x lead,
clamped inside the approved travel. If commands stop, the motor stops at that target, so
travel after the last command is bounded by |rate| x lead -- the same guarantee the F6
firmware timer gives. Near a travel limit the clamped target is the limit itself, which
the firmware approaches with its own deceleration. Zero rate holds the current position.
"""
from __future__ import annotations

import math

F5_FUNCTION = 0xF5
F5_MAX_RPM = 3000
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


def _scale(axis) -> float:
    """Axis radians per encoder count, exactly as hil_serial converts 0x31 feedback."""
    return 2 * math.pi / (axis.counts_per_rev * axis.gear_ratio) * axis.feedback_sign


def counts_to_rad(axis, counts: int) -> float:
    return counts * _scale(axis) - axis.zero_rad


def rad_to_counts(axis, rad: float) -> int:
    if not math.isfinite(rad):
        raise ValueError('non-finite F5 target')
    value = round((rad + axis.zero_rad) / _scale(axis))
    if not INT32_MIN <= value <= INT32_MAX:
        raise ValueError('F5 target outside int32 coordinate range')
    return value


FULL_STEPS_PER_REV = 200  # 1.8 deg motors: steps_per_rev = 200 x microsteps (3200 at 16, 25600 at 128)


def microsteps(axis) -> float:
    return axis.steps_per_rev / FULL_STEPS_PER_REV


def speed_unit_rpm(axis) -> float:
    """RPM of one F5 speed-field unit. Manual V1.0.9 9.1: calibrated at 16/32/64 subdivisions; others scale from 16
    (128 -> 0.125 RPM, 8 -> 2 RPM). User 2026-11-29: 128 microsteps on yaw and pitch B for finer speed/position."""
    m = microsteps(axis)
    return 1.0 if m in (16, 32, 64) else 16.0 / m


def rate_to_rpm(axis, rate_rad_s: float) -> int:
    """F5 speed FIELD for an axis rate (units of speed_unit_rpm); nonzero rates never encode below one unit."""
    if not math.isfinite(rate_rad_s):
        raise ValueError('non-finite F5 rate')
    rpm = abs(rate_rad_s) * axis.gear_ratio * 60 / (2 * math.pi)
    return 0 if rpm == 0 else min(F5_MAX_RPM, max(1, round(rpm / speed_unit_rpm(axis))))


def rpm_to_rate(axis, rpm: int) -> float:
    """Axis rad/s magnitude of a speed field (nominal; bench-verify like the F6 table)."""
    return rpm * speed_unit_rpm(axis) * 2 * math.pi / (60 * axis.gear_ratio)


def moving_rate(axis, rate_rad_s: float) -> bool:
    """At least one speed unit: smooth F5 speed motion (below: short-lead position steps)."""
    return abs(rate_rad_s) * axis.gear_ratio * 60 / (2 * math.pi) >= speed_unit_rpm(axis)


def lead_target(position: float, rate: float, lead_s: float, low: float, high: float) -> float:
    """Position + rate x lead, clamped to [low, high]; the caller has already applied margins."""
    if not (math.isfinite(position) and math.isfinite(rate) and lead_s > 0 and low < high):
        raise ValueError('invalid F5 lead target inputs')
    if not low <= position <= high:
        raise ValueError('position outside approved travel')
    return min(high, max(low, position + rate * lead_s))


def encode_payload(speed_rpm: int, acc: int, target_counts: int) -> tuple[int, ...]:
    """F5 data bytes after the function code: speed (2, big-endian), acc (1), absAxis (int32 BE)."""
    if type(speed_rpm) is not int or not 0 <= speed_rpm <= F5_MAX_RPM:
        raise ValueError('F5 speed outside 0..3000 RPM')
    if type(acc) is not int or not 0 <= acc <= 255:
        raise ValueError('F5 acc outside 0..255')
    if type(target_counts) is not int or not INT32_MIN <= target_counts <= INT32_MAX:
        raise ValueError('F5 coordinate outside int32')
    return (speed_rpm >> 8, speed_rpm & 0xFF, acc, *target_counts.to_bytes(4, 'big', signed=True))


def decode_payload(payload) -> tuple[int, int, int]:
    """(speed_rpm, acc, target_counts) from F5 data bytes."""
    if len(payload) != 7:
        raise ValueError('F5 payload must be 7 bytes')
    return ((payload[0] << 8) | payload[1], payload[2],
            int.from_bytes(bytes(payload[3:7]), 'big', signed=True))
