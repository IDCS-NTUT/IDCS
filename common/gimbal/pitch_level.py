"""Startup pitch levelling: plan and acceptance rules (pure logic; the I/O lives in
jetson/tools/pitch_level_startup.py).

Sequence (user decision 2026-11-22, IMU on the pitch stage aligned with the camera):
  1. 92H on A and B at the current position -> F5 frame == encoder frame (no motion).
  2. F5 null move ("hold here") must stay within NULL_MAX_COUNTS.
  3. Average the IMU while static; move pitch by the IMU error (synchronized A/B F5), up to
     MAX_ITERATIONS times, until |IMU pitch| <= LEVEL_TOL_RAD.
  4. 92H again at level -> encoder zero == level; null move again.
  5. Record the IMU-minus-encoder baseline for the slip monitor.
Refusals: correction larger than MAX_CORRECTION_RAD (IMU mount/reading suspect, or the stage is far
outside the -10..+45 deg window), IMU not static, roll beyond MAX_ROLL_RAD (IMU loose/tilted).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

CPR = 16384
RAD_PER_COUNT = 2 * math.pi / CPR
LEVEL_TOL_RAD = math.radians(0.15)
MAX_CORRECTION_RAD = math.radians(20.0)
MAX_STEP_RAD = math.radians(20.0)
MAX_ITERATIONS = 3
NULL_MAX_COUNTS = 20          # 0.44 deg; bench null moves held 6-11 counts
MAX_ROLL_RAD = math.radians(6.0)
MIRROR_MAX_COUNTS = 23        # 0.5 deg A/B twist during a levelling move


@dataclass(frozen=True)
class LevelMove:
    up_rad: float
    delta_a: int   # +A counts = DOWN
    delta_b: int   # B mirrored


def plan_level_move(pitch_up_rad: float, roll_rad: float = 0.0) -> LevelMove | None:
    """Move needed to bring the measured pitch (up +, from the IMU) to level, or None if already level.
    Raises ValueError when the request is not safe to execute automatically."""
    if not math.isfinite(pitch_up_rad) or not math.isfinite(roll_rad):
        raise ValueError('IMU reading not finite')
    if abs(roll_rad) > MAX_ROLL_RAD:
        raise ValueError(f'IMU roll {math.degrees(roll_rad):.1f} deg: IMU loose or mount changed')
    if abs(pitch_up_rad) <= LEVEL_TOL_RAD:
        return None
    if abs(pitch_up_rad) > MAX_CORRECTION_RAD:
        raise ValueError(f'pitch {math.degrees(pitch_up_rad):.1f} deg from level: too far for automatic levelling')
    up = -pitch_up_rad
    da = -round(up / RAD_PER_COUNT)
    return LevelMove(up, da, -da)


def null_move_ok(max_deviation_counts: int) -> bool:
    return 0 <= max_deviation_counts <= NULL_MAX_COUNTS


def mirror_ok(da: int, db: int) -> bool:
    """A and B moved by opposite amounts (rigid shaft, opposite mounting)."""
    return abs(da + db) <= MIRROR_MAX_COUNTS
