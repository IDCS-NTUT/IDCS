"""Yaw backlash (lost motion) model, take-up and IMU width estimate (bench 2026-11-25).

The yaw camera stage loses 4.8-6.5 deg at every direction reversal (IMU-integrated stage yaw vs motor pose,
open-loop sweeps 2026-11-25; 3.6-4.2 deg on 2026-11-24). Classic play-operator model:

    the stage stays put while the motor crosses the gap; afterwards it follows at motor -/+ width/2.

* ``stage(motor)`` is the stage-yaw estimate that the controller, HUD and SIM render model see.
* ``rate(controller_rate, motor)`` runs the motor through the gap quickly when the demand points against the
  side the gap rests on (take-up), then hands back the controller's rate. Proportional near the end of the
  gap (time constant ``TAKEUP_TAU_S``) so feedback latency does not overshoot it.
* ``observe(...)`` estimates the width from the IMU: for each move that started with a reversal and crossed
  the gap, width = |motor travel| - |stage travel| (gyro-integrated, bias taken while the motor rests).

Pure functions of the samples it is given; never raises into the motion path.
"""
from __future__ import annotations

import math


class YawBacklash:
    TAKEUP_TAU_S = 0.1          # take-up rate = remaining gap / tau, capped at the configured rate
    MOVE_RATE_RAD_S = 0.01      # motor counts as moving above this |rate|
    REST_S = 0.3                # a move ends after this long at rest (or at a reversal)
    MIN_MOTOR_TRAVEL_RAD = 0.10 # a move must exceed this for a width measurement
    MIN_STAGE_TRAVEL_RAD = 0.03 # ... and the stage must have moved at least this (gap crossed)
    ALPHA = 0.3                 # width estimate smoothing per accepted measurement

    def __init__(self, width_rad: float, *, max_width_rad: float = 0.175, takeup_rate_rad_s: float = 0.4,
                 adapt: bool = True):
        self.width = max(0.0, min(float(width_rad), max_width_rad))
        self.max_width = max_width_rad; self.takeup_rate = takeup_rate_rad_s; self.adapt = adapt
        self.centre = None      # stage estimate (rad, motor frame)
        # IMU estimator state
        self._last_ns = None; self._bias = 0.0; self._rest_s = 0.0
        self._move = None       # dict(dir, motor0, stage_int, reversal)
        self._last_dir = 0; self._last_engaged = False; self.measurements = []
        self.diag = dict(samples=0, no_imu=0, bad_dt=0, moves=0, finished=0, error=None, last_reject=None)

    @property
    def enabled(self) -> bool:
        return self.width > 0.0

    # -- play operator ------------------------------------------------------------------------------------
    def stage(self, motor: float) -> float:
        if not self.enabled:
            return motor
        half = self.width / 2
        if self.centre is None:
            self.centre = motor                      # unknown side at start: assume centred in the gap
        elif motor - self.centre > half:
            self.centre = motor - half
        elif motor - self.centre < -half:
            self.centre = motor + half
        return self.centre

    def remaining(self, direction: int, motor: float) -> float:
        """Motor travel still needed in ``direction`` before the stage moves (0 when the gap is taken up)."""
        if not self.enabled or self.centre is None or direction == 0:
            return 0.0
        half = self.width / 2
        edge = self.centre + half if direction > 0 else self.centre - half
        return max(0.0, (edge - motor) * direction)

    def rate(self, controller_rate: float, motor: float, rate_limit: float) -> float:
        if not self.enabled or controller_rate == 0.0:
            return controller_rate
        d = 1 if controller_rate > 0 else -1
        gap = self.remaining(d, motor)
        if gap <= 1e-4:
            return controller_rate
        boost = min(self.takeup_rate, rate_limit, max(abs(controller_rate), gap / self.TAKEUP_TAU_S))
        return d * max(abs(controller_rate), boost)

    # -- IMU width estimate -------------------------------------------------------------------------------
    def observe(self, now_ns: int, motor: float, motor_rate: float, stage_rate: float | None) -> None:
        """Feed one sample: motor yaw (rad), the commanded yaw rate (rad/s; segments the moves) and the IMU
        stage yaw rate (rad/s, any sign)."""
        try:
            self.diag['samples'] += 1
            last = self._last_ns; self._last_ns = now_ns
            if stage_rate is None or last is None:
                self.diag['no_imu'] += stage_rate is None
                return
            dt = (now_ns - last) / 1e9
            if not 0 < dt < 0.2:
                self.diag['bad_dt'] += 1
                return
            self.diag['max_cmd'] = round(max(self.diag.get('max_cmd', 0.0), abs(motor_rate)), 4)
            self.diag['max_stage'] = round(max(self.diag.get('max_stage', 0.0), abs(stage_rate)), 4)
            moving = abs(motor_rate) > self.MOVE_RATE_RAD_S
            d = (1 if motor_rate > 0 else -1) if moving else 0
            if not moving:
                self._rest_s += dt
                self._bias += 0.05 * (stage_rate - self._bias)        # slow bias tracking while at rest
                if self._move is not None and self._rest_s >= self.REST_S:
                    self._finish(motor)
                return
            self._rest_s = 0.0
            if self._move is not None and d != self._move['dir']:
                self._finish(motor)                                     # reversal without a rest
            if self._move is None:
                self.diag['moves'] += 1
                self._move = dict(dir=d, motor0=motor, stage_int=0.0, reversal=self._last_dir == -d and self._last_engaged)
            self._move['stage_int'] += (stage_rate - self._bias) * dt
        except Exception as exc:                                        # never affects motion
            self._move = None; self.diag['error'] = repr(exc)[:120]

    def _finish(self, motor: float) -> None:
        move, self._move = self._move, None
        self._last_dir = move['dir']
        motor_travel = abs(motor - move['motor0']); stage_travel = abs(move['stage_int'])
        # Only a move that engaged the stage leaves the gap fully on its side; after a partial crossing
        # (closed-loop dithers in ROI tracking) the next reversal measured 51-60 instead of 87-90 mrad.
        self._last_engaged = stage_travel >= self.MIN_STAGE_TRAVEL_RAD
        self.diag['finished'] += 1
        self.diag['last_reject'] = dict(rev=move['reversal'], motor_mrad=round(1000 * motor_travel, 1),
                                        stage_mrad=round(1000 * stage_travel, 1))
        if not (move['reversal'] and motor_travel >= self.MIN_MOTOR_TRAVEL_RAD
                and stage_travel >= self.MIN_STAGE_TRAVEL_RAD):
            return
        measured = motor_travel - stage_travel
        if not 0.0 <= measured <= self.max_width or not math.isfinite(measured):
            return
        self.measurements.append(round(measured, 4)); del self.measurements[:-20]
        if self.adapt:
            self.width += self.ALPHA * (measured - self.width)

    def stats(self) -> dict:
        return dict(width_mrad=round(1000 * self.width, 1), adapt=self.adapt,
                    measurements_mrad=[round(1000 * m, 1) for m in self.measurements[-8:]], diag=dict(self.diag))
