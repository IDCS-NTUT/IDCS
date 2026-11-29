"""SIM truth for the camera stage: where the camera points given the motor pose (sysid 2026-11-29, 128 microsteps).

The SIM renderers drew the motor pose, i.e. a stiff mount, so SIM gains did not transfer to the camera loop
(deployments/bench-tuning-20261125/yaw-stickslip: plant_check.py, pitch_stage_128.py):

* yaw: the stage stands still while the motor crosses a 50-90 mrad gap, then follows (play operator; the only model
  that fits both steps and chirps, nrms 0.13-0.27 vs 0.79 linear on the chirp) -> play width + first-order lag.
* pitch: linear, stage = 0.84-0.94 x motor after ~15 ms + 26-60 ms (R2 0.87-0.98) -> gain about the zero, delay, lag.

Used by the software SIM backend (render pose; the controller keeps the motor pose like encoders) and by the SIM HIL
render (motor prediction -> stage). Independent of jetson.motion.backlash (the compensator's own estimate), so the
compensation can be judged against it. All parameters 0 / gain 1 = off (stage = motor). Pure; never raises.
"""
from __future__ import annotations

import math
from collections import deque


class StagePlant:
    def __init__(self, *, yaw_play_rad: float = 0.0, yaw_lag_s: float = 0.0, pitch_gain: float = 1.0,
                 pitch_delay_s: float = 0.0, pitch_lag_s: float = 0.0):
        self.yaw_play = max(0.0, float(yaw_play_rad)); self.yaw_lag = max(0.0, float(yaw_lag_s))
        self.pitch_gain = float(pitch_gain); self.pitch_delay = max(0.0, float(pitch_delay_s))
        self.pitch_lag = max(0.0, float(pitch_lag_s))
        self.reset()

    @classmethod
    def from_tuning(cls, tun) -> "StagePlant":
        return cls(yaw_play_rad=getattr(tun, 'sim_stage_yaw_play_mrad', 0.0) / 1000,
                   yaw_lag_s=getattr(tun, 'sim_stage_yaw_lag_ms', 0.0) / 1000,
                   pitch_gain=getattr(tun, 'sim_stage_pitch_gain', 1.0),
                   pitch_delay_s=getattr(tun, 'sim_stage_pitch_delay_ms', 0.0) / 1000,
                   pitch_lag_s=getattr(tun, 'sim_stage_pitch_lag_ms', 0.0) / 1000)

    @property
    def enabled(self) -> bool:
        return bool(self.yaw_play or self.yaw_lag or self.pitch_gain != 1.0 or self.pitch_delay or self.pitch_lag)

    def reset(self) -> None:
        self._centre = None; self._yaw = None; self._pitch = None; self._t = None
        self._hist: deque = deque(maxlen=400); self._out = None

    @staticmethod
    def _lag(prev, target, dt, tau):
        if prev is None or tau <= 0 or dt <= 0:
            return target
        return prev + (1 - math.exp(-dt / tau)) * (target - prev)

    def update(self, now_ns: int, motor_yaw: float, motor_pitch: float) -> tuple[float, float, float, float]:
        """(stage yaw, stage pitch, yaw rate, pitch rate) at ``now_ns`` for this motor pose."""
        if not self.enabled:
            return motor_yaw, motor_pitch, 0.0, 0.0
        if self._t is not None and now_ns < self._t:      # time went backwards: new session
            self.reset()
        dt = 0.0 if self._t is None else (now_ns - self._t) / 1e9
        # yaw: play operator, then lag
        half = self.yaw_play / 2
        if self._centre is None:
            self._centre = motor_yaw
        elif motor_yaw - self._centre > half:
            self._centre = motor_yaw - half
        elif motor_yaw - self._centre < -half:
            self._centre = motor_yaw + half
        yaw = self._lag(self._yaw, self._centre, dt, self.yaw_lag)
        # pitch: gain about the zero, delay, lag
        self._hist.append((now_ns, self.pitch_gain * motor_pitch))
        target = self._hist[-1][1]
        if self.pitch_delay > 0:
            cut = now_ns - self.pitch_delay * 1e9
            older = [v for t, v in self._hist if t <= cut]
            target = older[-1] if older else self._hist[0][1]
        pitch = self._lag(self._pitch, target, dt, self.pitch_lag)
        rates = (0.0, 0.0) if self._out is None or dt <= 0 else ((yaw - self._out[0]) / dt, (pitch - self._out[1]) / dt)
        self._yaw, self._pitch, self._t, self._out = yaw, pitch, now_ns, (yaw, pitch)
        return yaw, pitch, rates[0], rates[1]
