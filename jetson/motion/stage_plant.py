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


CONTACT_KEYS = ("gain", "width_rad", "wn_rad_s", "zeta", "viscous_per_s", "coulomb_rad_s2", "a_load_rad_s2",
                "log_stiffness_ratio")
CONTACT_DT_S = 0.001


def _contact(p0, p1, stiffness, damping):
    """Average contact contribution along the predicted relative-position step (tools/stage_backlash_inertia.py)."""
    if p0 <= 0 and p1 <= 0:
        return 0., 0.
    if p0 >= 0 and p1 >= 0:
        fraction, penetration = 1., (p0 + p1) / 2
    else:
        depth = max(p0, p1)
        fraction, penetration = depth / abs(p1 - p0), depth / 2
    return fraction * stiffness * penetration, fraction * damping


class ContactAxis:
    """Streaming copy of the offline backlash-with-inertia stage model (sysid 2026-12-03,
    tools/stage_backlash_inertia._integrate_python): the motor (times ``gain``) drives the stage through a gap of
    ``width_rad`` with contact stiffness/damping (``wn_rad_s``, ``zeta``), stage drag, Coulomb friction and a constant
    load acceleration. Same arithmetic per 1 ms step as the fitter, so the SIM reproduces the fitted model; between
    ``update`` calls the motor is interpolated linearly.

    Angle zero: a load larger than the Coulomb term rests the stage on one flank, ``rest_rad`` (half gap plus the
    contact penetration) from ``gain`` x motor. The fitter absorbs that constant in its gap offset; here the output is
    referenced to it, so a stage at rest under load renders at ``gain`` x motor, and the stage starts there."""

    def __init__(self, **params):
        unknown = set(params) - set(CONTACT_KEYS)
        if unknown:
            raise ValueError(f"unknown stage contact parameters: {sorted(unknown)}")
        p = {k: float(params.get(k, 1.0 if k == "gain" else 0.0)) for k in CONTACT_KEYS}
        if p["width_rad"] < 0 or p["wn_rad_s"] <= 0:
            raise ValueError("stage contact needs width_rad >= 0 and wn_rad_s > 0")
        self.params = p
        stiffness, damping = p["wn_rad_s"] ** 2, 2 * p["wn_rad_s"] * p["zeta"]
        scale = math.exp(p["log_stiffness_ratio"] / 4)
        self._half, self._stiffness, self._damping = p["width_rad"] / 2, stiffness, damping
        self._pos_k, self._neg_k = stiffness * scale ** 2, stiffness / scale ** 2
        self._pos_c, self._neg_c = damping * scale, damping / scale
        load = p["a_load_rad_s2"]
        self.rest_rad = 0.0 if abs(load) <= p["coulomb_rad_s2"] else (
            self._half + load / self._neg_k if load > 0 else -(self._half - load / self._pos_k))
        self.reset()

    def reset(self) -> None:
        self.pos = self.vel = None; self._motor = None

    def _step(self, dt, current):
        p = self.params
        motor_rate = (current - self._motor) / dt
        rel0, rel1 = self._motor - self.pos, current - (self.pos + dt * self.vel)
        if p["width_rad"] == 0 and p["log_stiffness_ratio"] == 0:
            spring, contact_drag = self._stiffness * (rel0 + rel1) / 2, self._damping
        else:
            push, positive = _contact(rel0 - self._half, rel1 - self._half, self._pos_k, self._pos_c)
            pull, negative = _contact(-rel0 - self._half, -rel1 - self._half, self._neg_k, self._neg_c)
            spring, contact_drag = push - pull, positive + negative
        drag = (p["viscous_per_s"] + contact_drag) * dt / 2
        momentum = self.vel * (1 - drag) + dt * (spring + contact_drag * motor_rate + p["a_load_rad_s2"])
        new_vel = math.copysign(max(abs(momentum) - p["coulomb_rad_s2"] * dt, 0.), momentum) / (1 + drag)
        self.pos += dt * (self.vel + new_vel) / 2
        self.vel, self._motor = new_vel, current

    def update(self, dt: float, motor: float) -> tuple[float, float]:
        """Advance by ``dt`` seconds to this motor angle; (stage angle, stage rate)."""
        target = self.params["gain"] * motor
        if self.pos is None:
            self.pos, self.vel, self._motor = target + self.rest_rad, 0.0, target
            return self.pos - self.rest_rad, self.vel
        if dt > 0:
            steps = max(1, math.ceil(dt / CONTACT_DT_S - 1e-9))
            start, h = self._motor, dt / steps
            for i in range(1, steps + 1):
                self._step(h, start + (target - start) * i / steps)
        return self.pos - self.rest_rad, self.vel


class StagePlant:
    def __init__(self, *, yaw_play_rad: float = 0.0, yaw_lag_s: float = 0.0, pitch_gain: float = 1.0,
                 pitch_delay_s: float = 0.0, pitch_lag_s: float = 0.0, yaw_contact=None, pitch_contact=None):
        self.yaw_play = max(0.0, float(yaw_play_rad)); self.yaw_lag = max(0.0, float(yaw_lag_s))
        self.pitch_gain = float(pitch_gain); self.pitch_delay = max(0.0, float(pitch_delay_s))
        self.pitch_lag = max(0.0, float(pitch_lag_s))
        # Optional backlash-with-inertia model per axis (sysid 2026-12-03); replaces that axis's legacy model.
        self.yaw_contact = ContactAxis(**dict(yaw_contact)) if yaw_contact else None
        self.pitch_contact = ContactAxis(**dict(pitch_contact)) if pitch_contact else None
        self.reset()

    @classmethod
    def from_tuning(cls, tun) -> "StagePlant":
        return cls(yaw_play_rad=getattr(tun, 'sim_stage_yaw_play_mrad', 0.0) / 1000,
                   yaw_lag_s=getattr(tun, 'sim_stage_yaw_lag_ms', 0.0) / 1000,
                   pitch_gain=getattr(tun, 'sim_stage_pitch_gain', 1.0),
                   pitch_delay_s=getattr(tun, 'sim_stage_pitch_delay_ms', 0.0) / 1000,
                   pitch_lag_s=getattr(tun, 'sim_stage_pitch_lag_ms', 0.0) / 1000,
                   yaw_contact=getattr(tun, 'sim_stage_yaw_contact', None),
                   pitch_contact=getattr(tun, 'sim_stage_pitch_contact', None))

    @property
    def enabled(self) -> bool:
        return bool(self.yaw_play or self.yaw_lag or self.pitch_gain != 1.0 or self.pitch_delay or self.pitch_lag
                    or self.yaw_contact or self.pitch_contact)

    def reset(self) -> None:
        self._centre = None; self._yaw = None; self._pitch = None; self._t = None
        self._hist: deque = deque(maxlen=400); self._out = None
        for axis in (self.yaw_contact, self.pitch_contact):
            if axis is not None:
                axis.reset()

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
        if self.yaw_contact is not None:
            yaw = self.yaw_contact.update(dt, motor_yaw)[0]
        if self.pitch_contact is not None:
            pitch = self.pitch_contact.update(dt, motor_pitch)[0]
        rates = (0.0, 0.0) if self._out is None or dt <= 0 else ((yaw - self._out[0]) / dt, (pitch - self._out[1]) / dt)
        self._yaw, self._pitch, self._t, self._out = yaw, pitch, now_ns, (yaw, pitch)
        return yaw, pitch, rates[0], rates[1]
