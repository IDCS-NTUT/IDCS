"""Calculated mount pose for the SIM renderer only (SIM HIL, 2026-11-24).

The HIL pose feedback is the drivers' step count (0x33), read every feedback round (20-47 ms apart per axis);
the encoder is read on alternate rounds only to check it agrees. The step count is the drivers' own count of
the steps they generated from our speed command, so between two reads it can be calculated from the last
read, its measured rate and the commanded rate (ramped at the approved acceleration). Real slip is still
caught by the encoder agreement check, unchanged.

Use: the bridge publishes this pose every 5 ms on a dedicated render stream, flagged ``modelled``, so the
renderer can keep its 18 ms delay instead of waiting ~70 ms for two measured samples to bracket a frame.
Nothing else consumes it: the controller rejects modelled poses, and the measured pose stream (controller,
perception, Pi, UI) is unchanged.

Self-check: every new measured sample is compared with what the model predicted for that instant. After
``disable_after`` consecutive errors above ``max_error_rad`` the model switches off for the activation and the
render stream falls back to measured poses (the renderer then uses its HIL delay again).
"""
from __future__ import annotations

from collections import deque
import math

AXES = ('yaw', 'pitch')


def predict(anchor, commanded, t_ns, accel):
    """(position, rate) at ``t_ns`` from anchor (t0_ns, position, rate): the rate ramps from the measured
    rate to the commanded rate at ``accel`` (rad/s^2), then holds."""
    t0, p0, v0 = anchor
    dt = max(0., (t_ns - t0) / 1e9)
    dv = commanded - v0
    ramp = abs(dv) / accel if accel > 0 else 0.
    s = math.copysign(1., dv)
    if dt <= ramp:
        return p0 + v0 * dt + .5 * s * accel * dt * dt, v0 + s * accel * dt
    return p0 + v0 * ramp + .5 * s * accel * ramp * ramp + commanded * (dt - ramp), commanded


class RenderPoseModel:
    def __init__(self, *, accel_rad_s2, horizon_ns, max_error_rad, disable_after=3):
        if not (accel_rad_s2 > 0 and horizon_ns > 0 and max_error_rad > 0 and disable_after >= 1):
            raise ValueError('render model parameters must be positive')
        self.accel = float(accel_rad_s2)
        self.horizon_ns = int(horizon_ns)
        self.max_error = float(max_error_rad)
        self.disable_after = int(disable_after)
        self.anchors = {}
        self.enabled = True
        self.disabled_reason = None
        self.consecutive = 0
        self.errors = deque(maxlen=2048)
        self.checks = 0

    def observe(self, axis, t_ns, position, rate, commanded):
        """A measured sample. Checks the prediction for its instant, then re-anchors."""
        if axis not in AXES:
            raise ValueError('unknown axis')
        old = self.anchors.get(axis)
        if old is not None and t_ns <= old[0]:
            return None
        error = None
        if old is not None and t_ns - old[0] <= self.horizon_ns:
            predicted, _ = predict(old, commanded, t_ns, self.accel)
            error = abs(predicted - position)
            self.errors.append(error)
            self.checks += 1
            if error > self.max_error:
                self.consecutive += 1
                if self.enabled and self.consecutive >= self.disable_after:
                    self.enabled = False
                    self.disabled_reason = (f'{axis} prediction error {error * 1000:.1f} mrad > '
                                            f'{self.max_error * 1000:.1f} mrad x{self.consecutive}')
            else:
                self.consecutive = 0
        self.anchors[axis] = (int(t_ns), float(position), float(rate))
        return error

    def pose(self, now_ns, commanded):
        """(yaw, pitch, yaw_rate, pitch_rate) at ``now_ns``; None when off, unanchored or the anchor is older
        than the horizon (the renderer then holds frames, as without the model)."""
        if not self.enabled or any(a not in self.anchors for a in AXES):
            return None
        out = []
        for axis, rate in zip(AXES, commanded):
            anchor = self.anchors[axis]
            if not 0 <= now_ns - anchor[0] <= self.horizon_ns:
                return None
            out.append(predict(anchor, rate, now_ns, self.accel))
        (yaw, yaw_rate), (pitch, pitch_rate) = out
        return yaw, pitch, yaw_rate, pitch_rate

    def stats(self):
        errors = sorted(self.errors)
        pick = (lambda q: round(errors[min(len(errors) - 1, int(q * len(errors)))] * 1000, 2)) if errors else (lambda q: None)
        return dict(enabled=self.enabled, disabled_reason=self.disabled_reason, checks=self.checks,
                    error_mrad=dict(p50=pick(.5), p95=pick(.95), max=pick(1.)))
