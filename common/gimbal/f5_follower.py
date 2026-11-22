"""F5 target-follower plant: how one axis responds to streamed F5 lead targets (pure math).

The resident ``f5_lead`` actuation (jetson/motion/hil_backend.py, jetson/tools/f5_response_sweep.py)
integrates the requested rate into a reference and sends target = reference + rate x lead at a speed
field of the rate's integer RPM (at least 1; 1 while holding). Identified on the bench 2026-11-22:
the axis chases that target with a first-order lag, never faster than the speed field allows.
A constant standing offset (pitch droop) is not a parameter: starting at rest, the reference is
placed so the axis holds still, and the offset then cancels exactly (fits returned 0).

Model, per step of length dt with requested rate u (constant over the step):
    ref    <- ref + u*dt
    target  = ref + u*lead
    cap     = speed_scale * rpm(u) * 2*pi/60 / gear     rpm(u) = max(1, round(|u|*gear*60/2pi))
    theta  <- theta + clamp((target - theta) * (1 - exp(-dt/tau)), -cap*dt, +cap*dt)
The fitter, the validator and every simulator use this one function so they cannot disagree.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MODEL_NAME = "f5-target-follower"
_RPM = 2.0 * math.pi / 60.0


@dataclass(frozen=True)
class F5FollowerParams:
    tau_s: float
    speed_scale: float
    lead_s: float
    gear_ratio: float = 1.0

    def __post_init__(self):
        for name in ("tau_s", "speed_scale", "lead_s", "gear_ratio"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"F5 follower {name} must be finite and > 0")

    def speed_cap(self, rate: float) -> float:
        rpm = abs(rate) * self.gear_ratio / _RPM
        field = 1 if rpm == 0.0 else max(1, round(rpm))
        return self.speed_scale * field * _RPM / self.gear_ratio

    def reference_at_rest(self, theta: float) -> float:
        """Reference that holds `theta` still."""
        return theta

    def step(self, theta: float, ref: float, rate: float, dt: float) -> tuple[float, float, float]:
        """Advance one step; returns (theta, ref, mean velocity over the step)."""
        if not math.isfinite(dt) or dt <= 0.0:
            return theta, ref, 0.0
        ref = ref + rate * dt
        target = ref + rate * self.lead_s
        move = (target - theta) * (1.0 - math.exp(-dt / self.tau_s))
        cap = self.speed_cap(rate) * dt
        move = max(-cap, min(cap, move))
        return theta + move, ref, move / dt
