"""Simulated mount backed by the identified gimbal plant.

The software SIM moves like the real mount (decision 2026-10-28):

- the controller's rate request goes through the measured F6 speed model, as
  the bridge sends it: the nearest speed the motor really runs at (level n is
  about n + 1 RPM), never above the rate cap, zero below half the slowest
  speed (``common.gimbal.f6_speed``);
- that speed drives the qualified fitted plant
  (``common.gimbal.gray_box``; 2026-09-14 unloaded fit, independently
  validated), whose bias is not applied while the motor is told 0, because a
  stepper at 0 RPM holds (as in ``tools.replay_hardware_trials``).

``controller.simulated_mount.plant: ideal`` keeps the former stable
substitute (exact 50 ms first-order response, no F6 steps). Only a fit that
passes its validation report is loaded; anything else refuses to start.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from common.gimbal.f6_speed import f6_level_for_rate, f6_level_speed_rad_s
from common.gimbal.gray_box import AxisPlant, load_qualified_plants
from jetson.motion.backends import SimulatedBackend

PLANTS = ("identified", "ideal")


class IdentifiedPlantBackend(SimulatedBackend):
    """``SimulatedBackend`` lease, bounds and stop rules; identified dynamics."""

    def __init__(self, plants: Mapping[str, AxisPlant], *, rate_limit: float = .8,
                 gear_ratios: tuple[float, float] = (1., 1.), f6_quantization: bool = True,
                 description: Mapping[str, Any] | None = None, **bounds):
        super().__init__(rate_limit=rate_limit, **bounds)
        for axis in ("yaw", "pitch"):
            if plants[axis].delay_s != 0.0:
                raise ValueError(f"{axis} plant has a command delay; the resident backend realizes none")
        self.plants = (plants["yaw"], plants["pitch"])
        # Told 0, the motor holds: no fitted bias drift at a zero command.
        self.holding = tuple(replace(plant, disturbance=0.0) for plant in self.plants)
        self.gear_ratios = gear_ratios
        self.f6_quantization = f6_quantization
        self.description = dict(description or {})
        self.applied = [0., 0.]  # what the motor runs at, after F6 quantization

    def wire_rate(self, axis: int, demand: float) -> float:
        if not self.f6_quantization:
            return demand
        gear = self.gear_ratios[axis]
        return f6_level_speed_rad_s(f6_level_for_rate(demand, gear, self.rate_limit), gear)

    def _integrate(self, elapsed_ns, demand):
        dt = elapsed_ns / 1e9
        for axis in (0, 1):
            applied = self.wire_rate(axis, demand[axis])
            self.applied[axis] = applied
            if dt <= 0:
                continue
            plant = self.holding[axis] if applied == 0.0 else self.plants[axis]
            # Exact for a constant input over dt: the plant is first order.
            self.position[axis], self.velocity[axis] = plant.advance(
                self.position[axis], self.velocity[axis], applied, dt)
            lower, upper = self.bounds[axis]
            if not lower <= self.position[axis] <= upper:
                self.position[axis] = max(lower, min(upper, self.position[axis]))
                self.velocity[axis] = 0.


@dataclass(frozen=True)
class SimulatedMountConfig:
    plant: str = "identified"
    fit_report: str | None = None
    validation_report: str | None = None
    f6_quantization: bool = True
    rate_limit: float = .8
    gear_ratios: tuple[float, float] = (1., 1.)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "SimulatedMountConfig":
        controller = config.get("controller") or {}
        raw = controller.get("simulated_mount") or {}
        gimbal = config.get("gimbal") or {}
        mount = cls(plant=str(raw.get("plant", "identified")), fit_report=raw.get("fit_report"),
                    validation_report=raw.get("validation_report"),
                    f6_quantization=bool(raw.get("f6_quantization", True)),
                    rate_limit=float(controller.get("rate_limit_rad_s", .8)),
                    gear_ratios=(float(gimbal.get("yaw_gear_ratio", 1.)), float(gimbal.get("pitch_gear_ratio", 1.))))
        if mount.plant not in PLANTS:
            raise ValueError(f"controller.simulated_mount.plant must be one of {PLANTS}")
        if mount.plant == "identified" and not (mount.fit_report and mount.validation_report):
            raise ValueError("identified simulated mount needs fit_report and validation_report")
        return mount

    def build(self, root: Path | str = ".") -> SimulatedBackend:
        """A fresh backend; the fit is loaded and checked against its validation report."""
        if self.plant == "ideal":
            return SimulatedBackend(rate_limit=self.rate_limit)
        root = Path(root)
        fit, validation = root / str(self.fit_report), root / str(self.validation_report)
        plants = load_qualified_plants(fit, validation)  # refuses an unqualified fit
        return IdentifiedPlantBackend(
            plants, rate_limit=self.rate_limit, gear_ratios=self.gear_ratios,
            f6_quantization=self.f6_quantization,
            description=dict(plant="identified", fit_report=str(self.fit_report),
                             f6_quantization=self.f6_quantization))
