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

A fit whose selected model is the F5 target follower (``common.gimbal.f5_follower``, the resident
``f5_lead`` actuation since 2026-11-22) takes the requested rate directly: F5 has no F6 speed steps,
and holding is the latched reference, so no bias switching applies.

``controller.simulated_mount.plant: ideal`` keeps the former stable
substitute (exact 50 ms first-order response, no F6 steps). Only a fit that
passes its validation report is loaded; anything else refuses to start.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from common.gimbal.f6_speed import f6_level_for_rate, f6_level_speed_rad_s
from common.gimbal.gray_box import AxisSimulator, Plant, is_f5_follower, load_qualified_plants
from jetson.motion.backends import SimulatedBackend
from jetson.motion.stage_plant import StagePlant

PLANTS = ("identified", "ideal")


class IdentifiedPlantBackend(SimulatedBackend):
    """``SimulatedBackend`` lease, bounds and stop rules; identified dynamics."""

    def __init__(self, plants: Mapping[str, Plant], *, rate_limit: float = .8,
                 gear_ratios: tuple[float, float] = (1., 1.), f6_quantization: bool = True,
                 description: Mapping[str, Any] | None = None, stage=None, **bounds):
        super().__init__(rate_limit=rate_limit, **bounds)
        self.stage = stage  # jetson.motion.stage_plant.StagePlant: what the SIM camera sees (None/off = the motor)
        for axis in ("yaw", "pitch"):
            if plants[axis].delay_s != 0.0:
                raise ValueError(f"{axis} plant has a command delay; the resident backend realizes none")
        self.plants = (plants["yaw"], plants["pitch"])
        # Told 0, the motor holds: no fitted bias drift at a zero command (AxisSimulator).
        self.sims = tuple(AxisSimulator(plant, hold_at_zero=True) for plant in self.plants)
        self.gear_ratios = gear_ratios
        self.f6_quantization = f6_quantization
        self.description = dict(description or {})
        self.applied = [0., 0.]  # what the motor runs at, after F6 quantization

    def wire_rate(self, axis: int, demand: float) -> float:
        if not self.f6_quantization or is_f5_follower(self.plants[axis]):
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
            sim = self.sims[axis]
            if sim.theta != self.position[axis]:  # moved/reset by the base backend: restart at rest there
                sim.reset(self.position[axis], self.velocity[axis])
            sim.omega = self.velocity[axis]
            self.position[axis], self.velocity[axis] = sim.step(applied, dt)
            lower, upper = self.bounds[axis]
            sim.clamp(lower, upper)
            self.position[axis], self.velocity[axis] = sim.theta, sim.omega


def _render_pose(self, now_ns):
    """The SIM renderer's pose: the camera stage (jetson.motion.stage_plant) of the simulated motor pose; None = the
    motor pose itself. The controller keeps the motor pose (like encoders)."""
    stage = getattr(self, 'stage', None)
    if stage is None or not stage.enabled or self.token is None:
        return None
    return stage.update(now_ns, self.position[0], self.position[1])


IdentifiedPlantBackend.render_pose = _render_pose


@dataclass(frozen=True)
class SimulatedMountConfig:
    plant: str = "identified"
    fit_report: str | None = None
    validation_report: str | None = None
    f6_quantization: bool = True
    rate_limit: float = .8
    gear_ratios: tuple[float, float] = (1., 1.)
    stage: tuple = ()   # StagePlant keyword items from resident_hil.tuning.sim_stage_*

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "SimulatedMountConfig":
        controller = config.get("controller") or {}
        raw = controller.get("simulated_mount") or {}
        gimbal = config.get("gimbal") or {}
        mount = cls(plant=str(raw.get("plant", "identified")), fit_report=raw.get("fit_report"),
                    validation_report=raw.get("validation_report"),
                    f6_quantization=bool(raw.get("f6_quantization", True)),
                    rate_limit=float(controller.get("rate_limit_rad_s", .8)),
                    gear_ratios=(float(gimbal.get("yaw_gear_ratio", 1.)), float(gimbal.get("pitch_gear_ratio", 1.))),
                    stage=_stage_items(config))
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
            f6_quantization=self.f6_quantization, stage=StagePlant(**dict(self.stage)) if self.stage else None,
            description=dict(plant="identified", fit_report=str(self.fit_report),
                             f6_quantization=self.f6_quantization, stage=dict(self.stage)))


def _stage_items(config: Mapping[str, Any]) -> tuple:
    tun = ((config.get("resident_hil") or {}).get("tuning") or {})
    items = (("yaw_play_rad", float(tun.get("sim_stage_yaw_play_mrad", 0.0)) / 1000),
             ("yaw_lag_s", float(tun.get("sim_stage_yaw_lag_ms", 0.0)) / 1000),
             ("pitch_gain", float(tun.get("sim_stage_pitch_gain", 1.0))),
             ("pitch_delay_s", float(tun.get("sim_stage_pitch_delay_ms", 0.0)) / 1000),
             ("pitch_lag_s", float(tun.get("sim_stage_pitch_lag_ms", 0.0)) / 1000))
    # Optional backlash-with-inertia stage per axis (sysid 2026-12-03; tools/export_sim_stage_params.py writes these).
    for axis in ("yaw", "pitch"):
        contact = tun.get(f"sim_stage_{axis}_contact")
        if contact:
            items += ((f"{axis}_contact", tuple(sorted((str(k), float(v)) for k, v in dict(contact).items()))),)
    return items
