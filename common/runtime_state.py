"""Strict resident-runtime contracts; process residency never grants authority.

These envelopes add explicit fencing without changing the existing V2 wire or
unversioned CamState/ControlIntent payloads. All time fields are Jetson monotonic.
"""
from __future__ import annotations

import math
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from common.schemas import CamState, ControlIntent
from common.perception import PerceptionSnapshotV2


class RuntimeModel(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)


class RuntimeSelection(RuntimeModel):
    source: Literal['none', 'camera', 'sim'] = 'none'
    scene: Literal['single', 'fast', 'swarm'] = 'single'
    processing: Literal['yolo', 'roi'] = 'yolo'
    backend: Literal['disabled', 'simulated', 'real'] = 'disabled'
    execution: Literal['shadow', 'active'] = 'shadow'

    @model_validator(mode='after')
    def compatible(self):
        if self.source == 'none' and (self.backend != 'disabled' or self.execution != 'shadow'):
            raise ValueError('standby requires disabled shadow motion')
        if self.backend == 'disabled' and self.execution != 'shadow':
            raise ValueError('disabled backend cannot execute active motion')
        return self


class RuntimeToken(RuntimeModel):
    coordinator_session: str = Field(min_length=1, max_length=80)
    source_session: str = Field(min_length=1, max_length=80)
    source_generation: int = Field(ge=0)
    tracking_revision: int = Field(ge=0)
    backend_epoch: int = Field(ge=0)
    backend: Literal['disabled', 'simulated', 'real']
    profile_digest: str = Field(pattern=r'^[0-9a-f]{64}$')


class MotionIntent(RuntimeModel):
    type: Literal['MotionIntent'] = 'MotionIntent'
    version: Literal[1] = 1
    token: RuntimeToken
    intent: ControlIntent

    @model_validator(mode='after')
    def bounded(self):
        intent = self.intent
        if intent.valid_until_monotonic_ns - intent.issued_monotonic_ns > 50_000_000:
            raise ValueError('motion lease exceeds 50ms')
        if not all(math.isfinite(v) for v in (intent.yaw_rate_rad_s, intent.pitch_rate_rad_s)):
            raise ValueError('non-finite motion rate')
        return self


class RuntimePerception(RuntimeModel):
    type: Literal['RuntimePerception'] = 'RuntimePerception'
    version: Literal[1] = 1
    token: RuntimeToken
    snapshot: PerceptionSnapshotV2

    @model_validator(mode='after')
    def scoped(self):
        if self.snapshot.frame.tracker_session!=self.token.source_session:
            raise ValueError('perception source session differs from runtime token')
        return self


class RuntimeClockMapping(RuntimeModel):
    """PC minus Jetson interval; a received packet is not a new calibration."""
    offset_min_ns:int
    offset_max_ns:int
    observed_jetson_ns:int=Field(ge=0)
    max_drift_ppm:float=Field(ge=0,le=2000)
    basis:Literal['slew_limited_ntp']='slew_limited_ntp'

    @model_validator(mode='after')
    def bounded(self):
        if (self.offset_min_ns>self.offset_max_ns
                or self.offset_max_ns-self.offset_min_ns>15_000_000
                or not math.isfinite(self.max_drift_ppm)):
            raise ValueError('invalid/over-wide clock mapping')
        return self


class MotionPose(RuntimeModel):
    type: Literal['MotionPose'] = 'MotionPose'
    version: Literal[1] = 1
    token: RuntimeToken
    clock_domain: Literal['jetson_monotonic'] = 'jetson_monotonic'
    state: CamState
    clock_mapping:RuntimeClockMapping | None=None
    # SIM HIL render stream only (jetson.motion.render_model): calculated from the step reads, not measured.
    modelled: bool = False

    @model_validator(mode='after')
    def qualified(self):
        if self.modelled and self.token.backend != 'real':
            raise ValueError('only real-backend render poses can be modelled')
        state = self.state
        if not all(math.isfinite(v) for v in (state.pan, state.tilt, state.pan_rate,
                state.tilt_rate, state.home_pan, state.home_tilt) if v is not None):
            raise ValueError('non-finite pose')
        stamp = state.state_monotonic_ns
        samples = (state.pan_sample_monotonic_ns, state.tilt_sample_monotonic_ns)
        if stamp is None or stamp < 0 or any(t is None or not 0 <= t <= stamp for t in samples):
            raise ValueError('pose requires actual monotonic sample times')
        if self.token.backend != 'real' and state.hardware_available is not False:
            raise ValueError('non-real pose must explicitly report hardware unavailable')
        if self.token.backend != 'real' and state.control_activity is not None \
                and state.control_activity.backend != 'sim':
            raise ValueError('simulated activity cannot claim gimbal application')
        return self
