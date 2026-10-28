"""Read-only, epoch-scoped controller diagnostics/records, never authority.

Preserves the original atomic observation and decision times. Display consumers
must still distinguish latest telemetry from an exact returned-video-frame join.
"""
from typing import Literal

from pydantic import Field,model_validator

from common.runtime_state import RuntimeModel,RuntimeToken
from common.schemas import ControlObservation,ControlIntent,ControlDiagnostics
from common.sim_score import SwarmScore


class RuntimeEngagement(RuntimeModel):
    type:Literal['engage','engage_refused']
    monotonic_ns:int=Field(ge=0)
    track_id:int | None
    on_target:bool | None
    bearing_error_rad:tuple[float,float] | None
    controller_reason:str=Field(min_length=1,max_length=100)
    why:str | None=None


class RuntimeSceneTelemetry(RuntimeModel):
    """PC-owned counters only; no target truth, pose, observation or authority."""
    type:Literal['RuntimeSceneTelemetry']='RuntimeSceneTelemetry'
    version:Literal[1]=1
    clock_domain:Literal['pc_monotonic']='pc_monotonic'
    token:RuntimeToken
    frame_id:int=Field(ge=0)
    source_time_ns:int=Field(ge=0)
    scene:Literal['single','fast','swarm']
    score:SwarmScore | None=None
    relay_age_ns:int=Field(default=0,ge=0)

    @model_validator(mode='after')
    def score_scope(self):
        if self.score is not None and self.scene!='swarm':
            raise ValueError('score requires Swarm scene')
        return self


class RuntimeControlTelemetry(RuntimeModel):
    type:Literal['RuntimeControlTelemetry']='RuntimeControlTelemetry'
    version:Literal[1]=1
    clock_domain:Literal['jetson_monotonic']='jetson_monotonic'
    token:RuntimeToken
    observation:ControlObservation
    intent:ControlIntent
    diagnostics:ControlDiagnostics
    clock_reason:str=Field(min_length=1,max_length=100)
    engagement:RuntimeEngagement | None=None

    @model_validator(mode='after')
    def same_decision(self):
        observation,intent,diagnostics=self.observation,self.intent,self.diagnostics
        if (intent.observation_sequence!=observation.sequence
                or diagnostics.observation_sequence!=observation.sequence
                or diagnostics.intent_sequence!=intent.sequence
                or intent.issued_monotonic_ns!=observation.created_monotonic_ns
                or diagnostics.created_monotonic_ns<observation.created_monotonic_ns
                or diagnostics.reason!=intent.reason
                or diagnostics.yaw.final_rate_rad_s!=intent.yaw_rate_rad_s
                or diagnostics.pitch.final_rate_rad_s!=intent.pitch_rate_rad_s):
            raise ValueError('telemetry fields must describe one actual atomic decision')
        if self.engagement is not None:
            event=self.engagement;target=observation.target
            if (event.monotonic_ns!=observation.created_monotonic_ns
                    or event.controller_reason!=intent.reason or event.track_id!=target.track_id
                    or event.on_target!=target.on_target or event.bearing_error_rad!=target.bearing_error_rad
                    or event.type=='engage' and (event.track_id is None or event.why is not None)
                    or event.type=='engage_refused' and not event.why):
                raise ValueError('engagement must originate from this actual observation')
        return self
